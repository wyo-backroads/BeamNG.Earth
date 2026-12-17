"""Highway signs (from cody196's PR #363): optional scenery built per road tile after the tile's roads were sent,
never part of their collision or readiness. A sign tile is sent as a `roads_tile` with key "s<tx>_<ty>" and the
fields exits / mileposts / merges / speeds (render-only shapes, pooled slots); the mod's highwaySigns setting hides them.

Every guide sign face is drawn to the US MUTCD (green guide panels, Interstate / US / state shields, the yellow merge
diamond, Interstate mile markers): those are built where signstates finds a US state (BNE_SIGNS_WORLD=1: everywhere,
for tests), elsewhere no sign data is asked for. The speed-limit signs (speedsigns.py, field speeds: the AI's limit, in
each region's style) are built everywhere. On German Autobahnen the German guide signs (deautobahn.py, field autobahn:
the RWBA chain at every exit, Kreuz and Dreieck from the sign text mapped in OpenStreetMap) where Germany's shards
carry it."""
from runtimeprofiler import TileJobs
import fast
import json
import logging
import math
import os
import time
from contextlib import nullcontext

import numpy as np

import exitsigns
import highwaysigns
import mergesigns
import roadmesh
import roads
import signstates
import deautobahn
import dirsigns
import speedsigns
import roadsigns
import staging

log = logging.getLogger('earthd.signs')
KINDS = ('exits', 'mileposts', 'merges', 'speeds', 'dirs', 'rsigns', 'autobahn')
WORKERS = 1                     # sign tiles in flight per connection (Tracker): a road tile waits behind one at most
WORLD = os.environ.get("BNE_SIGNS_WORLD") == "1"
ORDER_MS = 5.0                  # m/s: favour the direction of travel once the car is moving steadily


def _order(x, y, vel):
    """Keep adjacent signs first, then favour ready tiles along a short driving projection."""
    vx, vy = vel
    speed = math.hypot(vx, vy)
    lead = min(roads.SIGN_LEAD_S, roads.TILE / speed) if speed >= ORDER_MS else 0.0
    px, py = x + vx * lead, y + vy * lead

    def key(tile):
        d = roads.tile_distance(*tile, x, y)
        if d <= roads.INSURE_M:
            return 0, d, tile
        return 1, roads.tile_distance(*tile, px, py), tile

    return key


def _short():
    """A part of a sign tile failed (the tile goes on without it): its build is short, not kept in the revisit cache
    (blockworker.signs_tile)."""
    import revisit
    revisit.fault(here=True)


def shape_files(aid, tx, ty):
    return {kind: f'{kind}_{aid}_{tx}_{ty}.cdae' for kind in KINDS}


def write_tile(out_dir, vfs_dir, aid, tx, ty, meshes, dirs_faces=None):
    x, y, _, _ = roads.tile_bbox(tx, ty)
    data = {'v': roads.VERSION, 'chunks': []}
    for kind, mesh in zip(KINDS, meshes):
        if mesh is None:
            continue
        name = shape_files(aid, tx, ty)[kind]
        roadmesh.write(os.path.join(out_dir, name), mesh)
        data[kind] = {'shape': f'{vfs_dir}/{name}', 'pos': [x, y, 0.]}
    if dirs_faces:                  # the direction boards' pictures: the mod makes their Materials first (dirsigns.lua)
        data['dirs_faces'] = dirs_faces
    # An empty replacement is intentional: it retires signs from an older index.
    name = f'signs_{aid}_{tx}_{ty}.json'
    path = os.path.join(out_dir, name)
    tmp = staging.tmp_for(path)
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(json.dumps(data, separators=(',', ':')))
    staging.replace(tmp, path)
    return f'{vfs_dir}/{name}', sum(1 for kind in KINDS if kind in data)


def build_tile(md, frame, aid, tx, ty, elev, out_dir, vfs_dir, urban=None, widths=None,
               left_hand=False, mph=True, country=None, dirs=False, rsigns=False, dej=False, towns=None, *, bridges=None):
    source = getattr(md, 'highway_signs', None)
    if source is None:
        return None
    x0, y0, x1, y1 = roads.tile_bbox(tx, ty)
    la, lo, _ = frame.enu_to_geodetic(np.array([x0, x1]), np.array([y0, y1]), 0.)
    us = bool((signstates.states(la, lo) != '').any())
    french = highwaysigns.french_here(frame, (x0, y0, x1, y1))
    context = source.context(urban, widths)
    feats = context.around(np.c_[lo, la])
    # Ground signs still use conservative exclusion footprints around overpasses.
    decks = []
    for i, spec in enumerate(roads.bridge_specs(feats)):
        if spec is None:
            continue
        for ring in roads.bridge_parts(feats, i):
            if len(ring) >= 2:
                pts = np.column_stack(frame.geodetic_to_enu(ring[:, 1], ring[:, 0], 0.))
                chunk = exitsigns.deck_chunk(pts, spec.width)
                if french:
                    import signroads
                    chunk.update(bridge_id=signroads.feature_id(feats, i), bridge_road=spec)
                decks.append(chunk)
    # German Autobahn signs: a tile in Germany (real borders, behind a box) whose shards carry the German block
    german = _german(source, frame, tx, ty)
    autobahn = _autobahn(md, frame, tx, ty, elev, context, left_hand) if german else None
    obstacles = None
    if french:
        import signplacement

        obstacles = signplacement.for_tile(frame, tx, ty, md, None)
    speeds = _speeds(frame, tx, ty, elev, context, decks, left_hand, mph, speedsigns.style(country, us), dej, towns,
                     french=french, source_roads=feats, obstacles=obstacles)
    dir_mesh, dir_faces = (_dirs(md, frame, tx, ty, elev, context, decks, left_hand, mph, out_dir, vfs_dir, aid,
                                 autobahn=german) if dirs else (None, {}))
    rsign_mesh = _rsigns(md, frame, tx, ty, elev, context, decks, left_hand, mph, country) if rsigns else None
    import busstationsign               # the bus stations' name signs (on whether or not the direction boards are)
    bus_mesh, bus_faces = _optional('Bus station signs', busstationsign.sign_tile, md, frame, tx, ty, elev, out_dir,
                                    vfs_dir, country)
    if bus_mesh is not None:
        dir_mesh, dir_faces = busstationsign.merge(dir_mesh, bus_mesh), {**dir_faces, **bus_faces}
    import railstationsign              # the railway stations' name boards, platform plates and halls' names
    rail_mesh, rail_faces = _optional('Rail station signs', railstationsign.sign_tile, md, frame, tx, ty, elev, out_dir,
                                      vfs_dir, country)
    if rail_mesh is not None:
        dir_mesh, dir_faces = busstationsign.merge(dir_mesh, rail_mesh), {**dir_faces, **rail_faces}
    import sebusstops                   # Sweden's bus stop signs: E22 and the stop's name on a pole at the kerb
    if sebusstops.wanted(country):
        stop_mesh, stop_faces = _optional('Bus stop signs', sebusstops.sign_tile, md, frame, tx, ty, elev, out_dir,
                                          vfs_dir, context, decks, country, left_hand)
        if stop_mesh is not None:
            dir_mesh, dir_faces = busstationsign.merge(dir_mesh, stop_mesh), {**dir_faces, **stop_faces}
    if not (WORLD or us or french):
        # (not the US: no guide signs)
        return write_tile(out_dir, vfs_dir, aid, tx, ty, (None, None, None, speeds, dir_mesh, rsign_mesh, autobahn), dir_faces)
    if french and bridges is not None and decks:
        import frroaddecor
        import frsigndecks
        margin = frroaddecor.HALO_M + highwaysigns.signlayout.MARGIN
        area = (x0-margin, y0-margin, x1+margin, y1+margin)
        decks = highwaysigns._optional_french('deck sign profiles', frsigndecks.add_profiles, decks,
                                              frame, area, feats, decks, bridges, urban, widths, left_hand)
    if french:
        import frsignsurface
    with frsignsurface.sign_tile() if french else nullcontext():
        exits, miles = highwaysigns.build_tile(md, frame, tx, ty, elev, decks, left_hand, mph, urban, widths,
                                             french=french, out_dir=out_dir, vfs_dir=vfs_dir, faces=dir_faces,
                                             road_features=feats if french else None)
    merges = None if french else mergesigns.build_tile(frame, tx, ty, [feats], elev, decks, urban, widths, left_hand, context)
    return write_tile(out_dir, vfs_dir, aid, tx, ty, (exits, miles, merges, speeds, dir_mesh, rsign_mesh, autobahn), dir_faces)


_warned = -float('inf')


def _speeds(frame, tx, ty, elev, context, decks, left_hand, mph, face, de_on=False, towns=None, *, french=False,
            source_roads=None, obstacles=None):
    """speedsigns.build_tile, or None: optional scenery never stops the other signs (towns: the town signs' towns,
    townentry.Towns.town_state, when they are on)."""
    global _warned
    try:
        return speedsigns.build_tile(frame, tx, ty, elev, context, decks, left_hand, mph, face, de_on=de_on,
                                     towns=towns, french=french, source_roads=source_roads, obstacles=obstacles)
    except MemoryError:
        raise  # Leave the tile pending for Tracker._built to retry.
    except Exception as error:
        _short()
        now = time.monotonic()
        if now - _warned >= 60.:
            _warned = now
            log.warning('Speed-limit signs unavailable; roads continue: %s: %s', type(error).__name__, error)
        return None


def _rsigns(md, frame, tx, ty, elev, context, decks, left_hand, mph, country):
    """roadsigns.build_tile, or None: optional scenery never stops the other signs."""
    global _warned_rsigns
    try:
        return roadsigns.build_tile(md, frame, tx, ty, elev, context, decks, left_hand, mph, country)
    except MemoryError:
        raise  # Leave the tile pending for Tracker._built to retry.
    except Exception as error:
        _short()
        now = time.monotonic()
        if now - _warned_rsigns >= 60.:
            _warned_rsigns = now
            log.warning('Road signs unavailable; roads continue: %s: %s', type(error).__name__, error,
                        exc_info=True)
        return None


_warned_rsigns = -float('inf')


def _dirs(md, frame, tx, ty, elev, context, decks, left_hand, mph, out_dir, vfs_dir, aid=None, autobahn=False):
    """dirsigns.build_tile: (mesh, faces) or (None, {}): optional scenery never stops the other signs."""
    global _warned_dirs
    try:
        return dirsigns.build_tile(md, frame, tx, ty, elev, context, decks, left_hand, mph, out_dir, vfs_dir, aid=aid,
                                   autobahn=autobahn)
    except MemoryError:
        raise  # Leave the tile pending for Tracker._built to retry.
    except Exception as error:
        _short()
        now = time.monotonic()
        if now - _warned_dirs >= 60.:
            _warned_dirs = now
            log.warning('Direction signs unavailable; roads continue: %s: %s', type(error).__name__, error,
                        exc_info=True)
        return None, {}


_warned_dirs = -float('inf')

def _optional(what, build, *args, **kw):
    """build(*args, **kw), or (None, {}) when it fails: a station's signs never cost a road tile its other signs."""
    global _warned_optional
    try:
        return build(*args, **kw)
    except MemoryError:
        raise  # Leave the tile pending for Tracker._built to retry.
    except Exception as error:
        _short()
        now = time.monotonic()
        if now - _warned_optional >= 60.:
            _warned_optional = now
            log.warning('%s unavailable; roads continue: %s: %s', what, type(error).__name__, error, exc_info=True)
        return None, {}


_warned_optional = -float('inf')
_warned_de = -float('inf')


def _german(source, frame, tx, ty):
    """Whether the tile gets German Autobahn signs (and its direction boards step back on motorways): in Germany, with
    the German block in its shards; never raises."""
    global _warned_de
    try:
        return deautobahn.german_tile(frame, tx, ty) and deautobahn.data_here(source, frame, tx, ty)
    except MemoryError:
        raise  # Leave the tile pending for Tracker._built to retry.
    except Exception as error:
        _short()
        now = time.monotonic()
        if now - _warned_de >= 60.:
            _warned_de = now
            log.warning('German Autobahn signs unavailable; roads continue: %s: %s', type(error).__name__, error)
        return False


def _autobahn(md, frame, tx, ty, elev, context, left_hand):
    """deautobahn.build_tile's mesh, or None: optional scenery never stops the other signs."""
    global _warned_de
    try:
        mesh, boards = deautobahn.build_tile(md, frame, tx, ty, elev, context, left_hand)
        if boards:
            log.debug('autobahn signs %s,%s: %d boards', tx, ty, len(boards))
        return mesh
    except MemoryError:
        raise  # Leave the tile pending for Tracker._built to retry.
    except Exception as error:
        _short()
        now = time.monotonic()
        if now - _warned_de >= 60.:
            _warned_de = now
            log.warning('German Autobahn signs unavailable; roads continue: %s: %s', type(error).__name__, error,
                        exc_info=True)
        return None


class Tracker:
    """Bounded sign jobs for ready road tiles; old results cannot survive reset/rebase."""
    def __init__(self):
        self.aid = None
        self.sent, self.stale = set(), set()
        self.jobs, self.retry = {}, {}
        self.pool = None
        self.revision = 0
        self.closed = False
        self.wanted = set()
        self.version = None

    def close(self):
        self.closed = True
        for future in self.jobs.values():
            future.cancel()
        self.jobs.clear()
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)

    def refresh(self):
        self.revision += 1
        self.stale.update(self.sent)
        self.retry.clear()

    def on_pose(self, conn, aid, x, y, loop, build, ready, version=None):
        """ready: the road tiles the mod has (roads.Tracker.sent); version: the sign data's build known now
        (SignTags.known(): no network): a new one rebuilds the tiles sent."""
        if self.closed:
            return
        if self.version != version:
            self.refresh()
            self.version = version
        if self.aid != aid:
            self.aid = aid
            self.sent.clear()
            self.stale.clear()
            self.retry.clear()
        self.wanted = set(ready)
        self.wanted.update(key for key in self.sent - self.wanted if roads.tile_distance(*key, x, y) <= roads.DROP_M)
        for key in self.sent - self.wanted:
            conn.send({'type': 'roads_drop', 'anchorId': aid, 'key': f's{key[0]}_{key[1]}'})
        self.sent.intersection_update(self.wanted)
        self.stale.intersection_update(self.wanted)
        self.retry = {key: t for key, t in self.retry.items() if key in self.wanted}
        if len(self.jobs) >= WORKERS:
            return
        now = time.monotonic()
        # Refresh a visible sign once its road is ready again. Keeping an old sign through a road refresh
        # does not make that tile eligible for a rebuild or a new worker job.
        candidates = (key for key in ready if (key not in self.sent or key in self.stale)
                      and self.retry.get(key, 0.0) <= now)
        key = min(candidates, default=None, key=_order(x, y, getattr(conn, 'vel', (0.0, 0.0))))
        if key is None:
            return
        if self.pool is None:
            self.pool = TileJobs(WORKERS, 'highway-signs')
        future = loop.run_in_executor(self.pool, build, aid, *key)
        self.jobs[aid, key] = future
        revision = self.revision
        future.add_done_callback(lambda f: self._built(conn, aid, key, revision, f))

    def _built(self, conn, aid, key, revision, future):
        self.jobs.pop((aid, key), None)
        if future.cancelled():
            return
        try:
            result = future.result()
        except Exception:
            if fast._ef.sign_result(self, aid, key, revision, True, None, time.monotonic()):
                log.warning('Highway signs %s unavailable; road tile retained', key, exc_info=True)
            return
        n = result[1] if result is not None else None
        if not fast._ef.sign_result(self, aid, key, revision, False, n, time.monotonic()):
            return
        path, n = result
        data = staging.inline_json(conn.s.out_dir, path)
        message = {'type': 'roads_tile', 'anchorId': aid, 'key': f's{key[0]}_{key[1]}',
                   'path': path, 'n': n}
        if data is not None:
            message['data'] = data
        pool = getattr(conn.s, 'pool_shapes', None)
        if pool is not None and data is not None:
            # Old optional mesh files may remain on disk after an empty replacement.
            # Pool only the fields in this tile, never those stale files.
            files = {k: v for k, v in shape_files(aid, *key).items() if k in data}
            slots = pool(conn, files)
            if slots:
                message['slots'] = slots
        conn.send(message)
        self.sent.add(key)
        self.stale.discard(key)

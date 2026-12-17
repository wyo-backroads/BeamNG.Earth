"""Sign-only pavement outlines from the current road renderer's widths and centre lines (from cody196's PR #363).

These helpers never alter a road, lane count, terrain mask or bridge profile. A sign's whole source neighbourhood
(the map cells round its approach) is used in every tile, so its position has one owner.

Each map cell's rows are worked out once (road_specs on the cell, as the road tiles do, and every ground part's
pavement outline), kept on the decoded cell while the map data keeps it; a neighbourhood is the union of its cells'
rows, each feature once. (The PR merged the cells of each sign's neighbourhood into one feature set and ran
road_specs and every outline on it again for each sign: ~10 s of CPU a road tile near Baltimore, 2026-10-28.)
"""
from collections import namedtuple, OrderedDict
import threading

import numpy as np
import dnp

import mapcells
import mapgeom
import railtags
import roads
import signcontext

Spec = namedtuple('SignRoad', 'width cls oneway dir link kmh walk sides drive_width lanes drive_offset kind paint_offset '
                  'deck way_ids entry_lanes',
                  defaults=(False, None, 0., (), None, None, 0., 'paved', None, False, frozenset(), None))
NEIGHBOURHOODS = 64             # combined rows kept (Context._hoods)
CELL_FRAMES = 4                 # anchors a cell keeps rows for


class Outlines(list):
    """Pavement outline polygons with their bounding boxes (lo, hi: (n, 2)), for exitsigns._clear."""

    def __init__(self, polygons):
        super().__init__(polygons)
        self.lo = np.array([p.min(0) for p in polygons]).reshape(-1, 2)
        self.hi = np.array([p.max(0) for p in polygons]).reshape(-1, 2)


class Pavements(list):
    """Immutable source ribbons (fid, spec, line, width) with their outlines and bounded, elevation-free plans
    (exit gores: exitsigns._gore; merge signs: mergesigns.plans)."""
    def __init__(self, rows=(), outlines=()):
        super().__init__(rows)
        self.outlines = Outlines(list(outlines)) if outlines else None
        self.gore_plans = OrderedDict()
        self.gore_lock = threading.Lock()
        self.plans = {}


_rows_lock = threading.Lock()


def cached_rows(feats, name, key, make):
    """Keep a bounded set of clean and provisional rows separately. Provisional hits replay
    their fault until mapdata replaces the layer, as for the renderer's level ranges."""
    import revisit

    st = feats.__dict__
    with _rows_lock:
        memo = st.setdefault(name, {})
        got = memo.get(key)
    if got is not None:
        return got
    got = roads._short_get(st, name, key)
    if got is not roads._MISS:
        return got
    with roads._making(st) as mk:
        got = make()
    reason = mk.reason
    if reason is None and "_bnge_fallback" in st:
        # A stand-in layer faults before the row build starts (mapdata._cell_collect).
        reason = "layer"
        revisit.fault(here=True)
    with _rows_lock:
        if reason is not None:
            fa = st.get("_faulty") or {}
            old = [k for k in list(fa) if type(k) is tuple and k[0] == name]
            for k in old[:max(0, len(old) - CELL_FRAMES + 1)]:
                fa.pop(k, None)
            return roads._short_put(st, name, got, reason, key)
        if len(memo) >= CELL_FRAMES:
            memo.pop(next(iter(memo)))
        memo[key] = got
    return got


def cell_specs(feats, urban=None, widths=None, left_hand=False):
    """The sign pavement and the speed signs share the road renderer's widths and lane counts."""
    key = (urban, widths, bool(left_hand), feats.__dict__.get('_lanes_built'))
    return cached_rows(feats, '_sign_specs', key, lambda: roads.road_specs(feats, urban, widths, left_hand))


def spec(value, link=False, left_hand=False):
    import franceroads

    sides = roads.walk_sides(value, left_hand) if roads.has_sidewalks(value) else ()
    drive, lanes = roads.lane_layout(value) if value.oneway and (link or value.cls in ('motorway', 'trunk')) else (None, None)
    if franceroads.enabled(value) and franceroads.motorway_mainline(value):
        painted, lanes = franceroads.paint_layout(value)
        # One or two lanes have no off-centre separators. Keep the available
        # pavement for toll openings there. Wider grids must follow the ink.
        if lanes > 2:
            drive = painted
    offset = roads.driving_offset(value) if lanes is not None else 0.
    # The French paint uses the pavement centre. Keep the road's driving offset separately.
    paint_offset = 0. if lanes is not None and franceroads.enabled(value) else None
    return Spec(value.width, value.cls, value.oneway, value.dir, link, value.kmh, value.walk, sides, drive, lanes,
                offset, value.kind, paint_offset)


def cross(points):
    return (points[:, 3:5] if points.shape[1] == 5 else
            roads.offset_polyline(points, 1.)[:, :2] - points[:, :2])


def pavement(value, points, frame=None, left_hand=False):
    return points, value.width


def is_link(feats, i):
    return roads._rule_value(feats.rules.get('subclass'), i) == 'link'


def feature_id(feats, i):
    """'osm:w<way id>:<feature id>' for a segment from an OpenStreetMap way (Overture's src_record "w<id>@<v>"),
    which exitsigns._way_id reads to match a sign's ramp and mainline ways; else the feature id."""
    rec = feats.attrs.get('src_record')
    wid = railtags.way_id(str(rec[i])) if rec is not None else None
    return f'osm:w{wid}:{feats.ids[i]}' if wid else str(feats.ids[i])


def way_ids(feats, i):
    """OSM ways joined into this generated road; their directed geometry is matched separately."""
    parts = roads.lane_tag_parts(feats, i)
    ids = {str(wid) for _, _, wid, _ in parts if str(wid).isdecimal()}
    import lanesections

    # Native lane sections keep the clipped source intervals and clear the
    # old whole-road lane tags. Preserve the identity of that actual section.
    table = feats.rules.get('src_ways')
    if table is not None and lanesections.profile(feats, i):
        ids.update(wid for rec, a, b in table.for_feature(i) if b-a > 1e-5
                   and (wid := railtags.way_id(str(rec))))
    return frozenset(map(int, ids))


def outline(value, line, frame=None, left_hand=False, link=False):
    """Use the beta renderer's centreline, width and mitered offsets unchanged."""
    return spec(value, link, left_hand), line, value.width


def polygon(line, width):
    """The closed pavement outline of a centre line with a scalar or per-vertex width."""
    offset = cross(line) * np.reshape(width, (-1, 1)) / 2
    a, b = line[:, :2] + offset, line[:, :2] - offset
    return np.vstack([a, b[::-1], a[:1]])


class Context(signcontext.Context):
    def __init__(self, cell, urban=None, widths=None):
        super().__init__(cell)
        self.urban, self.widths = urban, widths
        self._hoods = OrderedDict()
        self._surface = None

    def _cell_rows(self, feats, frame, left_hand):
        """(rows, outlines) of one decoded map cell in frame (kept on the cell for CELL_FRAMES anchors)."""
        key = (frame.lat0, frame.lon0, frame.h0, bool(left_hand), self.urban, self.widths,
               feats.__dict__.get('_lanes_built'))
        return cached_rows(feats, '_sign_rows', key, lambda: self._make_rows(feats, frame, left_hand))

    def _make_rows(self, feats, frame, left_hand):
        rows, polys = [], []
        specs = cell_specs(feats, self.urban, self.widths, left_hand)
        placement = roads.placement_context([feats], self.urban, self.widths, left_hand)  # (as the road tiles draw)
        for i, value in enumerate(specs):
            if value is None:
                continue
            fid = feature_id(feats, i)
            link = is_link(feats, i)
            aliases = way_ids(feats, i) if value.oneway and value.cls in ('motorway', 'trunk') else frozenset()
            for ring in roads.ground_parts(feats, i):
                if len(ring) < 2:
                    continue
                ring = placement.ring(frame, feats, i, ring, value)
                e, n = mapgeom.enu_xy(feats, frame, ring)
                line = np.c_[e, n, np.zeros(len(ring))]
                sp, line, width = outline(value, line, frame, left_hand, link)
                if aliases:
                    sp = sp._replace(way_ids=aliases)
                if link and sp.cls == 'motorway' and sp.oneway and sp.dir == 1 and getattr(value, 'france', False):
                    import frentrygantries

                    # Carry the paint generator's verified interval separately.
                    # Every other consumer retains the ordinary road specification.
                    if frentrygantries.signed_approach(feats, i, value, None):
                        a, b, way, tags = frentrygantries.entry_lane_parts(feats)[i][-1]
                        sp = sp._replace(way_ids=aliases | {int(way)}, entry_lanes=(int(way), a, b, int(tags['lanes'])))
                rows.append((fid, sp, line, width))
                polys.append(polygon(line, width))
        return rows, polys

    def pavements(self, frame, points, left_hand=False, margin=signcontext.MARGIN_M):
        """The pavement rows of the map cells within signcontext.MARGIN_M of points (lon, lat), each feature once,
        in cell order (the same Pavements object while it is kept: its plans are reused)."""
        points = np.asarray(points, float).reshape(-1, 2)
        if not len(points):
            return Pavements()
        pad = margin / 110540.
        lon_pad = pad / max(.01, float(dnp.cos(np.radians(points[:, 1])).min()))
        keys = tuple(mapcells.cells_near_points(points[:, 1], points[:, 0], pad, lon_pad))
        hood = (frame.lat0, frame.lon0, frame.h0, bool(left_hand), keys)
        with self.lock:
            got = self._hoods.get(hood)
            if got is not None:
                self._hoods.move_to_end(hood)
                return self._hit(got)
        got, keep = self._read(keys, lambda cells: self._combine(cells, frame, left_hand))
        if keep:
            with self.lock:
                self._hoods[hood] = got
                while len(self._hoods) > NEIGHBOURHOODS:
                    self._hoods.popitem(last=False)
        return got

    def _combine(self, cells, frame, left_hand):
        rows, polys, seen = [], [], set()
        for feats in cells:
            if feats is None or not len(feats):
                continue
            cell_rows, cell_polys = self._cell_rows(feats, frame, left_hand)
            fids = set()
            for row, poly in zip(cell_rows, cell_polys):
                if row[0] in seen:
                    continue            # (a line is whole in every cell it crosses)
                fids.add(row[0])
                rows.append(row)
                polys.append(poly)
            seen |= fids
        result = Pavements(rows, polys)
        import roadsurf3
        if roadsurf3.ON and self.cell is not None and any(
                r[1].paint_offset is not None and r[1].cls in roadsurf3.V3_CLASSES for r in rows):
            from functools import partial
            import frsignsurface

            with self.lock:
                if self._surface is None:
                    self._surface = frsignsurface.Ground(self.cell, self.urban, self.widths)
            result.welded = partial(self._surface.boundaries, frame, left_hand)
        return result

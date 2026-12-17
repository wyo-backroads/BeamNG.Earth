"""French mapped paths on the terrain itself (BNE_FR_ROADS).

Only ground pieces have a footprint. A small transverse correction follows the
centreline's local longitudinal grade. Render, collision and placement sample
the same grader. No extra path mesh, vehicle plan, navigation edge or asset.
"""
from collections import OrderedDict, namedtuple
import logging
import time

import numpy as np

import franceroads

log = logging.getLogger("earthd.frpaths")
WIDTH = {"path": 1.2, "footway": 1.8, "cycleway": 2.6}
GAIN = {"rock": .12, "grass": .18, "dirt": .30, "gravel": .52, "cobble": .78, "paved": .86}
Profile = namedtuple("Profile", "width kind gain")
MAX_CELLS = 12   # per planner, geometric projections only, no sampled terrain
PROBE_M = 1.5


def profile(feats, i, *, walk_checked=False):
    """Ground influence. Preserve existing stairs, historic paving, surveyed
    sidewalks, crossings and streets already drawn by the road renderer."""
    if not franceroads.ON:
        return None
    import europewalks
    import mapgeom
    import roads

    attrs = feats.attrs
    if "class" not in attrs or feats.kind[i] != mapgeom.LINE:
        return None
    cls = str(attrs["class"][i])
    if cls not in WIDTH or ("subtype" in attrs and str(attrs["subtype"][i]) != "road"):
        return None
    if roads.unbuilt(feats, i) or (cls == "cycleway" and roads.cycle_streets(feats)[i]):
        return None
    tags = {str(attrs[k][i]) for k in ("osm_highway", "osm_footway", "subclass") if k in attrs}
    tags.add(str(roads._rule_value(feats.rules.get("subclass"), i)))
    if tags.intersection(("steps", "stairs", "sidewalk", "crossing", "traffic_island", "platform")):
        return None
    # A whole-way hint can signal an off-ground path when Overture
    # omitted its intervals. Explicit intervals preserve both approaches.
    separate = roads._osm(feats, "layer", i) or any(
        str(attrs[k][i]).strip().lower() not in ("", "0", "no", "false", "none", "nan")
        for k in ("osm_bridge", "osm_tunnel") if k in attrs)
    if separate and not roads.tag_level_ranges(feats, i):
        return None
    if not franceroads.french_feature(feats, i):
        return None
    if not walk_checked and europewalks.mapped_walk(feats, i) is not None:
        return None
    raw = roads._surface_value(feats, i)
    token = roads.surface_token(raw)
    if token in roads.ROCKISH:
        kind = "rock"
    elif token in roads.GRASSY:
        kind = "grass"
    else:
        kind = roads.surface_kind("track" if cls == "path" else "residential", raw)
    width = roads._osm(feats, "width", i, .5, 6.)
    if width is None:
        try:
            width = float(roads._rule_value(feats.rules.get("width"), i))
        except (TypeError, ValueError):
            width = None
    if width is None or not .5 <= width <= 6.:
        width = WIDTH[cls]
    return Profile(width, kind, GAIN[kind])


def index(frame, feats):
    """A whole source cell, not clipped to a tile. Retain true span ends."""
    import fast
    import mapgeom
    import roads

    if feats is None or not len(feats) or "class" not in feats.attrs:
        return None
    rows = []
    for i in np.flatnonzero(np.isin(feats.attrs["class"], tuple(WIDTH))):
        p = profile(feats, i)
        if p is None:
            continue
        for ring in roads.ground_parts(feats, i):
            e, n = mapgeom.enu_xy(feats, frame, ring)
            a = np.empty((len(e) - 1, 6), np.float64)
            a[:, 0], a[:, 1], a[:, 2], a[:, 3] = e[:-1], n[:-1], e[1:], n[1:]
            a[:, 4], a[:, 5] = p.width / 2., p.gain
            rows.append(a)
    if not rows:
        return None
    fast.require(fast.MIN_VERSION, "FrPathIndex")
    return fast._ef.FrPathIndex(np.concatenate(rows))


def indexes(planner, keys):
    """Bound live indices independently of the serialized vehicle plans.
    Missing layers are retried. A provisional index lives no longer than
    the short-lived road facts it uses and carries their revisit fault."""
    if not franceroads.ON or planner.md is None or planner.elev_raw is None:
        return []
    import revisit
    import roads
    build = revisit.active_build()
    result = []
    for key in keys:
        if not hasattr(key, "bounds"):
            continue
        x0, y0, x1, y1 = key.bounds()
        if x0 > 9.8 or x1 < -5.3 or y0 > 51.2 or y1 < 41.3:
            continue
        with planner.lock:
            cache = planner.__dict__.setdefault("_path_indexes", OrderedDict())
            entry = cache.get(key)
            if entry is not None and (entry[1] is None or time.monotonic() < entry[1]):
                cache.move_to_end(key)
                if entry[1] is not None:
                    revisit.fault(lidar=True, here=True)
                if entry[0] is not None:
                    result.append(entry[0])
                continue
            if build is not None:
                misses = planner.__dict__.setdefault("_path_misses", OrderedDict())
                last = misses.get(key)
                if last and last[0] is build and time.monotonic() < last[1]:
                    revisit.fault(here=True)
                    continue
        before = revisit.thread_faults(), revisit.thread_lidar_faults()
        try:
            feats = planner.md.cell(key, layers=("roads",), kind="demand").layers.get("roads")
        except Exception as exc:
            # Failed reads are never complete. Coalesce bursts within this
            # attempt only. A new generation can immediately observe recovery.
            if build is not None and isinstance(exc, (OSError, TimeoutError)):
                with planner.lock:
                    misses[key] = (build, time.monotonic() + 0.5)
                    misses.move_to_end(key)
                    while len(misses) > MAX_CELLS:
                        misses.popitem(last=False)
            log.debug("path layer %s unavailable: %s", key, exc)
            revisit.fault(here=True)
            continue
        got = index(planner.frame, feats)
        if feats is not None and before[0] == revisit.thread_faults():
            short = before[1] != revisit.thread_lidar_faults() or feats.__dict__.get("_lidar_rule")
            expires = time.monotonic() + roads.FACTS_SHORT_S if short else None
            with planner.lock:
                cache[key] = (got, expires)
                while len(cache) > MAX_CELLS:
                    cache.popitem(last=False)
        if got is not None:
            result.append(got)
    return result


def apply(planner, cells, pack, e, n, lat, lon, base, out, race=None, covers=None):
    """Apply only to undisturbed land, after every higher-priority pass.
    Never lift the bed under a span. Steep edges retain their relief."""
    import fast
    import revisit
    ids, samples = fast._ef.frpath_hits(cells, e, n)
    if not len(ids):
        return
    keep = base[ids] == out[ids]
    for mask in (race, covers):
        if mask is not None:
            keep &= ~mask[ids]
    if pack.n:
        x, y = e[ids], n[ids]
        reach = float(np.max(pack.h)) + .6
        segs = pack.near(x.min() - reach, y.min() - reach, x.max() + reach, y.max() + reach)
        if segs is not None:
            keep &= ~fast._ef.points_near_segments(np.column_stack((x, y)), segs[0], segs[1], segs[4] + .6)
    ids, samples = ids[keep], samples[keep]
    if not len(ids):
        return
    if planner.water is not None or planner.wet is not None:
        try:
            depth = (planner.water(lat[ids], lon[ids])[0] if planner.water is not None
                     else planner.wet(lat[ids], lon[ids]))
        except Exception as exc:
            log.debug("path water mask unavailable: %s", exc)
            revisit.fault(here=True)
            return
        dry = np.broadcast_to(np.asarray(depth) <= 0., ids.shape)
        ids, samples = ids[dry], samples[dry]
    # Query only actual footprint hits. Never load terrain for remote ends
    # of long trails or recurse through bridge/vehicle planning.
    for start in range(0, len(ids), 8192):
        ix = ids[start:start + 8192]
        x, y, strength = samples[start:start + 8192].T
        la, lo, _ = planner.frame.enu_to_geodetic(x, y, 0.)
        target = np.asarray(planner.elev_raw(la, lo), np.float64).reshape(-1)
        dz = target - base[ix]
        dz[~np.isfinite(dz)] = 0.
        # Below 12 cm the surface gain applies in full. By 30 cm the
        # correction disappears (adjoining walls, embankments and cuts).
        attenuation = np.clip((.30 - np.abs(dz)) / .18, 0., 1.)
        out[ix] += dz * strength * attenuation


class Bridge(tuple):
    """A normal footbridges.parts three-tuple with two ground approach probes."""
    def __new__(cls, part, probes):
        instance = tuple.__new__(cls, part)
        instance.landing_probes = probes
        return instance


def bridge(frame, cells, part):
    """Use a mapped continuation at each end, including ranged bridges
    within one way. If absent sample along that end's own outgoing axis."""
    import dnp
    import mapgeom
    import railways
    import roads

    _, xy, width = part
    ends = xy[[0, -1]]
    left = railways._left(xy)[[0, -1]]
    outward = left[:, ::-1] * np.array([[-1., 1.], [1., -1.]])
    approaches = ends + outward * PROBE_M
    best = [None, None]
    for feats in cells:
        if feats is None or not len(feats) or "class" not in feats.attrs:
            continue
        boxes = feats.boxes(frame)
        for j, (x, y) in enumerate(ends):
            hit = ((boxes[:, 2] >= x - .25) & (boxes[:, 0] <= x + .25)
                   & (boxes[:, 3] >= y - .25) & (boxes[:, 1] <= y + .25))
            for i in np.flatnonzero(hit):
                if str(feats.attrs["class"][i]) not in WIDTH or roads.unbuilt(feats, i):
                    continue
                for ring in roads.ground_parts(feats, i):
                    points = np.column_stack(mapgeom.enu_xy(feats, frame, ring))
                    for run in (points, points[::-1]):
                        if dnp.hypot(*(run[0] - ends[j])) > .25:
                            continue
                        s = railways._arc(run)
                        if s[-1] < PROBE_M:
                            continue
                        probe = np.array([dnp.interp(PROBE_M, s, c) for c in run.T])
                        cosine = float(np.sum((probe - ends[j]) * outward[j])) / PROBE_M
                        rank = (cosine, str(feats.ids[i]), *probe)
                        if cosine > .25 and (best[j] is None or rank > best[j]):
                            best[j], approaches[j] = rank, probe
    offset = left * (width / 2.)
    return Bridge(part, np.stack((approaches, ends + offset, ends - offset), axis=1).reshape(-1, 2))


def fitted_deck(xy, width, zg, extra, crossers):
    """Return centre elevation and half the crossfall. Safety and the
    original straight profile take precedence over unsafe tangent fits."""
    import fast
    import footbridges
    import railways
    s = railways._arc(xy)
    if len(s) < 3 or not np.isfinite(zg).all() or not np.isfinite(extra).all() or (np.diff(s) <= 0.).any():
        return None
    probes = np.column_stack((zg[[0, -1]], extra.reshape(2, 3)))
    z, tilt = fast._ef.frpath_deck(s, probes, width / 2., PROBE_M).T
    # All nearby lanes, not just a railway's own at-grade crossings.
    # Keep a real carriageway under the span clear. A neighbouring lane
    # beside a parallel cycleway or a road joint at a landing is not a
    # crossing underneath (the same end allowance as footbridges.deck).
    road = footbridges._over_roads(xy, crossers)
    mid = (s >= footbridges.END_M) & (s <= s[-1] - footbridges.END_M)
    if not mid.any():
        return None

    def clear(low):
        room = low - zg - footbridges.DECK_D
        return (not np.any(room[mid & road] < footbridges.CLEAR_ROAD_M)
                and not np.any(low[mid] < zg[mid] - footbridges.BURIED_M)
                and room[mid].max() >= footbridges.CLEAR_GROUND_M)

    if clear(z - np.abs(tilt)):
        return z, tilt
    straight = zg[0] + (zg[-1] - zg[0]) * s / s[-1]
    if clear(straight):
        return straight, np.zeros_like(straight)
    return None


def landing_edges(s, width, z, tilt, probes):
    """Fit supported corners independently without moving the centre.
    Split only the terminal strip if the measured height is within the
    deck's crossfall limit and the edge can reach its next station."""
    left, right = z + tilt, z - tilt
    current = np.column_stack((left[[0, -1]], right[[0, -1]]))
    neighbour = np.column_stack((left[[1, -2]], right[[1, -2]]))
    run = np.array([s[1], s[-1] - s[-2]])[:, None]
    target = probes.reshape(2, 3)[:, 1:]
    supported = ((np.abs(target - z[[0, -1], None]) <= .12 * width / 2.)
                 & (np.abs(target - neighbour) <= .22 * run)
                 & (np.abs(target - current) > .005))
    current[supported] = target[supported]
    left[[0, -1]], right[[0, -1]] = current.T
    return left, right, supported.any(axis=1)

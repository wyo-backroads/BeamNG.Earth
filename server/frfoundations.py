"""Remove roof returns from the terrain beneath confirmed French industrial footprints.

The block's existing site pads are applied *after* its reusable height chunks. The same
records fit building corners, grade the collision lattice and feed the cliff sampler.
The only modification outside the polygon is a short apron checked against transport.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

import dnp
import fast
import frsurfaces
import grading
import mapcells
import mapgeom
import polygon
import sportsgrade
import sportssource


TANKS = ("storage_tank", "tank", "oil_tank", "silo", "grain_silo", "gasometer", "digester", "slurry_tank")
ENCLOSED = ("warehouse", "industrial", "factory", "manufacture", "hangar", "distribution_centre", "storage")
REACH = 6.0
MAX_SPAN = 800.


@dataclass
class _Footing:
    outer: np.ndarray
    area: float
    probes: tuple | None = None


def _rows(cells, box, frame):
    """Select overlapping outlines first. Recover clipped pieces only for these sources."""
    selected = defaultdict(list)
    for layer in ("buildings", "infrastructure"):
        for cell in cells:
            f = cell.layers.get(layer)
            if f is None or not len(f) or "class" not in f.attrs:
                continue
            cls = f.attrs["class"]
            ok = np.isin(cls, TANKS + ENCLOSED if layer == "buildings" else TANKS) & (f.kind == mapgeom.POLYGON)
            if not ok.any():
                continue
            bb = f.boxes(frame)
            ok &= ((bb[:, :2] <= box[2:]) & (bb[:, 2:] >= box[:2])).all(1)
            for i in np.flatnonzero(ok):
                if layer == "infrastructure":
                    import worldprops
                    if not worldprops._at_ground(f, i):
                        continue
                source = str(f.attrs.get("src_record", f.ids)[i] or f.ids[i]).split("@")[0]
                selected[source].append((f, i))
    return selected


def _water_towers(cells, frame, box):
    """The stock French shaft plus its narrow apron. The tank at the top can contaminate a wider patch."""
    import worldprops
    seen = set()
    for cell in cells:
        f = cell.layers.get("infrastructure")
        if f is None or not len(f) or "class" not in f.attrs:
            continue
        for i in np.flatnonzero(np.isin(f.attrs["class"], tuple(sorted(worldprops.WATER_CLASSES)))):
            if f.ids[i] in seen or f.kind[i] not in (mapgeom.POINT, mapgeom.POLYGON) or not worldprops._at_ground(f, i):
                continue
            seen.add(f.ids[i])
            xy = worldprops._ring_xy(f, i, frame)
            if xy is None or not sportsgrade._overlap(xy, box):
                continue
            point = np.asarray(worldprops._centre(xy))
            if not worldprops._french_water(*worldprops._ll(frame, *point)):
                continue
            height = worldprops._water_height(f, i)
            if not 10. <= height <= 120.:
                height = worldprops.FR_WATER_H
            # Use the source centre rather than rounding tile-relative XY for the apron.
            support = worldprops.water_support(0., 0., height)
            radius = worldprops.FR_PAD_RADIUS * height / worldprops.FR_WATER_H
            rim = point + support[-16:] * (1. + 2. / radius)
            ring = np.vstack((rim, rim[0]))
            yield _Footing(ring, sportsgrade._area(ring),
                           (point + support[-16:] * (1. + 5. / radius), point + support))


def _footprints(md, frame, box):
    active = sportsgrade._grow(box, REACH)
    water_box = sportsgrade._grow(active, 12.)
    keys = sportsgrade._keys(frame, water_box)
    layers = ("buildings", "infrastructure")
    cells = mapcells.load_cells(md, keys, layers)
    yield from _water_towers(cells, frame, water_box)
    first = _rows(cells, active, frame)
    clipped = {k for k, rows in first.items() if all(f.clipped is not None and f.clipped[i] for f, i in rows)}
    if clipped:
        halo = sportsgrade._grow(active, MAX_SPAN)
        more = sorted(set(sportsgrade._keys(frame, halo)) - set(keys))
        for k, rows in _rows(mapcells.load_cells(md, more, layers), halo, frame).items():
            if k in clipped:
                first[k].extend(rows)
    for key, rows in sorted(first.items()):
        if any(bool(sportssource._value(f, "is_underground", i, False))
               or any(abs(float(sportssource._value(f, col, i, 0.) or 0.)) > .1
                      for col in ("min_floor", "min_height", "level")) for f, i in rows):
            continue
        f, i = rows[0]
        centre = np.asarray([sportssource._value(f, k, i, np.nan) for k in ("cx", "cy")])
        for part in sportssource.source_parts(rows, centre):
            # A courtyard, split-level compound or invalid shell is not one contiguous slab.
            if len(part) != 1 or not 4 <= len(part[0]) <= 2048 or not np.isfinite(part[0]).all():
                continue
            ring = np.column_stack(mapgeom.enu_xy(None, frame, part[0]))
            if not sportsgrade._overlap(ring, active) or np.max(np.ptp(ring, axis=0)) > MAX_SPAN:
                continue
            area = sportsgrade._area(ring)
            if area < (80. if f.attrs["class"][i] in TANKS else 320.):
                continue
            yield _Footing(ring, area)


def _sample_points(ring):
    """Uniform perimeter stations, exterior normals on either winding, plus an interior grid."""
    line = np.vstack((ring, ring[0]))
    stations = grading.resample(line, 6.)[0][:-1]
    if len(stations) < 4:
        return None
    chord = np.roll(stations, -1, axis=0) - np.roll(stations, 1, axis=0)
    normal = chord[:, ::-1] * np.array([-1., 1.]) / np.maximum(dnp.norm(chord, axis=1), .01)[:, None]
    out = np.concatenate((stations + 4. * normal, stations - 4. * normal))
    out = out[~polygon.contains_points(ring, out)]
    out = out[fast._ef.polyline_dist(line, out) > 2.5]
    if len(out) < len(stations) * .6:
        return None
    return out, sportsgrade._samples((ring,))


def _level(outside, inside):
    """Require a level perimeter and a substantial raised interior, never a hillside ramp."""
    if not np.isfinite(outside).all() or not np.isfinite(inside).all():
        import revisit
        revisit.fault(here=True)
        return None
    apron = np.sort(outside)
    if apron[-1 - len(apron) // 10] - apron[len(apron) // 10] > 2.0:
        return None
    base = round(float(np.median(apron)) * 20.) / 20.
    if np.count_nonzero(inside >= base + 2.5) < max(3, len(inside) * .2):
        return None
    return base


def _fit(md, dem, frame, box):
    pending = []
    for field in _footprints(md, frame, box):
        points = field.probes or _sample_points(field.outer)
        if points is not None:
            pending.append((field, *points))
    if not pending:
        return []
    xy = np.concatenate([p for _, outer, inner in pending for p in (outer, inner)])
    lat, lon, _ = frame.enu_to_geodetic(*xy.T, 0.)
    heights = dem.sample(np.round(lat, 8), np.round(lon, 8), grading.PROFILE_ZOOM)
    heights = np.broadcast_to(heights, lat.shape)
    raised, start = [], 0
    for field, outside, inside in pending:
        middle = start + len(outside)
        end = middle + len(inside)
        level = _level(heights[start:middle], heights[middle:end])
        if level is not None:
            raised.append((field, level))
        start = end
    if not raised:
        return []
    pavement = sportsgrade._pavement(md, frame, [f for f, _ in raised], industrial=True)
    # The native footprint kernel indexes by segment extent including half-width.
    # Inflate by the widest possible apron to retain roads just outside each shell.
    maximum = sportsgrade.CORE_MARGIN_M + 2.5
    if pavement:
        rings = [f.outer[:-1] if np.array_equal(f.outer[0], f.outer[-1]) else f.outer for f, _ in raised]
        offsets = np.r_[0, np.cumsum([len(r) for r in rings])].astype(np.int64)
        seg = np.concatenate([np.c_[line[:-1], line[1:]] for _, line in pavement])
        half = np.concatenate([np.full(len(line) - 1, h + maximum) for h, line in pavement])
        _, depth, _ = fast._ef.footprint_road_overlap(np.concatenate(rings), offsets, seg, half, .5)
        clear = maximum - np.asarray(depth)
    else:
        clear = np.full(len(raised), np.inf)
    records = []
    for (field, level), room in zip(raised, clear):
        # Keep even narrow service drives clear. Never flatten across a live rail siding.
        for margin, shoulder in ((sportsgrade.CORE_MARGIN_M, 2.), (1.5, .85), (.8, .55)):
            if room >= margin + shoulder + .3:  # 0.5 m outline sampling plus clearance
                records.append((field.area, level, shoulder, [field.outer.tolist()], margin))
                break
    return records


def mapped(md, dem, frame, box):
    import roadrecovery
    if md is None or dem is None or not frsurfaces.frame_in_france(frame, box):
        return []
    return roadrecovery.detail("industrial foundation samples", _fit, md, dem, frame, box,
                               fallback=[], recovery_tile=(frame.lat0, frame.lon0, *box[:2]))


def wrap(md, dem, frame, box, elev):
    if md is None or dem is None or not frsurfaces.frame_in_france(frame, box):
        return elev
    # Empty vegetation and inactive far building tiles should not request extra layers.
    sample = None

    def corrected(lat, lon):
        nonlocal sample
        if sample is None:
            sample = sportsgrade.Grade(frame, mapped(md, dem, frame, box)).wrap(elev)
        return sample(lat, lon)

    return corrected


def geowrap(md, dem, gx, gy, elev):
    import geotiles
    tile = geotiles.geobox(gx, gy)
    return wrap(md, dem, tile.frame, tile.box, elev)


def cache_parts(frame, box):
    """Also retire pre-correction stale generation notes without evicting other countries."""
    return ("fr-industrial-ground-v1",) if frsurfaces.frame_in_france(frame, box) else ()

"""Sports facilities from the map's existing land-use and infrastructure layers."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

import areaprops
import mapgeom

MAX_SPAN_M = 320.
_DEGREES = 1.e9  # snap independently clipped edges to the same sub-millimetre points
_CENTER_TOL = 1.e-6
_LANE_M = 1.22


@dataclass(frozen=True)
class Site:
    key: str
    sport: str
    sports: tuple
    surface: str
    geometry: int
    parts: tuple
    tags: dict
    name: str


@dataclass(frozen=True)
class _Source:
    index: int
    key: str
    geometry: int
    sports: tuple
    surface: str
    tags: dict
    name: str
    center: np.ndarray
    clipped: bool


def _value(feats, name, i, default=''):
    values = feats.attrs.get(name)
    return values[i] if values is not None else default


def free_flight(tags):
    """Flight sites use leisure=pitch for the open area, including sloping take-offs."""
    activities = {s.strip().lower() for s in str(tags.get("sport") or "").split(";") if s.strip()}
    if activities:
        return activities <= {"free_flying", "paragliding", "hang_gliding"}
    return tags.get("free_flying:site") in {"landing", "takeoff", "takeoff;landing"}


def open_ground(tags):
    """Terrain use for open courses mapped as pitches. Keep the exclusion
    mask, but never fit a playing slab or a level sports pad to the course.
    An explicitly mixed use with a playing sport retains its normal layout.
    """
    if free_flight(tags):
        return "grass"
    sports = {s.strip().lower() for s in str(tags.get("sport") or "").split(";") if s.strip()}
    if sports and sports <= {"motocross", "enduro", "motocross_racing", "motorcycle_trial", "bmx"}:
        return "dirt"
    if sports and sports <= {"karting", "motor", "motor_sport", "motorsport", "motorcycling"}:
        return "course"
    return None


def classify(feats, i):
    """(canonical sports, surface, tags) for an outdoor pitch or athletics track, or None."""
    kind = feats.kind[i]
    if kind not in (mapgeom.POLYGON, mapgeom.LINE):
        return None
    cls = areaprops._cls(feats, i)
    raw = str(_value(feats, 'tags', i))
    if cls not in ('pitch', 'track') and ('leisure' not in raw or not ('pitch' in raw or 'track' in raw)):
        return None
    tags = areaprops._tags(feats, i)
    leisure = tags.get('leisure', cls)
    if (leisure not in ('pitch', 'track') or tags.get('location') in ('roof', 'rooftop', 'underground')
            or any(tags.get(k) == 'yes' for k in ('indoor', 'covered', 'disused', 'abandoned'))):
        return None
    try:
        if abs(float(tags.get('layer', _value(feats, 'level', i, 0.)))) > .01:
            return None
    except (TypeError, ValueError):
        return None

    from sportlayouts import canonical

    sports = tuple(dict.fromkeys(s for name in tags.get('sport', '').split(';')
                                 if (s := canonical(name.strip())) and s != 'multi'))
    if leisure == 'track':
        if 'athletics' not in sports:
            return None
        sports = ('athletics',)
    elif kind != mapgeom.POLYGON:
        return None
    surface = tags.get('surface') or str(_value(feats, 'surface', i)).strip().lower()
    return sports or ('multi',), surface.removeprefix('recreation_'), tags


def line_width(tags):
    """Width of athletics mapped as a centreline, using the mapped width or lane count when present."""
    try:
        width = float(str(tags.get('width', '')).strip().removesuffix('m').strip())
    except ValueError:
        width = 0.
    if np.isfinite(width) and width > 0.:
        return min(14., max(_LANE_M, width))
    try:
        lanes = int(tags.get('lanes', 4))
    except (TypeError, ValueError):
        lanes = 4
    return min(10, max(1, lanes)) * _LANE_M


def _rows(feats):
    found = []
    for i, kind in enumerate(feats.kind):
        selected = classify(feats, i)
        if selected is None:
            continue
        sports, surface, tags = selected

        key = str(_value(feats, 'src_record', i)).partition('@')[0] or str(feats.ids[i])
        name = str(_value(feats, 'name', i))
        center = np.asarray([_value(feats, 'cx', i, np.nan), _value(feats, 'cy', i, np.nan)], dtype=np.float64)
        clipped = feats.clipped is not None and bool(feats.clipped[i])
        found.append(_Source(i, key, int(kind), sports, surface, tags, name, center, clipped))
    return tuple(found)


def _table_rows(feats):
    if '_sport_source_rows' not in feats.__dict__:
        feats.__dict__['_sport_source_rows'] = _rows(feats)
    return feats.__dict__['_sport_source_rows']


def classifications(feats):
    """Admitted source rows as (row index, sports, surface, tags), shared by terrain masks and detail."""
    return ((row.index, row.sports, row.surface, row.tags) for row in _table_rows(feats))


def _chain_rings(rings):
    """Cancel shared clip edges and follow the remaining directed boundaries."""
    events, edges = defaultdict(lambda: defaultdict(int)), set()
    for ring in rings:
        coordinates = [tuple(p) for p in np.rint(ring * _DEGREES).astype(np.int64)]
        if len(coordinates) < 3:
            continue
        for a, b in zip(coordinates, coordinates[1:] + coordinates[:1]):
            if a == b:
                continue
            if a[0] != b[0] and a[1] != b[1]:
                if (b, a) in edges:
                    edges.remove((b, a))
                else:
                    edges.add((a, b))
                continue
            fixed = int(a[0] != b[0])
            u, v = a[1 - fixed], b[1 - fixed]
            cuts = events[(fixed, a[fixed])]
            cuts[u] += 1
            cuts[v] -= 1

    # Splitting at every vertex on the clip line also cancels a shared edge that was split on just one side.
    for (axis, position), cuts in sorted(events.items()):
        count, previous = 0, None
        for station, delta in sorted(cuts.items()):
            if count:
                a, b = ((position, previous), (position, station)) if axis == 0 else ((previous, position), (station, position))
                edges.add((a, b) if count > 0 else (b, a))
            count += delta
            previous = station

    following = dict(edges)
    if len(following) != len(edges):
        return []
    closed = []
    for start in sorted(following):
        if start not in following:
            continue
        path, end = [start], following.pop(start)
        while end != start and end in following:
            path.append(end)
            end = following.pop(end)
        if end != start or len(path) < 3:
            return []
        closed.append(np.asarray(path + [start], np.float64) / _DEGREES)
    return closed


def source_parts(rows, expected):
    """Recover a complete map footprint from (features, index) rows sharing a source ID."""
    for feats, index in rows:
        if feats.clipped is None or not feats.clipped[index]:
            return feats.parts(index)
    # One clipped piece cannot supply the court's dimensions, even when its fragment looks rectangular.
    fragments, stamps = [], set()
    for feats, index in rows:
        for part in feats.parts(index):
            if not part:
                continue
            stamp = tuple(ring.tobytes() for ring in part)
            if stamp not in stamps:
                stamps.add(stamp)
                fragments.append(part)
    if len(fragments) < 2:
        return []
    outside = _chain_rings(part[0] for part in fragments)
    if not outside:
        return []

    points = np.concatenate(outside)
    actual = (points.min(axis=0) + points.max(axis=0)) / 2.
    if not np.isfinite(expected).all():
        return []
    # The provider's bbox columns have float32 precision, unlike the original geometry's coordinates.
    tolerance = np.maximum(_CENTER_TOL, 1.5 * np.abs(np.spacing(expected.astype(np.float32))))
    if np.any(np.abs(expected - actual) > tolerance):
        return []
    holes = [r for part in fragments for r in part[1:]]
    joined_holes = _chain_rings(holes)
    if holes and not joined_holes:
        return []
    if not joined_holes:
        return [[ring] for ring in outside]

    from signplacement import inside

    # Test in local-scale coordinates because on-edge tolerances in inside() are in metres.
    def local(ring):
        return (ring - expected) * 111_320.

    parts = [[ring] for ring in outside]
    for hole in joined_holes:
        owner = next((part for part in parts if inside(local(hole)[0], local(part[0]))), None)
        if owner is None:
            return []
        owner.append(hole)
    return parts


def sites(frame, box, land_use, infrastructure=()):
    """Mapped outdoor facilities from Features supplied for the tile and its source-cell halo."""
    groups = defaultdict(list)
    for tables in (land_use, infrastructure):
        for feats in tables:
            if feats is not None and len(feats):
                for row in _table_rows(feats):
                    # Retain the open-ground mask in classifications(), but
                    # never build or grade a synthetic turf court here.
                    if open_ground(row.tags) is None:
                        groups[row.key].append((row, feats))

    result = []
    low, high = np.asarray(box[:2]), np.asarray(box[2:])
    for key, group in sorted(groups.items()):
        # A mapped polygon outweighs a line, and a surveyed sport outweighs a generic duplicate.
        group.sort(key=lambda item: (-item[0].geometry, item[0].sports == ('multi',), item[0].clipped))
        row = group[0][0]
        if np.isfinite(row.center).all():
            e, n, _ = frame.geodetic_to_enu(row.center[1], row.center[0], 0.)
            middle = np.array([e, n])
            if np.any(middle < low - MAX_SPAN_M) or np.any(middle > high + MAX_SPAN_M):
                continue
        rings = source_parts([(feats, item.index) for item, feats in group if item.geometry == row.geometry], row.center)
        parts = []
        for part in rings:
            if not part or not all(len(ring) >= (4 if row.geometry == mapgeom.POLYGON else 2)
                                   and np.isfinite(ring).all() for ring in part):
                continue
            xy = tuple(np.column_stack(mapgeom.enu_xy(None, frame, ring)) for ring in part)
            bottom, top = xy[0].min(axis=0), xy[0].max(axis=0)
            if np.any(top < low) or np.any(bottom > high) or np.max(top - bottom) > MAX_SPAN_M:
                continue
            parts.append(xy)
        if parts:
            result.append(Site(key, row.sports[0], row.sports, row.surface, row.geometry, tuple(parts), row.tags, row.name))
    return result

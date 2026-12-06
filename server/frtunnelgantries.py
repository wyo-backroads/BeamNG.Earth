"""Overhead speed displays for suitable French motorway tunnel entries."""

from dataclasses import dataclass
import hashlib

import numpy as np

import dnp
import exitsigns
import furniture
import frsigndecks
import roads
import signroads


MIN_TUBE_M = 700.
STATION_M = 150.
READ_MARGIN_M = 320.
ROW_MARGIN_M = 160.
MAX_TWIN_GAP_M = 65.
MAX_TWIN_INTERIOR_GAP_M = 100.
MAX_ENTER_GAP_M = 4.
JOIN_M = 2.5
MIN_ALIGN = .84
MAX_APPROACH_PARTS = 8


@dataclass(frozen=True)
class Tube:
    key: str
    road_class: str
    entry: np.ndarray
    exit: np.ndarray
    approach: np.ndarray
    departure: np.ndarray
    middle: np.ndarray
    line: np.ndarray


def _unit(vector):
    return vector / max(float(dnp.norm(vector)), 1e-9)


def _within(box, p, margin):
    return box[0]-margin <= p[0] <= box[2]+margin and box[1]-margin <= p[1] <= box[3]+margin


def _tubes(frame, features, box):
    classes = features.attrs.get('class')
    if classes is None:
        return []
    candidates = []
    for i in np.flatnonzero(np.isin(classes, exitsigns.MAIN_CLASSES)):
        if signroads.is_link(features, i):
            continue
        runs = [(a, b) for a, b, kind in roads.tag_level_ranges(features, i) if kind == 'tunnel']
        if not runs:
            continue
        for part in features.parts(i):
            for ring in part:
                for start, end in runs:
                    line = np.asarray(roads.sub_polyline(ring, start, end), np.float64)
                    if len(line) < 2:
                        continue
                    edge, north, _ = frame.geodetic_to_enu(line[[0, -1], 1], line[[0, -1], 0], 0.)
                    if not any(_within(box, p, READ_MARGIN_M) for p in zip(edge, north)):
                        continue
                    east, north, _ = frame.geodetic_to_enu(line[:, 1], line[:, 0], 0.)
                    xyz = np.column_stack((east, north, np.zeros(len(line))))
                    length = float(furniture._arclen(xyz)[-1])
                    if length >= MIN_TUBE_M:
                        candidates.append((i, xyz, length))
    if not candidates:
        return []
    specs = roads.tunnel_specs(features)
    tubes = []
    for i, xyz, length in candidates:
        spec = specs[i]
        if (spec is None or not spec.oneway or not spec.dir or spec.kind != 'paved'
                or roads.lane_layout(spec)[1] < 2):
            continue
        # The original feature and its lane-section copy can describe the same bore.
        key = str(features.ids[i]).split('~lanes', 1)[0]
        line = xyz if spec.dir > 0 else xyz[::-1]
        at, _ = furniture._at(line, np.array([16., length - 16., length/2]))
        tubes.append(Tube(key, spec.cls, line[0, :2], line[-1, :2],
                          _unit(at[0, :2]-line[0, :2]), _unit(line[-1, :2]-at[1, :2]), at[2, :2], line))
    return tubes


def _opposite_bore(tube, other):
    if tube.key == other.key or tube.road_class != other.road_class:
        return False
    for delta, own, opposite in ((other.exit-tube.entry, tube.approach, other.departure),
                                 (other.entry-tube.exit, tube.departure, other.approach)):
        lateral = abs(delta[0]*own[1] - delta[1]*own[0])
        if (lateral < 4. or dnp.norm(delta) > MAX_TWIN_GAP_M or dnp.dot(own, opposite) > -MIN_ALIGN):
            return False
    # The bores may fan out behind their mouths or have different half-length stations.
    for own, opposite in ((tube, other), (other, tube)):
        arc = furniture._project(opposite.line, own.middle[None])
        (nearest,), _ = furniture._at(opposite.line, arc)
        if dnp.norm(own.middle-nearest[:2]) > MAX_TWIN_INTERIOR_GAP_M:
            return False
    return True


def _ways(fid, spec):
    way = exitsigns._way_id(fid)
    return tuple(sorted(set(spec.way_ids) | ({way} if way is not None else set())))


def _approach_rows(pavements, road_class, point):
    """Nearby eligible ribbons, oriented upstream to walk away from the portal."""
    rows = []
    for fid, spec, line, _width in pavements:
        if (spec.cls != road_class or spec.link or not spec.oneway or not spec.dir or (spec.lanes or 0) < 2
                or len(line) < 2):
            continue
        if np.any(point < line[:, :2].min(0)-READ_MARGIN_M) or np.any(point > line[:, :2].max(0)+READ_MARGIN_M):
            continue
        ways = _ways(fid, spec)
        if ways:
            rows.append((str(fid), spec, line[::-1] if spec.dir > 0 else line, ways))
    return rows


def _road_station(tube, pavement):
    approaches = _approach_rows(pavement, tube.road_class, tube.entry)
    hits = []
    for i, (fid, _spec, line, _ids) in enumerate(approaches):
        arc, = furniture._project(line, tube.entry[None])
        (nearest,), (axis,) = furniture._at(line, np.array([arc]))
        distance = float(dnp.norm(nearest[:2]-tube.entry))
        if distance < MAX_ENTER_GAP_M and dnp.dot(axis[:2], tube.approach) < -MIN_ALIGN:
            hits.append((round(distance, 3), fid, i, arc))
    if not hits:
        return None
    _, _, i, arc = min(hits)
    remaining = STATION_M
    used = set()
    for _ in range(MAX_APPROACH_PARTS):
        used.add(i)
        _, spec, line, ways = approaches[i]
        limit = float(furniture._arclen(line)[-1])
        if remaining < limit-arc:
            (point,), (axis,) = furniture._at(line, np.array([arc + remaining]))
            return point[:2], -axis[:2], ways, min(int(spec.lanes), 6)
        remaining -= limit-arc
        axis = _unit(line[-1, :2]-line[-2, :2])
        possible = []
        for j, (fid, _spec, next_line, _) in enumerate(approaches):
            if j in used:
                continue
            gap = float(dnp.norm(line[-1, :2]-next_line[0, :2]))
            if gap < JOIN_M and dnp.dot(_unit(next_line[1, :2]-next_line[0, :2]), axis) > MIN_ALIGN:
                possible.append((round(gap, 3), fid, j))
        if not possible:
            return None
        last = min(possible)
        head, _ = furniture._at(approaches[last[2]][2], np.array([12.]))
        if any(dnp.norm(furniture._at(approaches[j][2], np.array([12.]))[0][0, :2] - head[0, :2]) > 4.
               for _, _, j in possible if j != last[2]):
            return None
        i, arc = last[2], 0.
    return None


def rows(frame, context, road_features, box, left_hand=False, *, chunks=()):
    """Make one speed gantry seed per mapped entrance on compatible twin bores."""
    if road_features is None or left_hand:
        return []
    tubes = _tubes(frame, road_features, box)
    if len(tubes) < 2:
        return []
    out = []
    seen = []
    for tube in sorted(tubes, key=lambda t: (t.key, *np.round(t.entry, 3))):
        if (not _within(box, tube.entry, READ_MARGIN_M) or
                not any(_opposite_bore(tube, other) for other in tubes)):
            continue
        if any(dnp.norm(tube.entry-p) < 2. and dnp.dot(tube.approach, d) > .95 for p, d in seen):
            continue
        entry_lat, entry_lon, _ = frame.enu_to_geodetic(*tube.entry, 0.)
        pavement = frsigndecks.pavements(context.pavements(frame, [[entry_lon, entry_lat]], left_hand), chunks)
        match = _road_station(tube, pavement)
        if match is None:
            continue
        pos, travel, ways, lanes = match
        seen.append((tube.entry, tube.approach))
        if not _within(box, pos, ROW_MARGIN_M):
            continue
        lat, lon, _ = frame.enu_to_geodetic(*pos, 0.)
        key = hashlib.blake2b(f'fr-tunnel-gantry:{tube.key}:{entry_lat:.4f}:{entry_lon:.4f}'.encode(),
                              digest_size=7).digest()
        out.append(dict(id=-(1 << 59)-int.from_bytes(key, 'big'), point=[float(lon), float(lat)],
                        travel=travel.tolist(), way=ways[0], ways=list(ways), lane_control=lanes,
                        display=False, heads=0, support='auto', inferred=True, tunnel_approach=True,
                        source='Inferred from mapped twin-tube tunnel entrance'))
    return out

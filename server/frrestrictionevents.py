"""France's additional signed manoeuvres, roadside bans and passage warnings.

No relation or priority is inferred from terrain. Rows are projected on the
connected, rendered roads in the current frame, never inserted in the graph.
The explicit pin renderer retains mapped stacks, parking plates and numbered
speed endings. B15/C18 use this passage planner exclusively.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import dnp
import frprioritywarning
import frregulatorysigns as regulatory
import furniture
import signshards
from signpanels import Event


DATA = Path(__file__).with_name('data') / 'fr_road_controls.json.gz'
ROAD = frozenset(('primary', 'secondary', 'tertiary', 'unclassified', 'residential',
                  'living_street', 'service', 'trunk', 'road'))
WARN = ROAD - {'trunk', 'service', 'living_street'}
TURNS = {'B2A', 'B2B'}
PARK = {'B6A1', 'B6D'}
PASS = {'B15', 'C18'}
NARROW = {'A3', 'A3A', 'A3B'}
HALO = 230.


@dataclass(frozen=True, eq=False)
class Control:
    code: str
    ident: str
    ways: tuple
    points: np.ndarray   # ENU. For relations: approach, shared node(s), departure
    sense: int = 0
    bearing: float | None = None


@lru_cache(maxsize=1)
def _bundle():
    try:
        raw = DATA.read_bytes()
        data = json.loads(gzip.decompress(raw))
    except (OSError, ValueError, EOFError):
        return {}, 'missing'
    if data.get('format') != 1:
        return {}, 'unknown'
    buckets = defaultdict(list)
    for r in data['controls']:
        buckets[signshards.tile(r[1]/1.e7, r[0]/1.e7)].append(r)
    for code, ident, frm, to, via in data.get('relations', ()):
        buckets[frm].append((code, ident, to, via))
    return buckets, hashlib.sha256(raw).hexdigest()[:16]


@lru_cache(maxsize=1)
def version():
    # A non-French worker using the Europe profile needs only the content
    # token. Keep the national relation index out of its address space.
    try:
        digest = hashlib.sha256(DATA.read_bytes()).hexdigest()[:16]
    except OSError:
        digest = 'missing'
    return 'fr-road-controls-2:' + digest


def nearby(frame, box, halo=HALO):
    """Decode the small local selection in one coordinate transformation."""
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-halo, x1+halo, x0-halo, x1+halo]),
                                        np.array([y0-halo, y0-halo, y1+halo, y1+halo]), 0.)
    a, b = signshards.tile(lat.max(), lon.min())
    c, d = signshards.tile(lat.min(), lon.max())
    west, east, south, north = lon.min()*1.e7, lon.max()*1.e7, lat.min()*1.e7, lat.max()*1.e7
    buckets = _bundle()[0]
    rows, points = [], []
    for x in range(a, c+1):
        for y in range(b, d+1):
            for r in buckets.get((x, y), ()):
                if not (west <= r[0] <= east and south <= r[1] <= north):
                    continue
                start = len(points)
                code, ident = r[2:4]
                if code in TURNS:
                    ways, sense, bearing = tuple(r[4]), 0, None
                    points.extend(r[5])
                elif code in ('C18', 'B33'):
                    ways, sense, bearing = (), r[4], frprioritywarning._bearing(r[5])
                    points.append(r[:2])
                else:
                    ways, sense, bearing = (r[4],), r[6], None
                    points.extend([r[:2], *r[5]])
                rows.append((code, ident, ways, slice(start, len(points)), sense, bearing))
    if not points:
        return []
    lon, lat = np.asarray(points, float).T / 1.e7
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    xy = np.column_stack((x, y))
    return [Control(code, ident, ways, xy[sl], sense, bearing) for code, ident, ways, sl, sense, bearing in rows]


@dataclass(eq=False)
class Road:
    fid: str
    spec: object
    line: np.ndarray
    length: float
    structure: bool = False

    def directed(self, sign):
        return self.line[::sign]

    def allowed(self, sign):
        return not self.spec.oneway or self.spec.dir == sign


def _unit(v):
    return v/max(1.e-9, dnp.norm(v))


def _close(a, b, tolerance=3.):
    return dnp.norm(a[:2]-b[:2]) < tolerance and (len(a) < 3 or len(b) < 3 or abs(a[2]-b[2]) < 1.6)


def _at(line, s):
    p, axis = furniture._at(line, np.array([s]))
    return p[0], axis[0]


def _course(road, point, travel):
    s, anchor, axis, distance = frprioritywarning._course(road.line, point)
    along = float(dnp.dot(axis, travel))
    if distance > 4. or abs(along) < .68:
        return
    direction = 1 if along > 0. else -1
    if not road.allowed(direction):
        return
    return distance, direction, (float(s) if direction == 1 else road.length-float(s)), anchor


def _match(roads, point, vector, *, incoming=False, outgoing=False):
    """Way identity is required by the caller. Geometry checks way reversal,
    projected station and the permitted sense, including on one-way arms."""
    matches = []
    travel = _unit(vector)
    for road in roads:
        found = _course(road, point, travel)
        if found is None:
            continue
        gap, sign, s, anchor = found
        if (incoming and s < 6.) or (outgoing and road.length-s < 2.5):
            continue
        matches.append((gap, road.fid, road, sign, s, anchor))
    if not matches:
        return
    return min(matches, key=lambda m: m[:2])[2:]


def _outer(roads, point):
    """The compact relation format needs one identifiable connected end.
    A crossing interior, ambiguous split or parallel arm cannot vote."""
    anchors = []
    for road in roads:
        for sign in (1, -1):
            line = road.directed(sign)
            if _close(line[0], point, 3.) and road.length >= 4.:
                anchors.append(_at(line, min(9., road.length))[0][:2])
    return anchors[0] if len(anchors) == 1 else None


def _relations(by_way):
    """Resolve referenced road geometry from the map worker. The two road
    members must share exactly one endpoint per junction. Interior crossings,
    incomplete via paths and ambiguous splits never produce an instruction."""
    index = _bundle()[0]
    for frm in tuple(by_way):
        for code, ident, to, via in index.get(frm, ()):
            if to not in by_way:
                continue
            ways = (frm, *via, to) if isinstance(via, list) else (frm, to)
            nodes = []
            for a, b in zip(ways, ways[1:]):
                shared = [(p[:2]+q[:2])*.5 for left in by_way.get(a, ()) for right in by_way.get(b, ())
                          if left is not right for p in left.line[[0,-1]] for q in right.line[[0,-1]]
                          if _close(p, q, 1.25)]
                if len(shared) != 1:
                    break
                nodes.append(shared[0])
            else:
                if sum(dnp.norm(a-b) for a, b in zip(nodes, nodes[1:])) <= 95.:
                    yield Control(code, 'r'+str(ident), ways, np.asarray(nodes))


def _turn(c, by_way):
    """A legal turn relation is evidence of the manoeuvre, not a survey
    of a physical sign. Require every leg and both junctions at road level."""
    if len(c.points) == len(c.ways)-1:
        matches = []
        for via in (c.points, c.points[::-1]) if len(c.points) > 1 else (c.points,):
            start = _outer(by_way[c.ways[0]], via[0])
            end = _outer(by_way[c.ways[-1]], via[-1])
            if start is not None and end is not None:
                matches.append(np.vstack((start, via, end)))
        if len(matches) != 1:
            return
        c = replace(c, points=matches[0])
    paths = []
    for i, way in enumerate(c.ways):
        a, b = c.points[i:i+2]
        if i == 0:
            found = _match(by_way[way], b, b-a, incoming=True)
        else:
            found = _match(by_way[way], a, b-a, outgoing=True)
        if found is None:
            return
        road, sign, s, anchor = found
        if paths and not _close(paths[-1][-1], anchor):
            return
        if 0 < i < len(c.ways)-1:
            far = _course(road, b, _unit(b-a))
            if far is None or far[1] != sign or far[2] < s+1.:
                return
            anchor = far[3]
        paths.append((road, sign, s, anchor))
    road, sign, station, _ = paths[0]
    target, sense, end_s, _ = paths[-1]
    start = road.directed(sign)
    _, u = _at(start, station-3.)
    _, v = _at(target.directed(sense), end_s+2.)
    cross = u[0]*v[1]-u[1]*v[0]
    if (cross if c.code == 'B2A' else -cross) < .38:
        return
    lead = min(12. if road.spec.urban else 21., station-2.)
    return Event(c.ident, c.code, start, station-lead, road.spec.width, 'osm-turn-relation',
                 shift=min(2., lead*.25))


def _parking(c, by_way):
    a, start, end, b = c.points
    found = _match(by_way[c.ways[0]], a, start-a, outgoing=True)
    if not found:
        return
    road, direction, s, _ = found
    last = _course(road, b, _unit(b-end))
    if last is None or last[1] != direction or last[2]-s < 22.:
        return
    # Both mapped boundaries must be on the same directed carriageway.
    # A split, gap, ambiguous side or unresolved extent is not a legal ban.
    group = f'{c.ident}-{c.code}-{direction}-{c.sense}'
    for k, at, plate in (('start', s+1., 'M8A'), ('end', last[2]-1., 'M8B')):
        yield Event(group+'-'+k, c.code, road.directed(direction), at, road.spec.width,
                    'osm-parking-restriction', side=c.sense, plate=(plate, ''), group=group)


def _limit(features, i, road, at, sign):
    """A class fallback is not proof of a posted limit. Use the same
    explicit mapped rules and displayed units as the speed-sign pass."""
    import speedsigns
    table = features.rules.get('max_speed_kmh')
    if any(str(features.attrs[key][i] or '').strip() for key in ('osm_zone_maxspeed', 'zone_maxspeed',
            'osm_maxspeed_conditional', 'maxspeed_conditional') if key in features.attrs):
        return
    key = 'osm_maxspeed_forward' if sign > 0 else 'osm_maxspeed_backward'
    if key in features.attrs and features.attrs[key][i]:
        try:
            return int(features.attrs[key][i])
        except (ValueError, TypeError):
            return
    if table is None or not any(table.start[r] <= at <= table.end[r] and table.value[r] > 0 for r in table.rows(i)):
        return
    limits = speedsigns._limits(features, i, road.spec, False, speedsigns.STYLE_VIENNA)
    return int(next((v for a, v in reversed(limits) if a <= at), 0))


def _end(c, roads, cells):
    """Only complete an explicit numberless B33. Never emit on a mere split."""
    if not c.sense and c.bearing is None:
        return
    choices = []
    for r in roads:
        s, point, axis, distance = frprioritywarning._course(r.line, c.points[0])
        if distance > 3.:
            continue
        for sign in (-1, 1):
            if not r.allowed(sign) or not frprioritywarning._direction(
                    regulatory.Site(c.ident, tuple(c.points[0]), (), c.sense, c.bearing), axis*sign, sign):
                continue
            length = s if sign > 0 else r.length-s
            if length > 12.:
                choices.append((distance, r, sign, float(s)))
    if len(choices) != 1:
        return
    _, road, sign, s = choices[0]
    for f in cells:
        if f is None:
            continue
        ids = np.flatnonzero(f.ids == road.fid)
        if not len(ids):
            continue
        i = int(ids[0])
        old = _limit(f, i, road, (s-sign*10.)/road.length, sign)
        if not old or not 5 <= old <= 130:
            return
        if 0. <= s+sign*5. <= road.length:
            new = _limit(f, i, road, (s+sign*5.)/road.length, sign)
            if new is not None:  # same limit, or a new speed sign owns this change
                return
        return Event(c.ident, 'B33', road.directed(sign), s if sign == 1 else road.length-s,
                     road.spec.width, 'osm-end-and-posted-speed', value=old)


def _narrow(road):
    sp = road.spec
    return (sp.cls in WARN and not sp.oneway and not sp.link and not sp.median and
            ((sp.lanes == 1 and sp.width < 5.4) or (not sp.lanes and sp.width <= 4.5)))


def _neighbours(roads):
    # Index endpoints only. A road passing underneath is not connected.
    grid = defaultdict(list)
    for r in roads:
        if r.spec.cls in WARN and not r.spec.oneway and not r.spec.link and not r.spec.median:
            for sign in (1, -1):
                line = r.directed(sign)
                p = line[0]
                grid[int(p[0]//4), int(p[1]//4)].append((r, sign))

    def join(r, sign):
        src = r.directed(sign)
        p, axis = _at(src, r.length)
        choices = []
        for i in range(int(p[0]//4)-1, int(p[0]//4)+2):
            for j in range(int(p[1]//4)-1, int(p[1]//4)+2):
                for target, sense in grid.get((i, j), ()):
                    if target is r:
                        continue
                    line = target.directed(sense)
                    if not _close(p, line[0], 1.75):
                        continue
                    if dnp.dot(axis, _at(line, 0.)[1]) >= .55:
                        choices.append((target, sense))
        return choices[0] if len(choices) == 1 else None
    return join


def _passages(roads):
    narrow = [r for r in roads if _narrow(r)]
    if not narrow:
        return
    join = _neighbours(roads)
    seen = set()
    for centre in narrow:
        if centre in seen:
            continue
        seen.add(centre)
        chain = [(centre, 1)]
        entries = []
        for direction in (-1, 1):
            road, sign = centre, direction
            for _ in range(12):
                found = join(road, sign)
                if found is None:
                    break
                road, sign = found
                if not _narrow(road):
                    if not road.structure and road.length >= 16.:
                        entries.append((road, -sign))
                    break
                if road in seen:
                    break
                seen.add(road)
                if direction < 0:
                    chain.insert(0, (road, -sign))
                else:
                    chain.append((road, sign))
        total = sum(road.length for road, _ in chain)
        if len(entries) == 2 and 9. <= total <= 180. and entries[0][0] is not entries[1][0]:
            yield chain, entries


def _priority(chain, entries, pins, controls, way_ids):
    """Resolve all observations relative to the first entry. A disagreement
    drops both legal signs. No simulated priority or graph edit."""
    votes = {}
    for road, sign in chain:
        line = road.directed(sign)
        for c in controls:
            if c.code != 'priority':
                continue
            if way_ids.get(road.fid) not in (None, c.ways[0]):
                continue
            a, start, end, b = c.points
            direction = 1 if _close(line[0], a, 4.) and _close(line[-1], b, 4.) else (
                -1 if _close(line[0], b, 4.) and _close(line[-1], a, 4.) else 0)
            if direction and dnp.dot(_unit(start-a), _at(road.directed(sign*direction), 0.)[1]) > .70:
                votes[c.ident] = direction*c.sense
    for site in pins:
        codes = {face.code for face in site.faces if face.code in PASS and face.plate is None}
        if not codes:
            continue
        for i, (r, sign) in enumerate(entries):
            line = r.directed(sign)
            if not _close(line[-1], site.xy, 28.):
                continue
            station, q, travel, gap = frprioritywarning._course(line, np.asarray(site.xy))
            if gap > r.spec.width*.5+3. or r.length-station > 26.:
                continue
            if site.way is not None and site.way != way_ids.get(r.fid):
                continue
            if not frprioritywarning._direction(site, travel, sign):
                continue
            right = np.array([travel[1], -travel[0]])
            offset = dnp.dot(np.asarray(site.xy)-q[:2], right)
            if not (site.side or site.bearing is not None) and offset < 1.1:
                continue
            for code in codes:
                votes[(site.ident, code, i)] = (1 if i == 0 else -1)*(1 if code == 'C18' else -1)
    return next(iter(votes.values())) if len(set(votes.values())) == 1 else 0


def _warning(road, sign, hazard, code, ident, source):
    # IISR danger signs generally 50 m in town, 150 m outside. If there
    # is insufficient approach, use the measured shorter lead with M1.
    desired = 50. if road.spec.urban else 150.
    lead = min(desired, 5.*int((hazard-3.)/5.))
    if lead < (30. if road.spec.urban else 70.):
        return
    return Event(ident, code, road.directed(sign), hazard-lead, road.spec.width, source,
                 shift=2., plate=('M1', lead) if lead < desired else None)


def _priority_spans(roads, controls):
    """Source merge recovery. A short priority way may be just an interior
    interval of one much longer rendered road, carrying a different ID.
    Require both ends AND both heading anchors, no parallel match, usable
    waiting room on each side and a genuinely two-way single-file section.
    """
    for c in controls:
        if c.code != 'priority':
            continue
        a, start, end, b = c.points
        if not 8. <= dnp.norm(b-a) <= 180.:
            continue
        candidates = []
        for r in roads:
            sp = r.spec
            if (sp.cls not in WARN or sp.oneway or sp.median or sp.link or sp.lanes not in (None, 0, 1)
                    or not 4.25 <= sp.width <= 5.0 or r.structure or r.length < 41.):
                continue
            if not np.all((a >= r.line[:, :2].min(0)-1.25) & (a <= r.line[:, :2].max(0)+1.25)):
                continue
            at = furniture._project(r.line, c.points)
            q, _ = furniture._at(r.line, at)
            if dnp.norm(q[:, :2]-c.points, axis=1).max() > 1.25:
                continue
            sign = 1 if at[-1] > at[0] else -1
            length = sign*(at[-1]-at[0])
            if not 9. <= length <= 180. or min((at[1]-at[0])*sign, (at[3]-at[2])*sign) < 2.:
                continue
            if min(at[0],at[3]) < 16. or r.length-max(at[0],at[3]) < 16.:
                continue
            if (dnp.dot(_unit(start-a), _unit(q[1,:2]-q[0,:2])) < .92
                    or dnp.dot(_unit(b-end), _unit(q[3,:2]-q[2,:2])) < .92):
                continue
            candidates.append((r, sign, at, q, length))
        if len(candidates) != 1:
            continue
        r, sign, at, q, length = candidates[0]
        arc = furniture._arclen(r.line)
        lo, hi = sorted((at[0], at[3]))
        path = np.vstack((q[0], r.line[(arc > lo+.05) & (arc < hi-.05)][::sign], q[-1]))
        centre = Road('priority-'+c.ident, r.spec, path, length)
        # Keep entry geometry in source order so directional mapped pins
        # continue to be interpreted in the source's own orientation.
        entries = []
        for pos, point, sense in ((at[0], q[0], sign), (at[-1], q[-1], -sign)):
            approach = np.vstack((r.line[arc < pos-.05], point)) if sense > 0 else np.vstack(
                (point, r.line[arc > pos+.05]))
            entries.append((Road(r.fid, r.spec, approach, float(furniture._arclen(approach)[-1])), sense))
        yield [(centre, 1)], entries


def _passage_visible(chain, entries, signals):
    # Both waiting drivers must see across the complete shared corridor.
    # Check the chord against its narrowest part and against crest heights.
    ends = [_at(r.directed(sense), r.length-8.)[0] for r, sense in entries]
    line = np.vstack((ends[0], *(r.directed(s) for r, s in chain), ends[1]))
    a, b = line[0], line[-1]
    ray = b[:2]-a[:2]
    length = float(dnp.norm(ray))
    if length < 15. or not np.isfinite(line).all():
        return False
    along = dnp.matmul(line[:, :2]-a[:2], ray)/(length*length)
    gap = dnp.norm(line[:, :2]-(a[:2]+along[:, None]*ray), axis=1)
    if (np.min(np.diff(along)) < -1.75/length
            or gap.max() > min(r.spec.width for r, _ in chain)*.5-.45
            or (line[:, 2]-(a[2]+along*(b[2]-a[2]))).max() > .90):
        return False
    if signals is not None and len(signals):
        delta = np.asarray(signals)[:, :2]-a[:2]
        t = np.clip(dnp.matmul(delta, ray)/(length*length), 0., 1.)
        if (dnp.norm(delta-t[:, None]*ray, axis=1) < 12.).any():
            return False
    return True


def _passage_events(roads, pins, controls, way_ids, signals=None, audit=None):
    import itertools
    for chain, entries in itertools.chain(_passages(roads), _priority_spans(roads, controls)):
        winner = _priority(chain, entries, pins, controls, way_ids)
        key = ('passage-'+','.join(sorted(r.fid for r, _ in chain))
               +'-'+','.join(sorted(r.fid for r, _ in entries)))
        # IISR 4 art. 64. Longer alternats need a traffic study.
        if sum(r.length for r, _ in chain) > 50.:
            winner, reason = 0, 'over 50 m'
        elif not _passage_visible(chain, entries, signals):
            winner, reason = 0, 'signal or incomplete mutual visibility'
        elif not winner:
            reason = 'no unambiguous directional evidence'
        else:
            reason = 'confirmed priority'
        if audit is not None:
            audit.append((key, reason))
        for i, (r, sign) in enumerate(entries):
            if winner:
                code = 'C18' if winner == (1 if i == 0 else -1) else 'B15'
                yield Event(key+'-'+code, code, r.directed(sign), r.length-8., r.spec.width,
                            'osm-passage-priority', shift=2., group=key)
            throat, sense = chain[0] if i == 0 else chain[-1]
            drop = r.spec.width-throat.spec.width
            if drop < max(1.25, r.spec.width*.21):
                continue
            narrowed = throat.directed(sense if i == 0 else -sense)
            q, approach = _at(r.directed(sign), r.length)
            p, direction = _at(narrowed, min(6., throat.length))
            offset = dnp.dot(p[:2]-q[:2], [approach[1], -approach[0]])
            # A shifted centreline on a straight taper identifies the closing edge.
            code = 'A3'
            if dnp.dot(approach, direction) > .995 and .32*drop <= abs(offset) <= .70*drop:
                code = 'A3A' if offset < 0. else 'A3B'
            event = _warning(r, sign, r.length, code, key+'-advance-'+str(i), 'sustained-width-loss')
            if event:
                yield event


def _pedestrians(roads, crosswalks, french_crossings, signals):
    """Position C20a stays with frstreetsigns. Advance only for marked,
    unsignalised crossings. Exclude automatic junction paint without a pin."""
    import frstreetsigns
    mapped = np.asarray([p[:2] for p in french_crossings], float).reshape(-1, 2)
    if not len(mapped) and not any(c.get('mapped') for c in crosswalks):
        return
    streets = [r for r in roads if r.spec.cls in WARN and not r.structure and not r.spec.link]
    nearest = frstreetsigns._streets([(r.fid, r.spec, r.line, None) for r in streets])
    if nearest is None:
        return
    lookup = {id(r.line): r for r in streets}
    for centre in crosswalks:
        if centre.get('stop') or not centre.get('paint', True):
            continue
        a, b = np.asarray(centre['a'])[:2], np.asarray(centre['b'])[:2]
        p = (a+b)*.5
        if not centre.get('mapped') and not (dnp.norm(mapped-p, axis=1) < 5.).any():
            continue
        if signals is not None and len(signals) and (dnp.norm(np.asarray(signals)[:, :2]-p, axis=1) < 25.).any():
            continue
        hit = nearest(p)
        if hit is None or hit[0] > 1.25:
            continue
        _, fid, spec, line, _, _, _, axis = hit
        if dnp.norm(b-a) < .72*spec.width or abs(dnp.dot(_unit(b-a), axis)) > .34:
            continue
        road = lookup[id(line)]
        s = float(furniture._project(line, p[None])[0])
        for sign in (1, -1):
            if road.allowed(sign):
                event = _warning(road, sign, s if sign == 1 else road.length-s, 'A13B',
                                 f'zebra-{fid}-{sign}-{round(s)}', 'mapped-marked-crossing')
                if event:
                    yield event


def _station(e):
    return _at(e.line, e.station)


def _family(code):
    return NARROW if code in NARROW else PARK if code in PARK else {code}


def _combine(candidates, records, sites):
    """Only combine advance warnings with equivalent station and scope.
    Never make a supplemental distance apply to two distinct hazards."""
    occupied = []
    for row in records:
        if 'pos' in row:
            occupied.append((set(row.get('codes') or (row.get('code'),)), np.asarray(row['pos'])[:2], row.get('into')))
    for site in sites:
        occupied.append(({f.code for f in site.faces if f.code not in PASS}, np.asarray(site.xy), None))
    selected, rejected = [], set()
    for e in sorted(candidates, key=lambda e: (e.code != 'A13B', e.key)):
        p, axis = _station(e)
        family = _family(e.code)
        if any(family & codes and dnp.norm(q-p[:2]) < (32. if e.code in TURNS else 18.)
               and (direction is None or dnp.dot(axis, np.asarray(direction)[:2]) > .8)
               for codes, q, direction in occupied):
            if e.group:
                rejected.add(e.group)
            continue
        for i, old in enumerate(selected):
            if old.side != e.side:
                continue
            q, travel = _station(old)
            if dnp.dot(axis, travel) < .94:
                continue
            gap = dnp.norm(q[:2]-p[:2])
            if (e.code in NARROW and old.code == 'A13B' and old.lower is None and gap <= 7.
                    and old.plate is None and e.plate is None and np.shares_memory(old.line, e.line)):
                selected[i] = replace(old, lower=e.code, key=old.key+'+'+e.key)
                break
            if old.code in family and gap < (50. if e.code == 'A13B' else 10.):
                if e.group and old.group != e.group:
                    rejected.add(e.group)
                break
        else:
            selected.append(e)
    return [e for e in selected if e.group not in rejected]


def plans(frame, roads, box, *, cells=(), way_ids, crosswalks=(), records=(), mapped_sites=(),
          bridge_parts=(), underpasses=(), french_crossings=(), signals=None, passage_audit=None):
    """Return road-relative requests. The shared mount pass checks France,
    ownership, sight lines, terrain and the two installations of each pair."""
    controls = nearby(frame, box)
    sites = list(regulatory._pins(regulatory.nearby(frame, box, HALO), mapped_sites, box, HALO).values())
    for c in controls:
        if c.code == 'C18':
            sites.append(regulatory.Site(c.ident, tuple(c.points[0]), (regulatory.Face('C18'),), c.sense, c.bearing))
    streets, by_way = [], defaultdict(list)
    def insert(fid, spec, line, structure=False):
        if spec.cls not in ROAD or spec.kind not in ('paved', 'cobble') or len(line) < 2:
            return
        p = np.asarray(line, float)[:, :3]
        length = float(furniture._arclen(p)[-1])
        if length < 1.:
            return
        r = Road(str(fid), spec, p, length, structure)
        streets.append(r)
        if not structure and way_ids.get(fid):
            by_way[way_ids[fid]].append(r)
    for fid, spec, line, _ in roads:
        insert(fid, spec, line)
    for parts in (bridge_parts, underpasses):
        for fid, spec, xy, z, _ in parts:
            insert(fid, spec, np.column_stack((np.asarray(xy)[:, :2], np.broadcast_to(z, (len(xy),)))), True)
    candidates = []
    for c in (*controls, *_relations(by_way)):
        if c.code in TURNS:
            event = _turn(c, by_way)
            if event:
                candidates.append(event)
        elif c.code in PARK:
            candidates.extend(_parking(c, by_way))
        elif c.code == 'B33':
            event = _end(c, [r for r in streets if not r.structure], cells)
            if event:
                candidates.append(event)
    candidates.extend(_passage_events(streets, sites, controls, way_ids, signals, passage_audit))
    candidates.extend(_pedestrians(streets, crosswalks, french_crossings, signals))
    return _combine(candidates, records, sites)

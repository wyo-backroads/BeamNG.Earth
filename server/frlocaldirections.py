"""French local direction signs tied to the roads and shoulders drawn in a tile."""

from dataclasses import dataclass, field, replace
import math
import re
import unicodedata

import numpy as np
import dmath
import dnp

import fast
import frroadmesh
import frrouterefs
import frsubstitution
import furniture
import geotiles
import signplacement
import townsigns

SIGNATURE = 'fr-local-directions-32'
CHECKED_ROUTING = 6     # the priority catalogue's routing version whose route faces compare competing turns
SOURCE_ORDER = {'reviewed': -1, 'relation': 0, 'road': 1, 'route': 2, 'legacy_route': 3, 'network': 4}
LOCAL = frozenset(
    ('primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street')
)
RING_ROADS = LOCAL | {'trunk', 'motorway'}
RING_GUIDE_ROADS = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary'}
COMPACT_DIAGRAM_WIDTH_M = 2.28
MAJOR_JUNCTION_ROADS = {'trunk', 'primary', 'secondary'}
LOCAL_DECISIONS = LOCAL | {'trunk'}
MATCH_M = 6.0
LOCAL_STATIONS = (8.0, 12.0, 5.0, 16.0, 21.0, 27.0, 34.0)
ADVANCE_STATIONS = (100.0, 90.0, 110.0, 80.0, 120.0, 70.0, 65.0)
ROUNDABOUT_ADVANCE_M = 100.0
ROUNDABOUT_OWNER_WIDTH_M = 2.78
ADVANCE_REACH_M = 164.0
REVIEWED_REACH_M = 246.0
CONTINUATION_M = 170.0
DESTINATION_REACH_M = 325.0
MAX_RUNTIME_JUNCTIONS = 16
THROUGH = LOCAL - {'residential', 'living_street'}
RING_THROUGH = THROUGH | {'trunk', 'motorway'}
ROAD_TIER = {name: rank for rank, name in enumerate(
    ('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street'))}
CONNECTOR_REACH_M = 240.0
LARGE_RING_MAX_AREA_M2 = 44_000.
TRIMMED_RING_GAP_M, TRIMMED_RING_LEVEL_M = 2.25, .45
PLACE_REACH = {'city': 3600.0, 'town': 2200.0, 'village': 1300.0, 'hamlet': 420.0}

# Northbound A216 exit toward Calais-Port. The live directed ways still have to agree.
# Approach and exit coordinates: OpenStreetMap contributors, ODbL 1.0.
REVIEWED_ROUNDABOUTS = ({
    'id': 'calais-a216-port-roundabout', 'reviewed': True, 'junction': 'roundabout',
    'way': 724298546, 'ring_ways': (724298547, 1499100486), 'at': [19061708, 509557424], 'in': [19061602, 509555415],
    'panels': [
        {'names': ['Calais-Port'], 'source': 'reviewed', 'colour': 'green', 'way': 4929812,
         'exit': [19061088, 509566473], 'out': [19059251, 509568334]},
        {'names': ['Calais-Centre', 'Centre Universitaire'], 'source': 'reviewed', 'way': 49963579,
         'exit': [19047651, 509564464], 'out': [19044643, 509563577]},
        {'names': ['Z.A. Marcel Doret', 'Accueil gens du voyage'], 'source': 'reviewed', 'way': 4929871,
         'exit': [19063495, 509558730], 'out': [19066394, 509559277]},
    ],
}, {
    # Rue du N (Rue du Nord in OSM) at Avenue du Commandant Cousteau.
    # The photograph groups all three right-hand legends on the outbound port road.
    'id': 'calais-rue-du-n-roundabout', 'reviewed': True, 'junction': 'roundabout',
    'advance_anchor': [18744054, 509658016], 'advance_way': 57165935,
    'bridge_ways': (57165937, 57165935),  # OSM bridge or merged Overture road.
    'advance_only': True, 'straight_stub': True,
    'way': 1076669699, 'ring_ways': (1076669700, 1076669701, 1076669702, 589512697),
    'at': [18731266, 509667532], 'in': [18731669, 509666846],
    'panels': [
        {'names': ['Calais-Centre'], 'source': 'reviewed', 'way': 1076669708,
         'exit': [18725846, 509668112], 'out': [18723737, 509667163]},
        {'names': ['A16-A26'], 'source': 'reviewed', 'colour': 'blue', 'diagram_turn': 'right', 'way': 1076669706,
         'symbol': 'motorway', 'exit': [18731053, 509668090], 'out': [18731969, 509670289]},
        {'names': ['TOUTES DIRECTIONS'], 'source': 'reviewed', 'colour': 'green', 'symbol': 'motorway', 'diagram_turn': 'right',
         'way': 1076669706, 'exit': [18731053, 509668090], 'out': [18731969, 509670289]},
        {'names': ['terminal intermodal'], 'source': 'reviewed', 'local': True, 'diagram_turn': 'right', 'way': 1076669706,
         'exit': [18731053, 509668090], 'out': [18731969, 509670289]},
    ],
}, {
    # Northbound D810 photograph at Carrefour Saint-Léon. Each signed group is tied to its own directed OSM exit.
    'id': 'bayonne-saint-leon-northbound', 'reviewed': True, 'junction': 'roundabout', 'advance_only': True,
    'infer_exit_stacks': True,
    'way': 807120956, 'at': [-14817376, 434882508], 'in': [-14816127, 434880951],
    'ring_ways': (23501918, 364193920, 586086192, 789683694, 789683695, 812944455, 933426047, 1265283158),
    'panels': [
        {'names': ['Saint-Jean-de-Luz', 'Saint-Sébastien', 'Biarritz'], 'source': 'reviewed', 'colour': 'green',
         'motorway_refs': ('A 63',), 'ref': 'D 810',
         'way': 28338747, 'exit': [-14827900, 434882413], 'out': [-14828844, 434880748]},
        {'names': ['Anglet / Cambo / Aéroport'], 'source': 'reviewed', 'colour': 'white', 'symbol': 'airport',
         'way': 28338747, 'exit': [-14827900, 434882413], 'out': [-14828844, 434880748]},
        {'names': ['Saint-Léon Hôpital'], 'source': 'reviewed', 'local': True, 'symbol': 'hospital',
         'way': 45457111, 'exit': [-14827654, 434881265], 'out': [-14827765, 434879483]},
        {'names': ['Centre Ville', 'Paulmy', 'Port et Z.I.'], 'source': 'reviewed', 'survey_turn': 'right',
         'symbols_by_name': {'Paulmy': 'parking'},
         'way': 812929232, 'exit': [-14819956, 434885719], 'out': [-14821473, 434887125]},
    ],
},)

# The photographed fingerposts at Hénoville show signed itineraries that
# extend beyond the short connections the local road graph can infer.
REVIEWED_EXIT_STACKS = ({
    'id': 'henoville-d343-fingerpost', 'reviewed': True, 'exit_stack': True,
    'junction': 'roundabout', 'ring_ways': (89969654,), 'way': 922695445,
    'at': [19608700, 505234122], 'out': [19611756, 505234348], 'ref': 'D 343',
    'stack_anchor': [19610481, 505235979],
    'panels': [
        {'names': ['A 26'], 'colour': 'blue', 'symbol': 'motorway'},
        {'names': ['Béthune'], 'colour': 'green', 'symbol': 'motorway', 'subline': 'péage'},
        {'names': ['Saint-Omer'], 'colour': 'green'},
        {'names': ['Fruges', 'Fauquembergues']},
        {'names': ['Aire s/ la Lys'], 'local': True},
    ],
}, {
    'id': 'henoville-d108-fingerpost', 'reviewed': True, 'exit_stack': True,
    'junction': 'roundabout', 'ring_ways': (89969654,), 'way': 922695453,
    'at': [19606191, 505234142], 'out': [19606454, 505232936], 'ref': 'D 108',
    'stack_anchor': [19609702, 505233067],
    'panels': [
        {'names': ['Embry', 'Hesdin']},
        {'names': ['Rimboval']},
        {'names': ['Vallée de la Créquoise'], 'local': True},
        {'names': ['Vestiges du Château Féodal de Fressin (15e siècle)'],
         'colour': 'brown', 'local': True, 'symbol': 'chateau'},
    ],
},)

# Signed faces from the N94/D38 photographs, tied to directed OSM movements.
REVIEWED_RURAL = ({
    'id': 'n94-d38-southbound-advance', 'reviewed': True, 'junction': 'intersection',
    'advance_only': True, 'route_cartouches': False,
    'way': 1162988843, 'at': [65748064, 447556771], 'in': [65744749, 447562603],
    'panels': [
        {'names': ['Gap', 'Sisteron'], 'colour': 'green', 'source': 'reviewed', 'survey_turn': 'straight',
         'way': 1558372129, 'out': [65750845, 447552204]},
        {'names': ['La Roche de Rame', 'Embrun'], 'colour': 'white', 'source': 'reviewed', 'survey_turn': 'straight',
         'way': 1558372129, 'out': [65750845, 447552204]},
        {'names': ['Freissinières', 'Champcella'], 'colour': 'white', 'source': 'reviewed', 'survey_turn': 'right',
         'way': 305542810, 'out': [65749039, 447554464]},
    ],
}, {
    'id': 'd38-n94-eastbound-fingerposts', 'reviewed': True, 'junction': 'intersection', 'local_only': True,
    'across_mount_m': 11.,
    'way': 1007078673, 'at': [65752541, 447549479], 'in': [65751623, 447549318],
    'panels': [
        {'names': ['Briançon'], 'colour': 'green', 'source': 'reviewed', 'ref': 'N 94',
         'way': 1162988845, 'out': [65752762, 447550570]},
        {'names': ["L’Argentière-La Bessée"], 'colour': 'white', 'source': 'reviewed', 'ref': 'N 94',
         'way': 1162988845, 'out': [65752762, 447550570]},
        {'names': ['Sisteron', 'Gap'], 'colour': 'green', 'source': 'reviewed', 'ref': 'N 94',
         'way': 305542809, 'out': [65755664, 447544816]},
        {'names': ['Embrun', 'La Roche de Rame'], 'colour': 'white', 'source': 'reviewed', 'ref': 'N 94',
         'way': 305542809, 'out': [65755664, 447544816]},
        {'names': ['Place Forte de Montdauphin', 'Parc naturel régional du Queyras'], 'colour': 'white',
         'symbols_by_name': {'Parc naturel régional du Queyras': 'park'},
         'source': 'reviewed', 'local': True, 'italic': True, 'ref': 'N 94',
         'way': 305542809, 'out': [65755664, 447544816]},
    ],
},)


def nearby(frame, box, margin=0.0):
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
    lat, lon, _ = frame.enu_to_geodetic(
        np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), np.zeros(4)
    )
    lo, hi = np.floor(np.array([[min(lon), min(lat)], [max(lon), max(lat)]]) * 1.0e7).astype(int)
    if hi[0] < -55_000_000 or lo[0] > 100_000_000 or hi[1] < 410_000_000 or lo[1] > 515_000_000:
        return []
    import regionaldata
    import frringdata
    result = [row for row in (*REVIEWED_ROUNDABOUTS, *REVIEWED_EXIT_STACKS, *REVIEWED_RURAL)
              if _near_box(box, _xy(frame, row['at']), max(margin, REVIEWED_REACH_M))]
    priority = regionaldata.dataset('fr_priority')
    # Routing 6 checks competing turns. Until those cells are published, allow
    # older priority estimates only when the source approach and exit match the live graph.
    checked = ((priority or {}).get('meta') or {}).get('routing', 0) >= CHECKED_ROUTING
    for ds in ('fr_priority', 'fr_local'):
        info = priority if ds == 'fr_priority' else regionaldata.dataset(ds)
        if info is None and ds != 'fr_priority':
            continue
        cell_size = info['cell'] if info else frringdata.CELL
        for x in range(lo[0] // cell_size, hi[0] // cell_size + 1):
            for y in range(lo[1] // cell_size, hi[1] // cell_size + 1):
                source = regionaldata.cell(ds, x, y) if info else None
                backup = source is None and ds == 'fr_priority' and cell_size == frringdata.CELL
                if backup:
                    source = frringdata.cell(x, y)
                for row in source or ():
                    px, py = row['at']
                    if not (lo[0] <= px <= hi[0] + 1 and lo[1] <= py <= hi[1] + 1):
                        continue
                    panels = _catalogue_panels(ds, row, allow_legacy_priority=backup or not checked)
                    if panels:
                        result.append(dict(row, panels=panels))
    return result


def _catalogue_panels(dataset, row, *, allow_legacy_priority):
    panels = []
    for panel in row['panels']:
        if panel['source'] != 'route' or panel.get('checked_route'):
            panels.append(panel)
        elif allow_legacy_priority and dataset == 'fr_priority' and row.get('way') and panel.get('way'):
            # The published priority catalogue predates checked_route. Require
            # matching live ways below and leave its old estimates of km off the face.
            clean = {key: value for key, value in panel.items()
                     if key not in ('distance', 'route_m', 'route_distances')}
            panels.append(dict(clean, legacy_priority=True))
    return panels


def _source_priority(panel):
    return SOURCE_ORDER['legacy_route' if panel.get('legacy_priority') else panel['source']]


def _prefer_current(outlets):
    confirmed = {arm.key for arm, panel in outlets if not panel.get('legacy_priority') and panel['source'] != 'network'}
    return [(arm, panel) for arm, panel in outlets
            if not panel.get('legacy_priority') or arm.key not in confirmed]


def _xy(frame, coordinate):
    lon, lat = coordinate
    return np.asarray(frame.geodetic_to_enu(lat * 1.0e-7, lon * 1.0e-7, 0.0)[:2])


def _right(travel):
    return np.array([travel[1], -travel[0]])


def _length(vector):
    return math.hypot(*vector)


@dataclass(frozen=True)
class Arm:
    part: int
    spec: object
    line: np.ndarray  # starts at the matched vertex and points away from the junction
    way: int | None
    sense: int
    ring: bool
    end: bool

    @property
    def vertex(self):
        return self.line[0]

    @property
    def key(self):
        return self.part, self.sense, tuple(self.vertex[:2])

    def allows(self, outbound):
        return not self.spec.oneway or (
            self.spec.dir != 0 and (self.spec.dir == self.sense) == outbound
        )


class RoadGraph:
    def __init__(self, roads, way_ids, roundabouts, route_tags=None):
        eligible = [
            (fid, sp, line)
            for fid, sp, line, _ in roads
            if sp.kind == 'paved' and sp.cls in RING_ROADS and len(line) >= 2
            and (sp.cls != 'motorway' or sp.link or fid in roundabouts or fid in (route_tags or {}))
        ]
        self.ids = [fid for fid, _, _ in eligible]
        self.route_tags = route_tags or {}
        self.parts = [
            (sp, np.asarray(line, dtype=float), way_ids.get(fid), fid in roundabouts)
            for fid, sp, line in eligible
        ]
        self.bounds = np.asarray(
            [(p[:, :2].min(0), p[:, :2].max(0)) for _, p, _, _ in self.parts]
        ).reshape(-1, 2, 2)
        self._arm_queries = {}
        self.trimmed_mouths = {}

    def arms(self, point, reach):
        key = (float(point[0]), float(point[1]), reach)
        if key not in self._arm_queries:
            self._arm_queries[key] = tuple(self._find_arms(point, reach))
        return self._arm_queries[key]

    def _find_arms(self, point, reach):
        near = np.flatnonzero(
            np.all(point + reach >= self.bounds[:, 0], axis=1)
            & np.all(point - reach <= self.bounds[:, 1], axis=1)
        )
        for part in near:
            spec, line, way, ring = self.parts[part]
            distances = dnp.hypot(*(line[:, :2] - point).T)
            for i in np.flatnonzero(distances <= reach):
                for sense, outward in ((1, line[i:]), (-1, line[i::-1])):
                    if len(outward) > 1 and _length(outward[1, :2] - outward[0, :2]) >= 0.05:
                        yield Arm(part, spec, outward, way, sense, ring, i in (0, len(line) - 1))


def _match(arms, at, hint, way, outbound, ring=False, exact=False):
    target = hint - at
    length = _length(target)
    if length < 1.0:
        return None
    aim = target / length
    ranked = []
    for arm in arms:
        if arm.ring != ring or not arm.allows(outbound):
            continue
        same = way is not None and arm.way == way
        if exact and not same:
            continue
        sample, _ = furniture._at(arm.line, np.array([min(length, 18.0)]))
        ray = sample[0, :2] - arm.vertex[:2]
        alignment = float(dnp.matmul(ray, aim)) / max(_length(ray), 0.01)
        if alignment < 0.81:
            continue
        # A matching OSM id helps, but the live geometry is still required.
        score = _length(arm.vertex[:2] - at) + 12.0 * (1.0 - alignment) - (4.0 if same else 0.0)
        ranked.append((score, arm))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0])
    score, chosen = ranked[0]
    if any(
        other.part != chosen.part and other_score - score < 0.7 for other_score, other in ranked[1:]
    ):
        return None
    return chosen


def _connected(a, b):
    separation = _length(a.vertex[:2] - b.vertex[:2])
    return (
        separation <= (1.8 if a.end or b.end else 0.20) and abs(a.vertex[2] - b.vertex[2]) <= 1.15
    )


def _continuation(graph, arm, outbound, stop_at_junction=False, pass_minor_branches=False):
    at = arm.line[-1]
    tail = at[:2] - arm.line[-2, :2]
    tail /= max(_length(tail), 0.01)
    matches = []
    side_roads = []
    for option in graph.arms(at[:2], 1.8):
        if option.ring != arm.ring or not option.end or abs(option.vertex[2] - at[2]) > 1.15:
            continue
        ray = option.line[1, :2] - option.vertex[:2]
        angle = float(dnp.matmul(ray, tail)) / _length(ray)
        if stop_at_junction and option.part != arm.part and -0.85 < angle <= 0.82:
            if not pass_minor_branches or ROAD_TIER[option.spec.cls] <= ROAD_TIER[arm.spec.cls]:
                return None
            side_roads.append(option)
        if option.allows(outbound) and angle > (-0.15 if arm.ring else 0.82):
            matches.append(option)
    if stop_at_junction:
        if side_roads and len(matches) == 1:
            chosen = matches[0]
            ray = chosen.line[1, :2] - chosen.vertex[:2]
            if (chosen.spec.cls != arm.spec.cls or chosen.spec.link != arm.spec.link
                    or _length(chosen.vertex[:2] - at[:2]) > .5
                    or float(dnp.matmul(ray, tail)) < .94 * _length(ray)):
                return None
        return matches[0] if len(matches) == 1 else None
    if len(matches) == 1:
        return matches[0]
    same = [option for option in matches if arm.way is not None and option.way == arm.way]
    return same[0] if len(same) == 1 else None


def _divided_entry_upstream(graph, arm, paired_exits):
    """Follow a ring entry past its paired opposing lane at their undivided road."""
    at = arm.line[-1]
    forks = [other for other in graph.arms(at[:2], 1.8)
             if other.part != arm.part and abs(other.vertex[2] - at[2]) <= 1.15]
    if len(forks) != 2 or any(not other.end or other.ring or other.spec.cls != arm.spec.cls
                             or other.spec.link or abs(other.vertex[2] - at[2]) > .45
                             or _length(other.vertex[:2] - at[:2]) > .6 for other in forks):
        return None
    sibling = next((other for other in forks if (other.part, -other.sense) in paired_exits), None)
    if sibling is None:
        return None
    upstream = next(other for other in forks if other is not sibling)
    if upstream.spec.oneway:
        return None
    tail = at[:2] - arm.line[-2, :2]
    axis = upstream.line[1, :2] - upstream.vertex[:2]
    branch = sibling.line[1, :2] - sibling.vertex[:2]
    if (float(dnp.dot(tail, axis)) < .90 * _length(tail) * _length(axis)
            or float(dnp.dot(tail, branch)) > -.73 * _length(tail) * _length(branch)):
        return None
    return upstream


def _approach_line(graph, arm, reach=62.0, stop_at_junction=False, pass_minor_branches=False, *, paired_exits=()):
    """Follow a split approach upstream across a clear continuation."""
    lines = [arm.line]
    used = {arm.part}
    for _ in range(7):
        if sum(furniture._arclen(line)[-1] for line in lines) >= reach:
            break
        next_arm = _continuation(graph, arm, False, stop_at_junction, pass_minor_branches)
        if next_arm is None and len(lines) == 1 and paired_exits and arm.spec.oneway and not arm.spec.link:
            next_arm = _divided_entry_upstream(graph, arm, paired_exits)
        arm = next_arm
        if arm is None or arm.part in used:
            break
        used.add(arm.part)
        lines.append(
            arm.line[1:] if _length(lines[-1][-1, :2] - arm.vertex[:2]) < 0.05 else arm.line
        )
    return np.concatenate(lines)


def _ring_path(graph, entry):
    path = []
    used = set()
    for _ in range(32):
        if entry.key in used:
            return path, True
        path.append(entry)
        used.add(entry.key)
        entry = _continuation(graph, entry, True)
        if entry is None:
            break
    return path, False


def _ring_reaches(path, leaving):
    for entry in path:
        distances = dnp.hypot(*(entry.line[:, :2] - leaving.vertex[:2]).T)
        match = int(np.argmin(distances))
        if (
            distances[match] <= (1.8 if leaving.end or match == len(entry.line) - 1 else 0.20)
            and abs(entry.line[match, 2] - leaving.vertex[2]) <= 1.15
        ):
            return True
    return False


def _signed_outlet(approach, leave, plan, panel):
    """Keep alternate routes on the exact mapped approach and outlet."""
    labels = panel['names']
    codes = [frsubstitution.tokens(name) for name in labels]
    ordinary = [i for i, ref in enumerate(codes) if not ref]
    if ordinary:
        if len(ordinary) != len(labels):
            panel = dict(panel, names=[labels[i] for i in ordinary])
            for field in ('distance', 'route_distances', 'tourist_kinds'):
                if field in panel:
                    panel[field] = [panel[field][i] for i in ordinary if i < len(panel[field])]
        yield leave, panel
    if (panel['source'] not in ('road', 'relation', 'reviewed') or leave.way is None
            or leave.way != panel.get('way') or approach.way is None or approach.way != plan.get('way')):
        return
    if 'fr_itineraries' in panel:
        typed = panel['fr_itineraries'] or ()
        codes = [frsubstitution.tokens(value) for value in ((typed,) if isinstance(typed, str) else typed)]
    refs = [ref for value in (panel.get('ref'), panel.get('routes')) for ref in frrouterefs.labels(value)
            if ref.startswith('S ')]
    if names := list(dict.fromkeys([*refs, *('S ' + ref[1:] for group in codes for ref in group)])):
        marker = dict(names=names, source=panel['source'], colour='yellow', itinerary=True)
        if 'exit' in panel:
            marker['exit'] = panel['exit']
        yield leave, marker


def _outlets(frame, graph, plan, at, arms, approach, ring_path):
    """Yield the catalogue labels whose outgoing branches exist in the live graph."""
    priority_ring = plan.get('junction') in ('roundabout', 'mini') and bool(ring_path)
    for panel in plan['panels']:
        exact = plan.get('reviewed', False) or panel.get('legacy_priority', False)
        if panel.get('legacy_priority') and approach.way != plan['way']:
            continue
        hint = _xy(frame, panel['out'])
        if 'exit' in panel:
            fork = _xy(frame, panel['exit'])
            if not ring_path:
                continue
            if not priority_ring and _match(arms, at, _xy(frame, panel['ring']), None, True, ring=True) is None:
                continue
            options = [
                arm for arm in graph.arms(fork, 2 * MATCH_M if priority_ring else MATCH_M)
                if not arm.ring and _ring_reaches(ring_path, arm)
            ]
            leave = _match(options, fork, hint, panel.get('way'), True, exact=exact)
            if leave is not None:
                yield from _signed_outlet(approach, leave, plan, panel)
        elif priority_ring:
            options = [arm for arm in arms if not arm.ring and _ring_reaches(ring_path, arm)]
            leave = _match(options, at, hint, panel.get('way'), True, exact=exact)
            if leave is not None:
                lat, lon, _ = frame.enu_to_geodetic(*leave.vertex)
                yield from _signed_outlet(approach, leave, plan, dict(panel, exit=[round(lon * 1e7), round(lat * 1e7)]))
        else:
            leave = _match((arm for arm in arms if arm.spec.cls in LOCAL_DECISIONS), at, hint, panel.get('way'), True, exact=exact)
            if leave is not None and _connected(approach, leave):
                yield from _signed_outlet(approach, leave, plan, panel)


def _name(value):
    return ''.join(
        c for c in unicodedata.normalize('NFKD', value.casefold()) if c.isalnum()
    )


@dataclass
class Site:
    plan: dict
    approach: Arm
    outlets: list
    ring: bool
    network: tuple = ()
    unlabelled: tuple = ()
    diagram_turns: dict | None = None
    paired_exits: tuple = ()
    ring_key: frozenset | None = None
    lead_in: Arm | None = None
    ring_choices: tuple = ()


def _near_box(box, p, margin):
    x0, y0, x1, y1 = box
    return x0 - margin <= p[0] < x1 + margin and y0 - margin <= p[1] < y1 + margin


def ring_spans(frame, box, bridges, roundabouts, solved, ways, tags, elev):
    """Close an explicitly mapped circle over an open road or waterway.

    Stacked islands require a tunnel below them. An ordinary bridge still
    belongs to the ring for routing. Keep these arcs out of pavement and
    mount geometry. Only their two ends can join a ground approach.
    """
    import roads
    import osmtags

    present = {fid for fid, *_ in solved}
    for fid, (feats, i, spec) in bridges.items():
        if fid in present or not roads.is_ring(feats, i):
            continue
        for part in roads.bridge_parts(feats, i):
            if len(part) < 2:
                continue
            lon, lat = np.asarray(part)[:, :2].T
            line = np.column_stack(frame.geodetic_to_enu(lat, lon, elev(lat, lon)))
            if not any(_near_box(box, p, ADVANCE_REACH_M + 105.) for p in (line[0], line[-1])):
                continue
            way = osmtags.way_id(str(feats.attrs['src_record'][i])) if 'src_record' in feats.attrs else None
            ways[fid] = way
            sense = roundabouts.setdefault(fid, spec.dir or 1)
            tags.setdefault(fid, {}).setdefault('ring_spans', []).append(line)
            yield fid, spec._replace(dir=sense, oneway=True), line, float(lon.mean())


def _ring_legs(graph, path):
    legs = {}
    endpoints = {}
    for segment in path:
        spans = graph.route_tags.get(graph.ids[segment.part], {}).get('ring_spans', ())
        deck = any(np.shares_memory(segment.line, span) for span in spans)
        for i, point in enumerate(segment.line):
            if deck and 0 < i < len(segment.line) - 1:
                continue
            end = segment.end if i == 0 else i == len(segment.line) - 1
            for arm in graph.arms(point[:2], 2.75):
                if not arm.end and _length(arm.line[-1, :2] - arm.vertex[:2]) < 2.75:
                    # A clipped return stub beside its own mouth is not
                    # another inbound lane or an outward destination.
                    continue
                if arm.ring or abs(arm.vertex[2] - point[2]) > 1.15:
                    continue
                if _length(arm.vertex[:2] - point[:2]) <= (1.8 if end or arm.end else 0.20):
                    legs[arm.key] = arm
                elif arm.end and arm.spec.cls in RING_THROUGH:
                    endpoints[arm.key] = arm
    if endpoints.keys() - legs.keys():
        rim = np.concatenate([segment.line[:-1] for segment in path] + [path[0].line[:1]])
        marks = furniture._arclen(rim)
        for key, arm in endpoints.items():
            if (key not in legs and not any(_same_outgoing_road(graph, arm, other) for other in legs.values())
                    and (mouth := _trimmed_mouth(arm, path, rim, marks)) is not None):
                legs[key] = arm
                graph.trimmed_mouths[key] = mouth
    # A road can hit a densely sampled ring at both its endpoint and
    # the next control point. Collapse only aliases of the same directed
    # road at this mouth. Other exits sharing a turn stay distinct.
    if any(not arm.end for arm in legs.values()):
        for key, arm in list(legs.items()):
            if not arm.end and any(other.end and _same_outgoing_road(graph, arm, other)
                                   for other in legs.values()):
                del legs[key]
    return legs.values()


def _trimmed_mouth(arm, path, rim, marks):
    """Reconnect the short same-grade gap at a trimmed fork on the circle."""
    if furniture._arclen(arm.line)[-1] < 8. or signplacement.inside(arm.vertex[:2], rim[:-1, :2]):
        return None
    probes, _ = furniture._at(arm.line, np.array([0., 4., 8.]))
    stations = furniture._project(rim, probes[:, :2])
    feet, _ = furniture._at(rim, stations)
    gap = dnp.norm(probes[:, :2] - feet[:, :2], axis=1)
    if (gap[0] > TRIMMED_RING_GAP_M or abs(feet[0, 2] - arm.vertex[2]) > TRIMMED_RING_LEVEL_M
            or gap[1] < gap[0] + .35 or gap[2] < gap[0] + 1.0):
        return None
    # Build the driver's upstream circulation path from the projected mouth.
    i = int(np.searchsorted(marks, stations[0], side='right')) - 1
    starts = np.cumsum([len(segment.line) - 1 for segment in path])
    source = path[min(int(np.searchsorted(starts, i, side='right')), len(path) - 1)]
    previous = np.concatenate((rim[i::-1], rim[-2:i:-1]))
    if _length(previous[0, :2] - feet[0, :2]) < .02:
        previous = previous[1:]
    return np.vstack((feet[0], previous)), source.spec.width


def _straight_labels(sites):
    labels = {}
    for site in sites:
        arm = site.approach
        if site.ring or arm.spec.cls not in THROUGH:
            continue
        pts, _ = furniture._at(arm.line, np.array([12.0]))
        incoming = arm.vertex[:2] - pts[0, :2]
        for leave, panel in site.outlets:
            if (panel['source'] == 'route' or panel.get('local') or panel.get('centre') or panel.get('itinerary')
                    or leave.spec.cls not in THROUGH):
                continue
            pts, _ = furniture._at(leave.line, np.array([12.0]))
            ray = pts[0, :2] - leave.vertex[:2]
            if float(dnp.matmul(incoming, ray)) >= .88 * _length(incoming) * _length(ray):
                labels.setdefault((arm.part, -arm.sense), []).append((arm.vertex, panel))
    return labels


def _downstream_label(graph, branch, labels, *, strict=False):
    """Borrow a straight-ahead destination only along the same driven road."""
    if not labels:
        return None
    used = set()
    reach = CONTINUATION_M
    for _ in range(6):
        if branch.key in used:
            break
        used.add(branch.key)
        stations = furniture._arclen(branch.line)
        choices = []
        for point, panel in labels.get((branch.part, branch.sense), ()):
            distance = dnp.hypot(*(branch.line[:, :2] - point[:2]).T)
            at = int(np.argmin(distance))
            if distance[at] <= .20 and 1.8 < stations[at] <= reach:
                choices.append((stations[at], SOURCE_ORDER[panel['source']], panel))
        if choices:
            return min(choices, key=lambda item: item[:2])[2]
        reach -= stations[-1]
        if reach <= 0:
            break
        branch = _continuation(graph, branch, True, stop_at_junction=strict)
        if branch is None:
            break
    return None


def fallback_context(roads, box, french=None):
    """A possible major local decision, using only already loaded ground roads."""
    major = False
    count = 0
    lo, hi = np.asarray(box[:2])-ADVANCE_REACH_M, np.asarray(box[2:])+ADVANCE_REACH_M
    for _, spec, line, _ in roads:
        if spec.kind != 'paved' or (spec.cls not in LOCAL_DECISIONS and not spec.link) or len(line) < 2:
            continue
        near = tuple(point for point in (line[0], line[-1]) if _near_box(box, point, ADVANCE_REACH_M))
        if not near:
            # The minor road can join at an internal vertex of the mainline.
            at = np.flatnonzero(np.all((line[:, :2] >= lo) & (line[:, :2] < hi), axis=1))
            if not len(at):
                continue
            near = (line[at[0]], line[at[-1]])
        count += 1
        if not major and (spec.cls in RING_THROUGH or count >= 3):
            major = french is None or any(french(*point) for point in near)
        if count >= 2 and major:
            return True
    return False


def _junction_arms(graph, endpoint):
    """Use one vertex per feature part. Densely sampled bends often have
    several vertices inside the endpoint tolerance, including tiny artificial
    reverse arms where a slip reaches a merge.
    """
    best = {}
    for arm in graph.arms(endpoint.vertex[:2], 1.8):
        if arm.ring or not _connected(endpoint, arm):
            continue
        distance = _length(endpoint.vertex[:2] - arm.vertex[:2])
        key = (not arm.end, distance)
        if arm.part not in best or key < best[arm.part][0]:
            best[arm.part] = key, [arm]
        elif key == best[arm.part][0]:
            best[arm.part][1].append(arm)
    return [arm for _, rows in best.values() for arm in rows]


def _decision_legs(graph, box, *, branches=THROUGH, approaches=MAJOR_JUNCTION_ROADS, public=False):
    """Discover true T-junctions and crossroads on the local through network."""
    seen = set()
    for part, (spec, line, way, ring) in enumerate(graph.parts):
        if ring or (spec.link and not public) or spec.cls not in branches:
            continue
        for sense, away in ((1, line), (-1, line[::-1])):
            if not _near_box(box, away[0], ADVANCE_REACH_M):
                continue
            endpoint = Arm(part, spec, away, way, sense, False, True)
            options = {arm.key: arm for arm in _junction_arms(graph, endpoint)
                       if public or not arm.spec.link}
            key = frozenset(options)
            if key in seen or len(key) < 3 or len({arm.part for arm in options.values()}) < 2:
                continue
            inbound = [arm for arm in options.values() if arm.spec.cls in approaches and arm.allows(False)]
            if not inbound:
                continue
            # Built-up roads get position arrows, so only search neighbouring
            # tiles as far as those arrows can actually be mounted.
            if all(getattr(arm.spec, 'urban', False) for arm in inbound) and not _near_box(box, away[0], max(LOCAL_STATIONS) + 8.):
                continue
            seen.add(key)
            yield key, options.values()
            if len(seen) >= MAX_RUNTIME_JUNCTIONS:
                return


def destination_entries(frame, box):
    """Read only the already bundled mapped town entries near this decision tile."""
    x0, y0, x1, y1 = box
    reach = ADVANCE_REACH_M + DESTINATION_REACH_M
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-reach, x1+reach]), np.array([y0-reach, y1+reach]), 0.)
    return [row for row in townsigns.bundled().nearby((min(lon), min(lat), max(lon), max(lat)))
            if row.get('way') and row.get('kind') in ('begin', 'both') and not row.get('name_estimated')
            and row.get('name') and not _name(row['name']).startswith('finde')]


def _town_entries(frame, graph, rows):
    """Match mapped entry faces only to the exact OSM source way."""
    if not rows:
        return {}
    ways = {way for spec, _, way, ring in graph.parts if way and not ring and spec.cls in THROUGH}
    result = {}
    for row in rows:
        if row['way'] not in ways:
            continue
        point = np.asarray(frame.geodetic_to_enu(row['lat'], row['lon'], 0.)[:2])
        centre = row.get('centre')
        toward = None if centre is None else np.asarray(frame.geodetic_to_enu(centre[1], centre[0], 0.)[:2])-point
        result.setdefault(row['way'], []).append((point, toward, row))
    return result


def _entry_label(graph, branch, entries):
    """Follow the directed exit until a checkable town entry or an ambiguous junction."""
    if not entries:
        return None
    remaining = DESTINATION_REACH_M
    seen = set()
    for _ in range(6):
        if branch.key in seen or branch.ring or branch.spec.link or branch.spec.cls not in THROUGH:
            break
        seen.add(branch.key)
        matches = []
        for point, toward, row in entries.get(branch.way, ()):
            station = furniture._project(branch.line, point[None])
            if not 15. <= station[0] <= remaining:
                continue
            near, directions = furniture._at(branch.line, station)
            travel = directions[0, :2]
            into = townsigns.entry_direction(row, travel, toward)
            if into is not None and _length(point-near[0, :2]) <= 8. and float(dnp.dot(travel, into)) >= .88:
                matches.append((float(station[0]), row['name'], row))
        if matches:
            first, name, row = min(matches, key=lambda match: match[:2])
            if any(abs(at-first) < 18. and _name(other) != _name(name) for at, other, _ in matches):
                return None
            return dict(names=[name], source='route', live_destination=True, ref=row.get('ref', ''))
        remaining -= float(furniture._arclen(branch.line)[-1])
        if remaining <= 15. or (branch := _continuation(graph, branch, True, stop_at_junction=True)) is None:
            break
    return None


def _route_refs(raw):
    return frrouterefs.find(raw)


def _route_continuation(graph, branch):
    """A short feeder can inherit a route from one connected onward arm."""
    point = branch.line[-1]
    travel = point[:2] - branch.line[-2, :2]
    forward = []
    for arm in graph.arms(point[:2], 1.8):
        endpoint_gap = 1.8 if arm.end else .20
        if (arm.part == branch.part or arm.ring or arm.spec.cls not in RING_THROUGH or not arm.allows(True)
                or abs(arm.vertex[2]-point[2]) > 1.15 or _length(arm.vertex[:2]-point[:2]) > endpoint_gap):
            continue
        ray = arm.line[1, :2] - arm.vertex[:2]
        alignment = .18 if branch.spec.link and arm.spec.cls in ('motorway', 'trunk') else .78
        if float(dnp.matmul(travel, ray)) >= alignment * _length(travel) * _length(ray):
            forward.append(arm)
    return forward


def _network_legend(kind, ref, name=''):
    refs = _route_refs(ref)
    if kind == 'motorway':
        routes = '-'.join(prefix+number for prefix, number in refs if prefix == 'A')
        return 0, routes or 'Autoroute', 'blue', 'motorway', kind
    route = next((prefix+' '+number for prefix, number in refs if prefix in ('A', 'C', 'D', 'M', 'N', 'T')), '')
    route = route or next((' '.join(ref) for ref in refs), '')
    if route or name:
        return (1 if kind == 'expressway' else 2), route or name, 'white', None, kind
    return None


def _network_panel(frame, graph, leave, route_tags):
    """Resolve numbered direct outlets and motorway/expressway feeders from live roads."""
    if not leave.allows(True):
        return None
    branch = leave
    remaining = CONNECTOR_REACH_M
    seen = set()
    best = linked = signed = None
    linked_way = None
    routes = {}
    exact = route_tags.get(graph.ids[leave.part], {}) if leave.spec.link and leave.spec.oneway else {}
    posted = frrouterefs.labels(exact.get('destination_refs_by_dir', {}).get(leave.sense, ()))
    for _ in range(6):
        if branch.part in seen:
            break
        seen.add(branch.part)
        tags = route_tags.get(graph.ids[branch.part], {})
        ref = tags.get('ref', '')
        posted_motorways = tags.get('motorway_destinations', {}).get(branch.sense, ())
        if signed is None and posted_motorways:
            signed = _network_legend('motorway', ';'.join(posted_motorways))
            routes[signed] = frrouterefs.labels(posted_motorways)
        if branch.spec.link and branch.spec.oneway:
            destination = tags.get('destination_ref', '')
            if not destination and branch.spec.cls == 'motorway':
                destination = ref
            if signed is None and any(prefix == 'A' for prefix, _ in _route_refs(destination)):
                signed = _network_legend('motorway', destination)
                routes[signed] = frrouterefs.labels(destination)
            proof = tags.get('linked_route') or {}
            if linked is None and proof.get('kind') in ('motorway', 'expressway'):
                linked = _network_legend(proof['kind'], proof.get('ref', ''), proof.get('name', ''))
                routes[linked] = frrouterefs.labels(proof.get('ref'))
                linked_way = proof.get('way')
        elif not branch.spec.link and branch.spec.cls == 'motorway':
            best = _network_legend('motorway', ref)
            routes[best] = frrouterefs.labels(ref)
            if linked and linked[0] == 0 and best[1] == 'Autoroute' and branch.way == linked_way and linked_way is not None:
                best = linked
            if signed and (best[1] == 'Autoroute' or set(_route_refs(best[1])) & set(_route_refs(signed[1]))):
                best = signed
            break
        elif not branch.spec.link:
            expressway = bool(tags.get('expressway'))
            cls = branch.spec.cls
            if expressway or cls in ('trunk', 'primary', 'secondary', 'tertiary'):
                name = tags.get('name', '') if expressway or cls in ('secondary', 'trunk') else ''
                legend = _network_legend('expressway' if expressway else 'secondary', ref,
                                         name or ('Voie rapide' if expressway else ''))
                routes[legend] = frrouterefs.labels(ref)
                if linked and branch.way == linked_way and linked_way is not None and linked[0] == 1 and not ref:
                    legend = linked
                if linked and branch.way != linked_way and (expressway or cls == 'trunk'):
                    linked = None
                if legend is not None and (best is None or legend[0] < best[0]):
                    best = legend
        remaining -= float(furniture._arclen(branch.line)[-1])
        if remaining <= 0.0:
            break
        onward = _route_continuation(graph, branch)
        if len(onward) != 1:
            if onward:
                linked = None
            break
        branch = onward[0]
    if best is None or best[0] > 0:
        best = signed or min((p for p in (best, linked) if p is not None), key=lambda p: p[0], default=None)
    if best is None and not posted:
        return None
    lat, lon, _ = frame.enu_to_geodetic(*leave.vertex)
    if best is None:
        return dict(names=list(posted), source='network', colour='white', routes=posted,
                    exit=[round(lon*1.e7), round(lat*1.e7)])
    _, name, colour, symbol, network_class = best
    return dict(names=[name], source='network', colour=colour, symbol=symbol, network_class=network_class,
                routes=tuple(dict.fromkeys((*posted, *routes.get(best, ())))),
                exit=[round(lon*1.e7), round(lat*1.e7)])


def _roundabout_access_symbols(outlets, network):
    """Give signed all-directions panels the motorway symbol on the verified exit."""
    motorway = {leave.key for leave, row in network if row.get('network_class') == 'motorway'}
    for leave, row in outlets:
        if leave.key in motorway and not row.get('local') and not row.get('symbol'):
            broad = [name for name in row['names'] if _name(name) in ('toutesdirections', 'autresdirections')]
            if broad:
                symbols = dict(row.get('symbols_by_name') or {})
                for name in broad:
                    symbols.setdefault(name, 'motorway')
                row = dict(row, symbols_by_name=symbols)
        yield leave, row


def _network_sites(frame, graph, legs, sites, box, french, route_tags, *, ring=True):
    """Match route labels to live exits, including the outlets of existing rural stacks."""
    if ring:
        legs = [arm for arm in legs if not route_tags.get(graph.ids[arm.part], {}).get('roundabout_restricted')]
    outgoing = [arm for arm in legs if arm.allows(True)]
    panels = [(arm, panel) for arm in outgoing if arm.spec.cls in RING_THROUGH
              and (panel := _network_panel(frame, graph, arm, route_tags)) is not None]
    if not panels:
        return panels
    for arm in legs:
        if arm.spec.cls not in RING_THROUGH or not arm.allows(False) or not _near_box(box, arm.vertex, ADVANCE_REACH_M):
            continue
        site = sites.get(arm.key)
        if ((site is None and not ring) or (site is not None and site.plan.get('reviewed'))
                or not french(*arm.vertex)):
            continue
        at = arm.vertex[:2]
        travel = _incoming_direction(arm)
        turns = {leave.key: _turn(at, travel, leave, ring)[0] for leave in outgoing if leave.key != arm.key}
        labelled = {leave.key: panel for leave, panel in site.outlets if 'exit' in panel} if site is not None else {}
        options = []
        for leave, panel in panels:
            if not turns.get(leave.key):
                continue
            if ring:
                panel = dict(panel, exit=labelled.get(leave.key, panel)['exit'])
            else:
                panel = {key: value for key, value in panel.items() if key != 'exit'}
            options.append((leave, panel))
        if not options:
            continue
        if site is None:
            lat, lon, _ = frame.enu_to_geodetic(*arm.vertex)
            ident = f'junction/{graph.ids[arm.part]}/{lon:.7f},{lat:.7f}/{arm.sense}'
            site = sites[arm.key] = Site({'id': ident, 'advance_only': True}, arm, [], True)
        site.network = tuple(options)
        site.unlabelled = tuple(sorted({turn for turn in turns.values() if turn}))
    return panels


def _complete_local_destinations(frame, graph, legs, sites, box, french, labels, entries, route_tags):
    """Add a proven outgoing destination only to an unsigned movement."""
    outlets = {}
    for leave in legs:
        if leave.allows(True) and leave.spec.cls in THROUGH:
            panel = _downstream_label(graph, leave, labels, strict=True) or _entry_label(graph, leave, entries)
            if panel is not None:
                # A junction ahead may sign the same through journey. Its
                # measured distances and original mounting location belong there.
                outlets[leave.key] = (leave, dict(names=panel['names'], source='route', live_destination=True,
                                                  ref=panel.get('ref', '')))
    if not outlets:
        return
    for arm in legs:
        if (arm.spec.cls not in MAJOR_JUNCTION_ROADS or not arm.allows(False)
                or route_tags.get(graph.ids[arm.part], {}).get('expressway')
                or not _near_box(box, arm.vertex, ADVANCE_REACH_M) or not french(*arm.vertex)):
            continue
        site = sites.get(arm.key)
        if site is not None and site.plan.get('reviewed'):
            continue
        named = {leave.key for leave, _ in site.outlets} if site is not None else set()
        travel = _incoming_direction(arm)
        additions = [(leave, panel) for key, (leave, panel) in outlets.items()
                     if key != arm.key and key not in named and _connected(arm, leave)
                     and _turn(arm.vertex[:2], travel, leave, False)[0]]
        if not additions:
            continue
        if site is None:
            lat, lon, _ = frame.enu_to_geodetic(*arm.vertex)
            ident = f'junction/{graph.ids[arm.part]}/{lon:.7f},{lat:.7f}/{arm.sense}'
            site = sites[arm.key] = Site({'id': ident, 'junction': 'intersection'}, arm, [], False)
        site.outlets.extend(additions)


def _public(graph, arm):
    tags = graph.route_tags.get(graph.ids[arm.part], {})
    return (not arm.ring and arm.spec.cls in LOCAL_DECISIONS and not tags.get('roundabout_restricted')
            and not tags.get('expressway'))


def _access_legs(graph, branch):
    """Directed outgoing roads at the other end of a connector, excluding U-turns."""
    end = replace(branch, line=branch.line[::-1], sense=-branch.sense, end=True)
    travel = _incoming_direction(end)
    return [leave for leave in _junction_arms(graph, end)
            if leave.part != branch.part and leave.allows(True)
            and _public(graph, leave) and _turn(end.vertex[:2], travel, leave, False)[0]]


def _destination(graph, arm, labels, entries, remaining=420., used=()):
    """Bind the first verified destination to a driven path. At a fan-out
    a common legend is usable only if *every* continuation reaches it.
    """
    if arm.part in used or len(used) >= 6 or remaining < 0.:
        return None
    fid = graph.ids[arm.part]
    tag = graph.route_tags.get(fid, {})
    direct = tag.get('guidance', {}).get(arm.sense, {}).get('destination')
    if direct and '|' not in direct:
        if names := _legends(direct):
            return dict(names=names, evidence='destination', via=[fid])
    if panel := _downstream_label(graph, arm, labels, strict=True) or _entry_label(graph, arm, entries):
        return dict(names=list(panel['names']), evidence='connected_sign', via=[fid], ref=panel.get('ref', ''))
    refs = frrouterefs.labels(tag.get('destination_refs_by_dir', {}).get(arm.sense, ()))
    refs = refs or frrouterefs.labels(tag.get('ref'))
    if refs:
        return dict(names=list(refs[:2]), evidence='route', via=[fid])
    length = furniture._arclen(arm.line)[-1]
    name = tag.get('name')
    if name and not arm.spec.link and (length >= 55. or arm.spec.cls in MAJOR_JUNCTION_ROADS):
        # Never use a cul-de-sac as an inferred destination just for its street name.
        if arm.spec.cls in ('unclassified', 'residential', 'living_street') and not _access_legs(graph, arm):
            return None
        return dict(names=[name], evidence='street', via=[fid], terminal=arm)
    if length >= remaining or not (arm.spec.oneway or arm.spec.link or length <= 95.):
        return None
    onward = _access_legs(graph, arm)
    if not 1 <= len(onward) <= 3 or len(onward) > 1 and len(used) >= 3:
        return None
    rows = [_destination(graph, edge, labels, entries, remaining-length, (*used, arm.part)) for edge in onward]
    if not all(rows) or any(row['names'] != rows[0]['names'] for row in rows[1:]):
        return None
    if len(rows) > 1:
        return dict(names=rows[0]['names'], evidence='common_route', via=[fid])
    return dict(rows[0], via=[fid, *rows[0]['via']])


def _legends(text):
    return list(dict.fromkeys(item.strip() for item in text.split(';')
                              if 1 < len(item.strip()) <= 55 and item.strip().lower() != 'none'))[:3]


def _lane_guidance(graph, approach):
    tags = graph.route_tags.get(graph.ids[approach.part], {})
    hints = tags.get('guidance', {}).get(-approach.sense, {})
    turns = hints.get('turn_lanes', '').split('|')
    names = hints.get('destination_lanes', '').split('|')
    if approach.spec.oneway and approach.spec.lanes and len(turns) != approach.spec.lanes:
        return {}
    by_turn = {}
    for index, text in enumerate(turns):
        for movement in text.split(';'):
            turn = {'through': 'straight', 'left': 'left', 'right': 'right',
                    'slight_left': 'left', 'slight_right': 'right'}.get(movement)
            if turn:
                lanes, targets = by_turn.setdefault(turn, ([], []))
                lanes.append(index + 1)
                if len(turns) == len(names) and ';' not in text:
                    targets.extend(_legends(names[index]))
    return by_turn


def _outbound_turns(approach, legs):
    travel = _incoming_direction(approach)
    turns = {}
    for leave in legs:
        if leave.key == approach.key or not leave.allows(True):
            continue
        turn, angle = _turn(approach.vertex[:2], travel, leave, False)
        if turn:
            turns[leave.key] = turn, angle
    # A shallow slip may start almost tangent to a through lane. Compare
    # both actual rays instead of giving the driver two straight arrows.
    straight = sorted((abs(a), a, k) for k, (t, a) in turns.items() if t == 'straight')
    if len(straight) > 1:
        _, axis, _ = straight[0]
        for _, angle, key in straight[1:]:
            if abs(angle-axis) >= 5.:
                turns[key] = ('left' if angle > axis else 'right'), angle
    return turns


def _guide_id(frame, graph, arm):
    lat, lon, _ = frame.enu_to_geodetic(*arm.vertex)
    return f'junction/{graph.ids[arm.part]}/{lon:.7f},{lat:.7f}/{arm.sense}'


def _road_details(graph, arm):
    fid = graph.ids[arm.part]
    tags = graph.route_tags.get(fid, {})
    return dict(fid=fid, way=arm.way, cls=arm.spec.cls, ref=tags.get('ref', ''), name=tags.get('name', ''),
                lanes=arm.spec.lanes, oneway=arm.spec.oneway, dir=arm.sense)


def _merge_approach(graph, approach):
    """A short channel between a one-way merge and a split may have no
    readable station of its own. Require one unambiguous through feeder.
    """
    if (not approach.spec.oneway or approach.spec.cls not in THROUGH
            or furniture._arclen(approach.line)[-1] >= 15.):
        return None
    merge = replace(approach, line=approach.line[::-1], sense=-approach.sense, end=True)
    incoming = [arm for arm in _junction_arms(graph, merge) if arm.part != approach.part]
    if len(incoming) < 2 or any(not arm.end or not arm.spec.oneway or not arm.allows(False)
                                or not _public(graph, arm) for arm in incoming):
        return None
    axis = _incoming_direction(merge)
    through = []
    for arm in incoming:
        ray = -_incoming_direction(arm)
        angle = float(dnp.dot(axis, ray)) / max(.01, _length(axis) * _length(ray))
        if angle > .82:
            if angle < .94 or arm.spec.cls != approach.spec.cls or arm.spec.link != approach.spec.link:
                return None
            through.append(arm)
    return through[0] if len(through) == 1 else None


def _local_choices(frame, graph, legs, sites, french, labels, entries, audit):
    """Only supplement decisions without a reviewed or mapped approach plan."""
    legs = [a for a in legs if _public(graph, a)]
    if len(legs) < 3:
        return
    guided = {}
    for approach in legs:
        if not approach.allows(False) or not french(*approach.vertex):
            continue
        turns = _outbound_turns(approach, legs)
        if len(turns) < 2:
            continue
        known = sites.get(approach.key)
        if known and (known.ring or known.plan.get('reviewed') or not known.outlets
                      or not all(panel.get('legacy_priority') for _, panel in known.outlets)):
            continue
        signed = {(arm.part, arm.sense): panel for arm, panel in known.outlets} if known else {}
        ident = known.plan['id'] if known else _guide_id(frame, graph, approach)
        lanes = _lane_guidance(graph, approach)
        outlets = []
        branches = []
        directions = [t for t, _ in turns.values()]
        split = len(legs) > 4 or any(a.spec.link or a.spec.oneway for a in legs)
        for leave in legs:
            if leave.key not in turns:
                continue
            turn, angle = turns[leave.key]
            numbers, names = lanes.get(turn, ([], []))
            signed_panel = signed.get((leave.part, leave.sense))
            if known and signed_panel is None:
                continue  # Do not override the catalogue's permitted movements.
            if leave.key not in guided:
                guided[leave.key] = _destination(graph, leave, labels, entries)
            data = guided[leave.key]
            if signed_panel:
                data = dict(signed_panel, evidence='matched_route', via=[graph.ids[leave.part]])
            if names and directions.count(turn) == 1:
                data = dict(names=list(dict.fromkeys(names)), evidence='destination_lanes', via=[graph.ids[leave.part]])
            if audit is not None:
                branch = _road_details(graph, leave)
                branch.update(turn=turn, lanes=numbers, names=[], source='unknown')
                if data:
                    branch.update(names=data['names'], source=data['evidence'], via=data['via'])
                branches.append(branch)
            if data and directions.count(turn) == 1:
                outlets.append((leave, dict(data, source='route', live_destination=True, guide_turn=turn,
                                             itinerary=turn == 'straight', guide_lanes=numbers)))
        # A shared street name need not mean the same route. When both exits
        # lead to opposite stretches of a named road, use the proven outward
        # heading of each stretch to qualify the name, or withhold both.
        _distinct_headings(outlets)
        if audit is not None:
            for leave, panel in outlets:
                for branch in branches:
                    if branch['fid'] == graph.ids[leave.part] and branch['dir'] == leave.sense:
                        branch['names'] = panel['names']
            incoming = _road_details(graph, approach)
            incoming['dir'] = -approach.sense
            audit[approach.key] = dict(id=ident, at=approach.vertex.tolist(), incoming=incoming,
                                        junction='channelized' if split else 'intersection', branches=branches,
                                        status='rejected', reason='missing_destination', emitted=[])
        if not outlets or not any(panel['guide_turn'] != 'straight' for _, panel in outlets):
            continue
        if all(a.spec.cls in ('residential', 'living_street') for a in legs) and all(
                p['evidence'] == 'street' for _, p in outlets):
            continue
        # Existing placement tests preserve signed rural and reviewed distances.
        plan = dict(known.plan if known else {}, id=ident, junction='intersection', guided=True, channelized=split)
        if approach.spec.kmh:
            plan['advance_m'] = min(115., max(70., round(approach.spec.kmh * 1.25)))
        lead_in = _merge_approach(graph, approach) if split and len(outlets) >= 2 else None
        sites[approach.key] = Site(plan, approach, outlets, False, lead_in=lead_in)


def _distinct_headings(outlets):
    groups = {}
    for _, panel in outlets:
        groups.setdefault(tuple(panel['names']), []).append(panel)
    drop = set()
    for rows in groups.values():
        if len(rows) < 2:
            continue
        headings = []
        for panel in rows:
            if panel['evidence'] != 'street':
                break
            out = panel['terminal'].line
            point, _ = furniture._at(out, np.array([100.]))
            x, y = point[0, :2] - out[0, :2]
            if max(abs(x), abs(y)) < 45.:
                break
            headings.append(('Est' if x > 0 else 'Ouest') if abs(x) > abs(y) else ('Nord' if y > 0 else 'Sud'))
        if len(set(headings)) != len(rows):
            drop.add(tuple(rows[0]['names']))
        else:
            for panel, heading in zip(rows, headings):
                panel['names'] = [panel['names'][0] + ' ' + heading]
    outlets[:] = [(leave, panel) for leave, panel in outlets if tuple(panel['names']) not in drop]


def _sites(frame, graph, data, box, french, route_tags=None, *, possible=False, town_entries=None, audit=None):
    """Keep surveyed movements first, then complete decisions at the same live junction."""
    sites = {}
    junctions = {}
    rings = {}
    outlet_routes = {}
    mini_arms = set()
    reviewed_stacks = [plan for plan in data if plan.get('exit_stack')]
    margin = ADVANCE_REACH_M + CONTINUATION_M
    ordered = sorted((plan for plan in data if not plan.get('exit_stack')), key=lambda p: (
        min(_source_priority(d) for d in p['panels']), 'junction' not in p, p['id'],
    ))
    for plan in ordered:
        at = _xy(frame, plan['at'])
        if not _near_box(box, at, margin) or not french(*at, 0.0):
            continue
        ring_plan = plan.get('junction') in ('roundabout', 'mini')
        arms = list(graph.arms(at, 2 * MATCH_M if ring_plan else MATCH_M))
        eligible = [arm for arm in arms if ring_plan or arm.spec.cls in LOCAL_DECISIONS]
        if ring_plan and any(arm.ring for arm in arms):
            eligible = [
                arm for arm in arms if not arm.ring and any(
                    entry.ring and entry.allows(True) and _connected(arm, entry) for entry in arms
                )
            ]
        hint = _xy(frame, plan['in'])
        reviewed = plan.get('reviewed', False)
        approach = _match(eligible, at, hint, plan.get('way'), False, exact=reviewed)
        if approach is None and plan.get('ring_ways'):
            # Overture can merge the final ramp fragment into its previous way.
            candidates = [arm for arm in eligible if _length(arm.vertex[:2]-at) <= 2.5]
            approach = _match(candidates, at, hint, None, False)
            if approach is not None:
                station = furniture._project(approach.line, hint[None])
                near, _ = furniture._at(approach.line, station)
                if _length(near[0, :2]-hint) > 2.5:
                    approach = None
        if approach is None:
            continue
        connected = [arm for arm in arms if _connected(arm, approach)]
        entries = [arm for arm in connected if arm.ring and arm.allows(True)]
        entry = min(entries, key=lambda arm: _length(arm.vertex[:2] - approach.vertex[:2]), default=None)
        path, closed = _ring_path(graph, entry) if entry is not None else ([], False)
        if reviewed and ring_plan and (not closed or plan.get('ring_ways') and {arm.way for arm in path} != set(plan['ring_ways'])):
            continue
        outlets = list(_outlets(frame, graph, plan, at, arms, approach, path))
        if not outlets:
            continue
        site = sites.setdefault(approach.key, Site(plan, approach, [], entry is not None))
        site.outlets.extend(outlets)
        if closed:
            key = frozenset(arm.part for arm in path)
            _, known = rings.setdefault(key, (path, []))
            if not plan.get('advance_only'):
                known.extend((arm, panel) for arm, panel in outlets if 'exit' in panel)
            elif plan.get('infer_exit_stacks'):
                # The signed destinations can also identify exact outgoing
                # roads even where a position support has not been surveyed.
                for arm, panel in outlets:
                    known.append((arm, dict(panel, verified_outlet=True)))
                    routes = [ref for ref in frrouterefs.labels(panel.get('motorway_refs')) if ref.startswith('A ')]
                    if routes:
                        known.append((arm, dict(panel, names=routes, colour='blue', symbol='motorway')))
        elif entry is None:
            legs = {arm.key: arm for arm in connected if not arm.ring}
            if plan.get('junction') == 'mini':
                mini_arms.update(legs)
            if len(legs) >= 3:
                _, known = junctions.setdefault(frozenset(legs), (legs.values(), []))
                known.extend(outlets)

    def complete(approaches, known, ring):
        known = sorted(known, key=lambda row: SOURCE_ORDER[row[1]['source']])
        for arm in approaches:
            if arm.spec.cls not in (RING_THROUGH if ring else THROUGH) or not arm.allows(False):
                continue
            if not _near_box(box, arm.vertex, ADVANCE_REACH_M if ring else max(LOCAL_STATIONS) + 5.0):
                continue
            site = sites.get(arm.key)
            # Ordinary turns already covered by the catalogue retain its
            # checked movements, including any restrictions it found.
            checked = site and (not ring or site.plan.get('junction') == 'roundabout')
            verified = {leave.key for leave, _ in site.outlets} if checked else None
            inherited = []
            for leave, panel in known:
                if (leave.key == arm.key or panel.get('local') or panel.get('itinerary') or panel['source'] == 'reviewed'
                        or panel['source'] == 'route' and not panel.get('live_destination')):
                    continue
                if site is not None and site.plan.get('reviewed') and panel.get('live_destination'):
                    continue
                if not ring and not _connected(arm, leave):
                    continue
                if verified is not None and leave.key not in verified and not (ring and panel.get('live_destination')
                                                                               and not site.plan.get('reviewed')):
                    continue
                # A destination on another face does not inherit its survey
                # coordinates or exact mileage. Its road must still lead out.
                copy = {k: v for k, v in panel.items() if k not in {'distance', 'centre'}}
                if panel.get('colour') and panel['source'] in ('road', 'relation'):
                    copy['preserve_colour'] = True
                copy['source'] = 'route'
                if ring:
                    copy.pop('route_m', None)
                inherited.append((leave, copy))
            if not inherited:
                continue
            if site is None:
                if not french(*arm.vertex):
                    continue
                lat, lon, _ = frame.enu_to_geodetic(*arm.vertex)
                ident = f'junction/{graph.ids[arm.part]}/{lon:.7f},{lat:.7f}/{arm.sense}'
                site = sites[arm.key] = Site({'id': ident}, arm, [], ring)
            site.outlets.extend(inherited)

    # Circles without their own catalogue entry can still use downstream
    # destinations, provided the real exit leads to the labelled continuation.
    labelled = _straight_labels(sites.values())
    seen_parts = {part for key in rings for part in key}
    for part, (spec, line, way, ring) in enumerate(graph.parts):
        if not ring or part in seen_parts or not spec.dir:
            continue
        start = line if spec.dir > 0 else line[::-1]
        if not any(_near_box(box, point, ADVANCE_REACH_M) for point in start):
            continue
        path, closed = _ring_path(graph, Arm(part, spec, start, way, spec.dir, True, True))
        parts = frozenset(arm.part for arm in path)
        seen_parts.update(parts)
        if closed:
            rings.setdefault(parts, (path, []))

    entries = {}
    if rings or possible:
        if town_entries is None:
            town_entries = destination_entries(frame, box)
        entries = _town_entries(frame, graph, town_entries)
    if possible and (entries or labelled):
        for key, legs in _decision_legs(graph, box):
            junctions.setdefault(key, (legs, []))

    for path, known in rings.values():
        legs = _ring_legs(graph, path)
        ways = {arm.way for arm in path}
        for plan in reviewed_stacks:
            if ways != set(plan['ring_ways']):
                continue
            at = _xy(frame, plan['at'])
            if not _near_box(box, at, 45.) or not french(*at, 0.):
                continue
            leave = _match((arm for arm in legs if _length(arm.vertex[:2] - at) <= 3.),
                           at, _xy(frame, plan['out']), plan['way'], True, exact=True)
            if leave is not None:
                known[:] = [(arm, panel) for arm, panel in known if arm.key != leave.key]
                known.extend((leave, dict(panel, source='reviewed', ref=plan['ref'], exit=plan['at'],
                                          survey_stack=plan['id'], stack_anchor=plan['stack_anchor']))
                             for panel in plan['panels'])
        named = {leave.key for leave, _ in known}
        for leave in legs:
            if leave.key in named or not leave.allows(True) or leave.spec.cls not in THROUGH:
                continue
            panel = _downstream_label(graph, leave, labelled) or _entry_label(graph, leave, entries)
            if panel is not None:
                lat, lon, _ = frame.enu_to_geodetic(*leave.vertex)
                known.append((leave, dict(panel, exit=[round(lon * 1.e7), round(lat * 1.e7)])))
        if known:
            complete(legs, known, ring=True)
        if route_tags:
            outlet_routes.update((arm.key, (arm, panel)) for arm, panel in
                                 _network_sites(frame, graph, legs, sites, box, french, route_tags))
    for approaches, known in junctions.values():
        complete(approaches, known, ring=False)
        if possible and (entries or labelled):
            _complete_local_destinations(frame, graph, approaches, sites, box, french, labelled, entries, route_tags or {})
        if route_tags:
            _network_sites(frame, graph, approaches, sites, box, french, route_tags, ring=False)
    for key in mini_arms & sites.keys():
        site = sites[key]
        site.ring = True
        # A mini-roundabout has a shared junction node in the live graph.
        # Identify each separately matched outlet on the diagram by its arm.
        site.outlets = [(arm, dict(panel, exit=arm.key)) for arm, panel in site.outlets]
        site.network = tuple((arm, dict(panel, exit=arm.key)) for arm, panel in site.network)
    if possible and (route_tags or entries or labelled or audit is not None):
        for key, legs in _decision_legs(graph, box, branches=LOCAL_DECISIONS, approaches=LOCAL_DECISIONS, public=True):
            if not key.intersection(mini_arms):
                _local_choices(frame, graph, legs, sites, french, labelled, entries, audit)
    if possible and any(sp.link and sp.cls == 'motorway' for sp, *_ in graph.parts):
        import frconnectorlabels
        frconnectorlabels.supplement(frame, graph, box, sites, labelled, entries, french, audit)
    return sites.values(), rings.values(), outlet_routes


def _same_outgoing_road(graph, first, second):
    """An outlet's geometry can have two nearly coincident mouth vertices."""
    if _length(first.vertex[:2] - second.vertex[:2]) > 1.8 or abs(first.vertex[2] - second.vertex[2]) > 1.15:
        return False
    if first.part == second.part:
        return first.sense == second.sense
    if (first.way is not None and first.way == second.way) or graph.ids[first.part] == graph.ids[second.part]:
        a = first.line[1, :2] - first.vertex[:2]
        b = second.line[1, :2] - second.vertex[:2]
        return float(dnp.dot(a, b)) > .90 * _length(a) * _length(b)
    return False


def _same_roundabout_incoming(graph, first, second, traces):
    """Compare two same-grade directed approaches along their incoming alignment."""
    a, b = first.approach, second.approach
    if first.ring_key != second.ring_key or abs(a.vertex[2] - b.vertex[2]) > 1.15:
        return False
    separation = _length(a.vertex[:2] - b.vertex[:2])
    if separation > 6. or not a.allows(False) or not b.allows(False):
        return False
    if a.part == b.part:
        return a.sense == b.sense
    same_way = (a.way is not None and a.way == b.way) or graph.ids[a.part] == graph.ids[b.part]
    lane_pair = (first.ring_key is not None and a.spec.oneway and b.spec.oneway
                 and a.spec.cls == b.spec.cls and a.spec.link == b.spec.link)
    # Two physical lanes may share a mouth, but don't conflate neighbouring full roads or a separate slip.
    tracks = (traces[a.key], traces[b.key])
    if lane_pair and not same_way:
        narrow = max(a.spec.width, b.spec.width) <= 5.
        tail_a, tail_b = a.line[-1], b.line[-1]
        common_tail = _length(tail_a[:2] - tail_b[:2]) < .6 and abs(tail_a[2] - tail_b[2]) < .65
        route_a, route_b = (graph.route_tags.get(graph.ids[arm.part], {}) for arm in (a, b))
        name_a, name_b = (_name(r.get('name') or '') for r in (route_a, route_b))
        refs_a, refs_b = (_route_refs(r.get('ref')) for r in (route_a, route_b))
        same_route = bool(set(refs_a).intersection(refs_b)) or bool(name_a and name_a == name_b)
        conflict = bool(refs_a and refs_b and not set(refs_a).intersection(refs_b))
        lane_pair = not conflict and (narrow or common_tail or same_route)
    if not lane_pair and separation > 2.75:
        return False
    limit = 4.65 if lane_pair else .75 if same_way else .45
    stations = np.array([5., 14., 20.]) if lane_pair else np.array([5., 14.])
    for line, other in (tracks, tracks[::-1]):
        if furniture._arclen(line)[-1] < stations[-1]:
            return False
        probes, travel = furniture._at(line, stations)
        along = furniture._project(other, probes[:, :2])
        feet, tangent = furniture._at(other, along)
        if (np.any(dnp.norm(probes[:, :2] - feet[:, :2], axis=1) > limit)
                or np.any(np.abs(probes[:, 2] - feet[:, 2]) > .65)
                or np.any((travel * tangent).sum(axis=1) < .95)):
            return False
    return True


def _one_diagram_per_approach(graph, sites):
    """Keep one face per physical approach and select its incoming track before tile ownership."""
    ordinary, diagrams = [], []
    for site in sites:
        (diagrams if site.ring or site.plan.get('junction') in ('roundabout', 'mini') else ordinary).append(site)
    ordered = sorted(diagrams, key=lambda site: (
        not site.plan.get('reviewed', False),
        min((_source_priority(panel) for _, panel in site.outlets), default=SOURCE_ORDER['network']),
        'at' not in site.plan, site.plan['id'],
    ))
    traces = {s.approach.key: _approach_line(graph, s.approach, 26.) for s in ordered}
    families = []
    for site in ordered:
        neighbours = [group for group in families if any(
            _same_roundabout_incoming(graph, site, other, traces) for other in group)]
        if not neighbours:
            families.append([site])
            continue
        target = neighbours[0]
        target.append(site)
        for other in neighbours[1:]:
            target.extend(other)
        families = [group for group in families if all(group is not other for other in neighbours[1:])]
    chosen = []
    priority = {id(site): i for i, site in enumerate(ordered)}
    for family in families:
        family.sort(key=lambda site: priority[id(site)])
        primary = family[0]
        if len(family) == 1 or primary.plan.get('reviewed'):
            chosen.append(primary)
            continue
        right = _right(_incoming_direction(primary.approach))

        def track_order(site):
            arm = site.approach
            path = _approach_line(graph, arm, 175., stop_at_junction=True,
                                  pass_minor_branches=True, paired_exits=site.paired_exits)
            length = furniture._arclen(path)[-1]
            point, _ = furniture._at(path, np.array([20.]))
            offset = float(dnp.dot(point[0, :2] - primary.approach.vertex[:2], right))
            nominal = _diagram_stations(arm, site.plan, 180.)
            full = bool(nominal and length >= nominal[0] + 9.)
            return not full, 0. if full else -length, -offset, graph.ids[arm.part], priority[id(site)]

        arm = min(family, key=track_order).approach
        chosen.append(replace(primary, approach=arm,
                              outlets=[outlet for site in family for outlet in site.outlets],
                              network=tuple(outlet for site in family for outlet in site.network),
                              unlabelled=tuple(sorted({turn for site in family for turn in site.unlabelled})),
                              paired_exits=tuple(dict.fromkeys(outlet for site in family for outlet in site.paired_exits))))
    return [*ordinary, *chosen]


def _preferred_exits(graph, known):
    # Each inferred place belongs to its strongest documented exit. A
    # surveyed destination can legitimately occur on more than one face.
    votes = {}
    for leave, panel in known:
        for name in panel['names']:
            by_exit = votes.setdefault(_name(name), {})
            strength, count, unnumbered = by_exit.get(leave.key, (len(SOURCE_ORDER), 0, True))
            by_exit[leave.key] = (min(strength, _source_priority(panel)), count - 1,
                                  unnumbered and not (panel.get('ref') or panel.get('routes')))
    preferred = {
        name: min(by_exit, key=lambda key: (*by_exit[key], str(graph.ids[key[0]]), key[1]))
        for name, by_exit in votes.items()
    }
    return preferred


def _ring_exclusions(graph, path, legs):
    """Apply each restriction to its directed approach and part of the circuit."""
    from frrestrictionevents import _bundle

    def way(arm):
        ends = graph.route_tags.get(graph.ids[arm.part], {}).get('endpoint_ways')
        return (ends[0 if arm.sense > 0 else 1] if ends else arm.way) or 0

    rules = _bundle()[0]
    banned = [(source, *(via if isinstance(via, list) else ()), to)
              for source in sorted({way(arm) for arm in (*legs, *path)})
              for _, _, to, via in rules.get(source, ())]
    if not banned:
        return set()
    rim = [(x, y, way(arm)) for arm in path for x, y in arm.line[:-1, :2]]
    mouths = [(*arm.vertex[:2], way(arm)) for arm in legs]
    return {(legs[i].key, legs[j].key) for i, j in fast._ef.ring_exclusions(rim, mouths, banned)}


def _shareable_outlets(graph, known):
    """Use the same destination assignment as the final exit stacks.

    A checked directed exit is evidence for the same *outgoing* road from
    another entry, never for its opposite or the approach's own U-turn.
    Strip distances, mount data and approach-specific lane indications.
    """
    preferred = _preferred_exits(graph, known)
    for leave, panel in known:
        if (panel['source'] != 'route' or panel.get('local') or panel.get('itinerary')
                or panel.get('centre') or panel.get('city_service') or panel.get('verified_outlet')
                or not (panel.get('checked_route') or panel.get('legacy_priority'))
                or not leave.way or leave.way != panel.get('way') or not leave.allows(True)):
            continue
        names = [name for name in panel['names'] if preferred[_name(name)] == leave.key]
        if names:
            shared = {key: panel[key] for key in ('colour', 'ref', 'routes', 'legacy_priority') if key in panel}
            yield leave, dict(shared, names=names, source='route', evidence='connected_exit',
                              exit=leave.key, live_destination=True)


def _roundabout_outlet_names(graph, path, outgoing, known, outlet_routes, route_tags):
    """A local fingerpost can identify the street at an otherwise unsigned exit."""
    if (len({(arm.part, arm.sense) for arm in outgoing}) < 3
            or not any(arm.spec.cls in RING_GUIDE_ROADS for arm in (*path, *outgoing))):
        return []
    covered = [arm for arm, panel in known if panel.get('names')]
    covered.extend(arm for arm, _ in outlet_routes.values())
    eligible = []
    for leave in outgoing:
        if leave.spec.link or any(_same_outgoing_road(graph, leave, arm) for arm in covered):
            continue
        # An unnamed splitter can end at a single named public road. Stop
        # at forks and reject private access or a change of direction.
        tags = route_tags.get(graph.ids[leave.part], {})
        name = (tags.get('roundabout_exit_name') or '').strip()
        if not name and leave.spec.oneway and furniture._arclen(leave.line)[-1] <= 90.:
            onward = _route_continuation(graph, leave)
            if len(onward) == 1 and not onward[0].spec.link and not onward[0].ring:
                tags = route_tags.get(graph.ids[onward[0].part], {})
                if not tags.get('roundabout_restricted'):
                    name = (tags.get('roundabout_exit_name') or '').strip()
        if (_name(name) in {'', 'avenue', 'route', 'rue', 'impasse', 'parking', 'giratoire', 'rondpoint', 'sortie'}
                or frrouterefs.labels(name, strict=True)):
            continue
        eligible.append((leave, {'names': [name], 'source': 'network', 'colour': 'white', 'local': True,
                                 'exit': leave.key, 'outlet_name': True}))
        covered.append(leave)
    return eligible


def _roundabout_approaches(frame, graph, rings, sites, box, french, route_tags, outlet_routes):
    """One advance board per live entry, using signed names before topology."""
    for path, known in rings:
        ring_key = frozenset(arm.part for arm in path)
        polygon = np.concatenate([part.line[:-1, :2] for part in path])
        centred = polygon - polygon.mean(axis=0)
        x, y = centred.T
        if np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) <= 0.:
            continue
        legs = [arm for arm in _ring_legs(graph, path)
                if not route_tags.get(graph.ids[arm.part], {}).get('roundabout_restricted')]
        outgoing = [arm for arm in legs if arm.allows(True)]
        if len(outgoing) < 2:
            continue
        excluded = _ring_exclusions(graph, path, legs)
        shared = list(_shareable_outlets(graph, known))
        fallback = _roundabout_outlet_names(graph, path, outgoing, known, outlet_routes, route_tags)
        known.extend(fallback)
        for arm in legs:
            if (not arm.allows(False) or not _near_box(box, arm.vertex, ADVANCE_REACH_M)
                    or not french(*arm.vertex)):
                continue
            site = sites.get(arm.key)
            if site is not None and site.plan.get('reviewed'):
                site.ring_key = ring_key
                continue
            travel = _incoming_direction(arm)
            turns = {leave.key: turn for leave in outgoing if leave.key != arm.key
                     and (arm.key, leave.key) not in excluded
                     if (turn := _turn(arm.vertex[:2], travel, leave, True)[0])}
            if site is not None and excluded:
                site.outlets[:] = [(leave, p) for leave, p in site.outlets if (arm.key, leave.key) not in excluded]
                site.network = tuple((leave, p) for leave, p in site.network if (arm.key, leave.key) not in excluded)
            names = [(leave, dict(panel, exit=leave.key, source='route', live_destination=True))
                     for leave, panel in known if leave.key in turns
                     and (panel.get('city_service') or panel.get('verified_outlet'))]
            labelled = {leave.key for leave, _ in names}
            if site is not None:
                labelled.update(leave.key for leave, panel in site.outlets if panel['names'])
            names.extend((leave, panel) for leave, panel in shared if leave.key in turns and leave.key not in labelled)
            diagram_turns = None
            if len(set(turns.values())) < 2:
                # On an oval or a skew approach, two distinct exits may
                # project to the same side from the entry point. Use the
                # exit bearings for geometry; keep confirmed turns intact.
                centre = polygon.mean(axis=0)
                named = {leave.key for leave, _ in names}
                if site is not None:
                    named.update(leave.key for leave, panel in site.outlets if panel['names'])
                bearings = {leave.key: _turn(centre, travel, leave, True) for leave in outgoing
                            if leave.key in turns and leave.key not in named}
                adjusted = {key: bearings[key][0] if key in bearings and bearings[key][0] else turn
                            for key, turn in turns.items()}
                if len(set(adjusted.values())) > len(set(turns.values())):
                    diagram_turns = {key: bearings[key] for key in bearings if adjusted[key] != turns[key]}
                    turns = adjusted
            if site is None and arm.spec.cls in RING_ROADS:
                if len(set(turns.values())) < 2 and not names:
                    continue
                lat, lon, _ = frame.enu_to_geodetic(*arm.vertex)
                ident = f'junction/{graph.ids[arm.part]}/{lon:.7f},{lat:.7f}/{arm.sense}'
                site = sites[arm.key] = Site({'id': ident, 'advance_only': True}, arm, [], True)
            if site is not None:
                site.ring_key = ring_key
                verified = {leave.key for leave, panel in names if panel.get('verified_outlet')}
                if verified:
                    site.outlets[:] = [(leave, panel) for leave, panel in site.outlets
                                       if leave.key not in verified or panel['source'] != 'route']
                site.outlets.extend(names)
                site.network += tuple((leave, panel) for leave, panel in fallback if leave.key in turns)
                site.unlabelled = tuple(sorted(set(turns.values())))
                named_arms = {leave.key for leave, panel in site.outlets if panel.get('names')}
                repeated = [(leave, dict(panel, terminal=leave, evidence='street'))
                            for leave, panel in site.network if leave.key not in named_arms
                            and (panel.get('outlet_name') or panel.get('network_class') in ('secondary', 'expressway'))]
                if len(repeated) >= 2:
                    _distinct_headings(repeated)
                    qualified = {leave.key: panel['names'] for leave, panel in repeated}
                    site.network = tuple((leave, dict(panel, names=qualified[leave.key], evidence='route_heading'))
                                         if leave.key in qualified and panel['names'] != qualified[leave.key]
                                         else (leave, panel) for leave, panel in site.network)
                site.diagram_turns = diagram_turns
                site.ring_choices = tuple((leave, turns[leave.key]) for leave in outgoing if leave.key in turns)
                if arm.spec.oneway:
                    site.paired_exits = tuple((leave.part, leave.sense) for leave in outgoing if leave.spec.oneway)


def _settlements(frame, box):
    x0, y0, x1, y1 = box
    margin = max(PLACE_REACH.values()) + ADVANCE_REACH_M
    lat, lon, _ = frame.enu_to_geodetic(
        np.array([x0 - margin, x0 - margin, x1 + margin, x1 + margin]),
        np.array([y0 - margin, y1 + margin, y0 - margin, y1 + margin]), np.zeros(4)
    )
    bounds = min(lon), min(lat), max(lon), max(lat)
    return [
        (
            _name(place['name']), PLACE_REACH[place['place']],
            np.asarray(frame.geodetic_to_enu(place['lat'], place['lon'], 0.0)[:2]),
        )
        for place in townsigns.bundled().nearby(bounds, places=True)
        if place.get('place') in PLACE_REACH
    ]


def _settlement(at, urban, places):
    # The built-up area plus a mapped place identifies the locality. Outside
    # that area only the immediate core qualifies, so rural approaches keep
    # their legitimate destinations, including villages of the same commune.
    close = [
        (distance, name)
        for name, reach, point in places
        if (distance := _length(at - point)) <= reach * (1.0 if urban else 0.23)
    ]
    return min(close, default=(0.0, ''))[1]


def _display(panel, urban, locality):
    names = ['Centre-ville'] if panel.get('centre') and urban else panel['names']
    distance = [frroadmesh.distance_label(m) for m in panel.get('distance', ())]
    if not distance and not urban and panel.get('route_distances'):
        distance = [frroadmesh.distance_label(m, estimated=True) if m else ''
                    for m in panel['route_distances']]
    if not distance and not urban and panel.get('route_m'):
        distance = [frroadmesh.distance_label(panel['route_m'], estimated=True)]
    labels, distances = [], []
    for i, name in enumerate(names):
        if panel['source'] == 'route' and (_name(name) in {'mairie', 'hoteldeville'}
                                           or _name(name) == locality and not panel.get('live_destination')):
            continue
        labels.append(name)
        distances.append(distance[i] if i < len(distance) else '')
    return dict(panel, names=labels, display_distance=distances,
                tourist_symbols=dict(zip(panel['names'], panel.get('tourist_kinds', ()))),
                local=panel.get('local', False) or names == ['Centre-ville'])


def _tourist_rows(panel):
    """A destination stack can sign a landmark independently of its town names."""
    from frdestinations import tourist_kind

    if panel.get('preserve_colour'):
        yield panel
        return

    names, distances = [], []
    tourist = []
    for name, distance in zip(panel['names'], panel['display_distance']):
        colour = (panel.get('colours_by_name') or {}).get(name)
        symbol = (panel.get('tourist_symbols', {}).get(name) or (panel.get('symbols_by_name') or {}).get(name)
                  or panel.get('symbol'))
        kind = (tourist_kind(name, colour=colour or panel.get('colour'), symbol=symbol)
                if panel['source'] != 'network' and colour in (None, 'brown') else None)
        if kind:
            tourist.append(dict(panel, names=[name], display_distance=[distance],
                                colour='brown', symbol=kind, local=True))
        else:
            names.append(name)
            distances.append(distance)
    if names:
        yield dict(panel, names=names, display_distance=distances)
    yield from tourist


def _rural_routes(panels, expanded):
    """Keep the mapped destination stack and add each meaningful route once."""
    known = {(panel['turn'], _name(name)) for panel in panels for name in panel['names']}
    for panel in expanded:
        if panel['source'] != 'network':
            continue
        names = [name for name in panel['names'] if (panel['turn'], _name(name)) not in known]
        if names:
            known.update((panel['turn'], _name(name)) for name in names)
            yield dict(panel, names=names)


def _rural_outlets(graph, outlets, tags):
    """Bind a route cartouche to the catalogue movement or its exact outgoing road."""
    # The interchange planner owns slip ramps and grade separations.
    yield from _attach_routes(graph, ((leave, panel) for leave, panel in outlets if not leave.spec.link), tags)


def _attach_routes(graph, outlets, tags):
    """Keep mapped references first, then use the exact outgoing way's route membership."""
    for leave, panel in outlets:
        if panel.get('itinerary'):
            yield leave, panel
            continue
        explicit = tuple(dict.fromkeys(ref for key in ('routes', 'cartouche', 'ref')
                                       for ref in frrouterefs.labels(panel.get(key))))
        way_tags = tags.get(graph.ids[leave.part], {})
        directed = (frrouterefs.labels(way_tags.get('destination_refs_by_dir', {}).get(leave.sense, ()))
                    if leave.spec.link and leave.spec.oneway else ())
        refs = tuple(dict.fromkeys((*(explicit or frrouterefs.labels(way_tags.get('ref'))), *directed)))
        yield leave, dict(panel, routes=refs, cartouche='; '.join(refs))


def _destination_colours(panels):
    """Preserve mapped colour registers and fill uncoloured green-pole names."""
    from frdestinations import is_green

    for panel in panels:
        paint = panel.get('colour')
        exact = panel.get('colours_by_name') or {}
        use_default = ((not paint or paint == 'white' and panel['source'] == 'route')
                       and not panel.get('local') and not panel.get('preserve_colour')
                       and panel['source'] not in ('network', 'reviewed'))
        if not exact and not use_default:
            yield panel
            continue
        groups = {}
        for name, distance in zip(panel['names'], panel['display_distance']):
            colour = exact.get(name)
            if not colour:
                colour = ('green' if is_green(name) else 'white') if use_default else paint or 'white'
            refs = frrouterefs.labels(name, strict=True) if name in exact and colour == 'blue' else ()
            motorway = bool(refs and all(ref.startswith('A ') for ref in refs))
            groups.setdefault((colour, motorway), []).append((name, distance))
        for (colour, motorway), matched in groups.items():
            names, distances = zip(*matched)
            yield dict(panel, names=names, display_distance=distances, colour=colour,
                       **({'symbol': 'motorway'} if motorway else {}))


def _rural_choice(site, urban, graph, route_tags):
    """Only ordinary major-road decisions with an eligible, directed outlet."""
    junction = site.plan.get('junction')
    ordinary = junction == 'intersection' or junction is None and any(p.get('live_destination') for _, p in site.outlets)
    return ((not urban or site.plan.get('reviewed')) and not site.ring and ordinary
            and site.approach.spec.cls in MAJOR_JUNCTION_ROADS and not site.approach.spec.link
            and not route_tags.get(graph.ids[site.approach.part], {}).get('expressway')
            and any(not leave.spec.link for leave, _ in site.outlets))


def _incoming_direction(approach):
    incoming, _ = furniture._at(approach.line, np.array([12.0]))
    return approach.vertex[:2] - incoming[0, :2]


def _turn(at, travel, leave, roundabout):
    distance = 25.0 if roundabout else 12.0
    sample, _ = furniture._at(leave.line, np.array([distance]))
    direction = sample[0, :2] - (at if roundabout else leave.vertex[:2])
    angle = math.degrees(dmath.atan2(signplacement.cross(travel, direction), float(dnp.matmul(travel, direction))))
    if abs(angle) > 143.0:
        return None, angle
    return ('left' if angle > 33.0 else 'right' if angle < -33.0 else 'straight'), angle


def _panels(at, approach, outlets, urban, locality, diagram_turns=None):
    travel = _incoming_direction(approach)
    result = []
    seen = set()
    signed_names = {_name(name) for _, panel in outlets if panel['source'] not in ('route', 'network')
                    for name in panel['names']}
    inferred_names = set()
    for leave, panel in sorted(_prefer_current(outlets), key=lambda row: _source_priority(row[1])):
        if approach.key == leave.key:
            continue
        turn, angle = _turn(at, travel, leave, 'exit' in panel)
        turn = panel.get('guide_turn', turn)
        if panel['source'] == 'network' and diagram_turns and leave.key in diagram_turns:
            turn, angle = diagram_turns[leave.key]
        if panel['source'] == 'reviewed':
            turn = panel.get('survey_turn', turn)
        if turn is None:
            continue
        panel = _display(panel, urban, locality)
        if 'exit' in panel:
            panel['exit'] = leave.key
        labels, distances = [], []
        for name, distance in zip(panel['names'], panel['display_distance']):
            normal = _name(name)
            key = leave.key, normal
            # Keep a matching network label as placement evidence. The face
            # layout prints the shared legend only once.
            if (key not in seen or panel['source'] == 'network') and (
                    panel['source'] != 'route' or normal not in signed_names | inferred_names):
                seen.add(key)
                if panel['source'] == 'route':
                    inferred_names.add(normal)
                labels.append(name)
                distances.append(distance)
        if labels:
            result.extend(_tourist_rows(dict(panel, names=labels, turn=turn, angle=angle, display_distance=distances)))
    return result


def barrier_context(rows):
    """A small envelope around each rendered steel, concrete or cable module."""
    import euguardrails

    a, b = euguardrails._rail_segments(rows)
    rings = []
    for start, end in zip(a, b):
        axis = end - start
        length = _length(axis)
        if length > 0.05:
            normal = _right(axis) * (0.36 / length)
            rings.append([start + normal, end + normal, end - normal, start - normal])
    return signplacement.Context(rings)


@dataclass
class Clearance:
    box: tuple
    french: object
    pavement: signplacement.Context
    obstacles: signplacement.Context
    rails: signplacement.Context
    occupied: list
    _occupied_xy: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _occupied_radii: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    def _blocked(self, q, share):
        if not self.occupied:
            return False
        # Placers append to this tile's list. Repack only after a new sign
        # fits, then check exact distances only for nearby posts.
        if self._occupied_xy is None or len(self._occupied_xy) != len(self.occupied):
            points, radii, _ = zip(*self.occupied)
            self._occupied_xy = np.asarray(points, dtype=float)
            self._occupied_radii = np.asarray(radii, dtype=float)
        delta = q - self._occupied_xy
        close = np.flatnonzero(np.all(np.abs(delta) < self._occupied_radii[:, None], axis=1))
        return any((share is None or self.occupied[i][2] != share)
                   and _length(delta[i]) < self._occupied_radii[i] for i in close)

    def face(self, q, z, facing, width, eyes, share=None):
        if not geotiles.box_owns(self.box, *q) or not self.french(*q, z):
            return False
        if self._blocked(q, share):
            return False
        a, _, b = signplacement.span(q, facing, width)
        return (self.pavement.visible(a, b, .38) and self.rails.visible(a, b, .42)
                and self.obstacles.post(q, facing, width, eyes))


def _diagram_stations(arm, plan, length):
    # A surveyed mount takes precedence. The nominal station is also the
    # owner even when a second shoulder trial clears the first obstacle.
    if plan.get('reviewed') or plan.get('junction') == 'mini':
        return (ROUNDABOUT_ADVANCE_M,)
    speed = getattr(arm.spec, 'kmh', None) or (50. if getattr(arm.spec, 'urban', False) else 60.)
    return fast._ef.diagram_stations(speed, length - 9.)


def _position(
    frame,
    plan,
    approach,
    line,
    width,
    clearance,
    advance=False,
    mounts=(),
    across=False,
    advance_hosts=None,
    owner_width=None,
    roundabout=False,
):
    length = furniture._arclen(line)[-1]
    if across and (mount_distance := plan.get('across_mount_m')):
        return _across(approach, line, width, clearance, owner_distance=mount_distance)
    if length < 15.0:
        if across and geotiles.box_owns(clearance.box, *approach.vertex[:2]):
            return _across(approach, line, width, clearance)
        return None
    half = approach.spec.width / 2
    candidates = []
    fixed_key = 'advance_site' if advance else 'site'
    if fixed_key in plan:
        site = _xy(frame, plan[fixed_key])
        station = furniture._project(line, site[None])[0]
        maximum = REVIEWED_REACH_M if advance else 38.0
        target = ROUNDABOUT_ADVANCE_M if roundabout else station
        if abs(station - target) < .5 and 2.0 <= target <= min(maximum, length - 9.0):
            points, outward = furniture._at(line, np.array([station, target]))
            offset = float(dnp.matmul(site - points[0, :2], _right(-outward[0])))
            if half <= offset <= half + 9.0:
                if roundabout:
                    site = points[1, :2] + _right(-outward[1]) * offset
                candidates.append((target, site, None))
    if roundabout:
        stations = _diagram_stations(approach, plan, length)
    else:
        stations = ADVANCE_STATIONS if advance else LOCAL_STATIONS
    if advance and not roundabout and 'advance_anchor' in plan:
        distance = float(furniture._project(line, _xy(frame, plan['advance_anchor'])[None])[0])
        if not 15.0 <= distance <= REVIEWED_REACH_M:
            return None
        stations = tuple(distance + offset for offset in (0., 5., -5., 10., -10., 16., 20., 26.))
    elif advance and not roundabout and (distance := plan.get('advance_m')):
        stations = (distance, distance - 10., distance + 10., distance - 20., distance + 20., *stations)
    if advance and plan.get('connector'):
        stations = (*stations, 60., 55., 125., 115., 110.)
    stations = [s for s in stations if 0.0 < s <= length - 9.0]
    if candidates:
        nominal = candidates[0][1]
    elif stations:
        p, outward = furniture._at(line, np.array(stations[:1]))
        nominal = p[0, :2] + _right(-outward[0]) * (half + (owner_width or width) / 2 + 0.65)
    else:
        return None
    # The nominal position chooses one owner before obstacle avoidance, even
    # if the sign sits in the tile upstream of the junction.
    if not geotiles.box_owns(clearance.box, *nominal):
        return None
    if not candidates:
        for index, row in mounts:
            point = np.asarray(row[1:3])
            station = furniture._project(line, point[None])[0]
            if 3.0 <= station <= min(18.0, length - 9.0):
                candidates.append((station, point, (index, row)))
    candidates.extend((s, None, None) for s in stations)
    # Sample the approach once for all alternatives. Retrying a station then
    # reuses the same calibrated lane and sightline geometry.
    offsets = [s for station, _, _ in candidates for s in (station, station + 10., min(length, station + 22.))]
    sampled, travel = furniture._at(line, np.asarray(offsets))
    for (station, fixed, mount), points, tangents in zip(
            candidates, sampled.reshape(-1, 3, sampled.shape[-1]), travel.reshape(-1, 3, 2)):
        into = -tangents[0]
        right = _right(into)
        eyes = [
            p[:2] + _right(-d) * min(1.35, half * 0.40) for p, d in zip(points[1:], tangents[1:])
        ]
        c = points[0, :2]
        if plan.get('avoid_decks') and any(_near_host(c, deck, tolerance=2.) for deck in plan['avoid_decks']):
            continue
        if advance_hosts is not None and not any(_near_host(c, host) for host in advance_hosts):
            continue
        index = None
        if mount is not None:
            index, row = mount
            yaw = math.radians(row[4])
            axis = np.array([-dmath.sin(yaw), dmath.cos(yaw)])
            offset = float(dnp.matmul(fixed - c, right))
            if not (half + .20 <= offset <= half + 3.8 and float(dnp.matmul(axis, into)) >= .91
                    and abs(row[3] - points[0, 2]) < 1.0):
                continue
            spots = [fixed + .016 * axis]
        elif fixed is not None:
            spots = [fixed]
        else:
            setbacks = (width / 2 + .65, .65, 1.05, width / 2 + 1.35, width / 2 + 2.3, width / 2 + 3.2)
            if advance and plan.get('reviewed'):
                setbacks += (width / 2 + 4.5, width / 2 + 5.8)
            spots = [c + right * (half + setback) for setback in setbacks]
            if roundabout and approach.spec.oneway:
                # A divided approach may have room only on the median side.
                spots.extend(c - right * (half + setback) for setback in setbacks)
        for q in spots:
            if any(float(dnp.matmul(q - eye, into)) < 0.62 * _length(q - eye) for eye in eyes):
                continue
            facing = q - (eyes[0] + eyes[1]) / 2
            facing /= _length(facing)
            if not clearance.face(q, points[0, 2], facing, width, eyes, share=index):
                continue
            z = clearance.obstacles.z(q, points[0, 2]) if mount is None else row[3]
            if (roundabout or plan.get('connector')) and not plan.get('reviewed') and (
                    not np.isfinite(z) or abs(z - points[0, 2]) > 2.):
                continue  # An exposed verge must be at the driver's level, not beneath a deck.
            top = None if mount is None else row[6] * row[5]
            return np.r_[q, z], facing, fixed is not None and mount is None, station, top
    return _across(approach, line, width, clearance) if across else None


def _near_host(point, line, tolerance=.6):
    station = furniture._project(line, point[None])
    nearest, _ = furniture._at(line, station)
    return _length(nearest[0, :2] - point) < tolerance


def _across(approach, line, width, clearance, owner_distance=None):
    """A stem of a T can face its drivers across the priority road."""
    length = furniture._arclen(line)[-1]
    if length < 8.0:
        return None
    points, outward = furniture._at(line, np.array([0., min(length * .55, 11.), min(length, 23.)]))
    into = -outward[0]
    if owner_distance is not None and not geotiles.box_owns(clearance.box, *(points[0, :2]+into*owner_distance)):
        return None
    right = _right(into)
    eyes = [p[:2] + _right(-d) * min(1.35, approach.spec.width * .20)
            for p, d in zip(points[1:], outward[1:])]
    for setback in (8., 11., 15., 19.):
        for lateral in (0., 2.5, -2.5, 4.5, -4.5):
            q = points[0, :2] + into * setback + right * lateral
            facing = q - (eyes[0] + eyes[1]) / 2
            facing /= _length(facing)
            if clearance.face(q, points[0, 2], facing, width, eyes):
                z = clearance.obstacles.z(q, points[0, 2])
                if abs(z - points[0, 2]) < 1.35:
                    return np.r_[q, z], facing, False, -setback, None
    return None


def _urban(frame, point, spec, urban_fn):
    if spec.urban:
        return True
    if urban_fn is None:
        return False
    lat, lon, _ = frame.enu_to_geodetic(*point)
    return bool(np.asarray(urban_fn(np.array([lat]), np.array([lon]))).ravel()[0])


def _direction_record(ident, kind, layout, position, surveyed=False, support=None):
    return {
        'id': ident, 'kind': kind, 'pos': position.tolist(), 'route': layout[1],
        'name': ' / '.join(', '.join(row[1]) for row in layout[0]),
        'source': layout[0][0][0]['source'], 'surveyed_position': surveyed,
        **({'support': support} if support else {}),
        'panels': [
            {
                'names': names, 'turn': panel['turn'], 'source': panel['source'],
                **({'colour': colour} if (colour := frroadmesh._local_colour(panel, names[0])) != 'white' else {}),
                **({'symbol': symbol} if (symbol := frroadmesh._direction_symbol(panel, names[0])) else {}),
                **({'itinerary': True} if panel.get('itinerary') else {}),
                **({'lanes': panel['guide_lanes']} if panel.get('guide_lanes') else {}),
                **({'evidence': panel['evidence']} if panel.get('evidence') else {}),
                **({'route': panel['cartouche']} if panel.get('cartouche') else {}),
                **({'routes': list(panel['routes'])} if len(panel.get('routes') or ()) > 1 else {}),
                **({'distance_km': distances} if any(distances) else {}),
            }
            for panel, names, _, _, _, distances, _ in layout[0]
        ],
    }


def _exit_position(graph, leave, width, clearance, anchor=None, preferred=None, owner_width=None, *, search=None):
    """Face cars approaching this exit along the actual circulating lane."""
    vertex = leave.vertex
    incoming = [
        arm for arm in graph.arms(vertex[:2], 1.8)
        if arm.ring and arm.allows(False) and _connected(leave, arm)
    ]
    if incoming:
        arm = min(incoming, key=lambda a: _length(a.vertex[:2] - vertex[:2]))
        flow = _approach_line(graph, arm, reach=24.)
        ring_width = arm.spec.width
    elif leave.key in graph.trimmed_mouths:
        flow, ring_width = graph.trimmed_mouths[leave.key]
    else:
        return None
    length = furniture._arclen(flow)[-1]
    if length < 4.:
        return None
    points, tangents = furniture._at(flow, np.array([min(5., .42 * length), min(12., .85 * length)]))
    eyes = [p[:2] + _right(-d) * min(1.2, ring_width * .20) for p, d in zip(points, tangents)]
    into = -tangents[0]
    if anchor is not None:
        if not geotiles.box_owns(clearance.box, *anchor):
            return None
        facing = anchor - (eyes[0] + eyes[1]) / 2
        if _length(facing) > 1. and float(dnp.matmul(anchor - eyes[0], into)) > 0.:
            facing /= _length(facing)
            _, outward = furniture._at(leave.line, np.array([5.]))
            pointing = float(dnp.matmul(_right(facing), outward[0]))
            if pointing > .23 and clearance.face(anchor, vertex[2], facing, width, eyes):
                z = clearance.obstacles.z(anchor, vertex[2])
                if abs(z - vertex[2]) <= 1.35:
                    return np.r_[anchor, z], facing, 'right'
    end = furniture._arclen(leave.line)[-1]
    stations = (6., 10., 3., 15., 21.)
    if search == 'expanded':
        stations += (24., 27., 32.)
    elif search == 'compact':
        stations += (2.5, 2., 1.7, 4., 5., 7., 8.)
    stations = list(dict.fromkeys(min(s, end - .4) for s in stations))
    if stations[0] < 1.7:
        return None
    points, tangents = furniture._at(leave.line, np.asarray(stations))
    half = leave.spec.width / 2
    nominal = points[0, :2] + _right(tangents[0]) * (half + (owner_width or width) / 2 + .55)
    if not geotiles.box_owns(clearance.box, *nominal):
        return None
    setbacks = (width / 2 + .55, .63, 1., width / 2 + 1.15, width / 2 + 2., width / 2 + 3.)
    if search == 'expanded':
        setbacks += (width / 2 + 4.2, width / 2 + 5.3, 8.)
    elif search == 'compact':
        setbacks += (2.35, 2.75, 3.25, 3.5, 3.75)
    for p, outward in zip(points, tangents):
        right = _right(outward)
        for side in (1., -1.):
            for setback in setbacks:
                q = p[:2] + side * right * (half + setback)
                if float(dnp.matmul(q - eyes[0], into)) < 0:
                    continue
                facing = q - (eyes[0] + eyes[1]) / 2
                facing /= _length(facing)
                points_to = float(dnp.matmul(_right(facing), outward))
                turn = 'right' if points_to > 0. else 'left'
                if (abs(points_to) < .23 or (anchor is not None and points_to < 0.)
                        or (preferred is not None and turn != preferred)
                        or not clearance.face(q, p[2], facing, width, eyes)):
                    continue
                z = clearance.obstacles.z(q, p[2])
                if abs(z - p[2]) <= 1.35:
                    return np.r_[q, z], facing, turn
    return None


def _exit_boards(frame, graph, rings, places, urban_fn, mesh, clearance, route_tags, outlet_routes):
    from frroundaboutservices import MAX_SERVICES_PER_EXIT

    exits = {}
    for _, known in rings:
        known = _prefer_current(list(_attach_routes(graph, known, route_tags)))
        preferred = _preferred_exits(graph, known)
        for leave, panel in known:
            if not _near_box(clearance.box, leave.vertex, 30.):
                continue
            if panel['source'] == 'route':
                indices = [i for i, name in enumerate(panel['names']) if preferred[_name(name)] == leave.key]
                if not indices:
                    continue
                panel = dict(panel, names=[panel['names'][i] for i in indices])
                if 'distance' in panel:
                    panel['distance'] = [panel['distance'][i] for i in indices if i < len(panel['distance'])]
                if 'route_distances' in panel:
                    panel['route_distances'] = [panel['route_distances'][i] for i in indices]
                if 'tourist_kinds' in panel:
                    panel['tourist_kinds'] = [panel['tourist_kinds'][i] for i in indices if i < len(panel['tourist_kinds'])]
                if 0 not in indices:
                    panel.pop('route_m', None)
            exits.setdefault(leave.key, (leave, []))[1].append(panel)
    # Exact outgoing roads can have a position arrow without a place-name
    # legend. Keep the mapped and reviewed destination stacks first.
    for key, (leave, route) in outlet_routes.items():
        if route.get('network_class') and _near_box(clearance.box, leave.vertex, 30.):
            exits.setdefault(key, (leave, []))
    result = []
    for leave, choices in sorted(exits.values(), key=lambda row: (
            not any(panel.get('survey_stack') for panel in row[1]),
            min((_source_priority(panel) for panel in row[1]), default=SOURCE_ORDER['network']),
            bool(row[1]) and all(panel.get('outlet_name') for panel in row[1]))):
        urban = _urban(frame, leave.vertex, leave.spec, urban_fn)
        locality = _settlement(leave.vertex[:2], urban, places)
        seen = set()
        panels = []
        scenic = []
        reviewed = next((p for p in choices if 'survey_stack' in p), None)
        survey = reviewed['survey_stack'] if reviewed else None
        anchor = _xy(frame, reviewed['stack_anchor']) if reviewed and 'stack_anchor' in reviewed else None
        preferred = reviewed.get('preferred_turn') if reviewed else None
        documented = any(p['source'] in ('reviewed', 'relation', 'road') for p in choices)
        for panel in sorted(choices, key=lambda p: (not p.get('itinerary'), _source_priority(p),
                                                    p.get('local', False))):
            colours = _destination_colours(_tourist_rows(_display(panel, urban, locality)))
            for row in colours:
                confirmed = survey or row['source'] in ('reviewed', 'relation', 'road')
                limit = 5 if confirmed else MAX_SERVICES_PER_EXIT if row.get('city_service') else 2
                slots, limit = (scenic, 1) if row.get('colour') == 'brown' else (panels, limit)
                if len(slots) >= limit:
                    continue
                labels = [(name, distance) for name, distance in zip(row['names'], row['display_distance'])
                          if _name(name) not in seen]
                if labels:
                    names, distances = zip(*labels)
                    slots.append(dict(row, names=names, display_distance=distances, turn='right'))
                    seen.update(map(_name, names))
        routes = []
        if not survey and leave.key in outlet_routes:
            route = outlet_routes[leave.key][1]
            if route.get('network_class') or (not urban and panels):
                routes = list(_rural_routes(panels, [dict(route, turn='right')]))
        choices = [[*panels, *routes, *scenic]]
        if routes:
            choices.append([*panels, *scenic])
        if scenic and not survey:
            choices.append(panels)
        if not survey and len(panels) > 2 and (documented or any(p.get('city_service') for p in panels)):
            choices.extend([panels[:2]+scenic, panels[:2]] if scenic else [panels[:2]])
        max_base = 5 if survey or documented else None
        hit = None
        # Adding a route panel must keep the named board's tile owner.
        owner_width = frroadmesh.local_layout([*panels, *scenic], max_base=max_base)[2] if routes and panels else None
        styles = (None,)
        if urban and not survey:
            styles += ('compact', 'expanded') if documented else ('compact',)
        for candidate in choices:
            for search in styles:
                fitted = [dict(panel, compact=True) for panel in candidate] if search == 'compact' else candidate
                layout = frroadmesh.local_layout(fitted, max_base=max_base)
                if not layout[0]:
                    break
                owner_width = owner_width or layout[2]
                hit = _exit_position(graph, leave, layout[2], clearance, anchor, preferred, owner_width, search=search)
                if hit is not None:
                    candidate = fitted
                    break
            if hit is not None:
                break
        if hit is None:
            continue
        p, facing, turn = hit
        layout = frroadmesh.local_layout([dict(panel, turn=turn) for panel in candidate], max_base=max_base)
        if mesh.excluded(p, layout[2]):
            continue
        frroadmesh.local_direction(mesh, p, facing, layout)
        clearance.occupied.append((p[:2], max(3.8, layout[2] / 2 + 1.8), None))
        lat, lon, _ = frame.enu_to_geodetic(*leave.vertex)
        ident = survey or f'exit/{graph.ids[leave.part]}/{lon:.7f},{lat:.7f}/{leave.sense}'
        result.append(_direction_record(ident, 'direction-exit', layout, p, surveyed=anchor is not None))
    return result


def _sign_islands(graph, rings, roads, box, layered_islands):
    """Closed rings with a solved stacked island or outside the ordinary island size limit."""
    import frroundabouts
    import islands

    layered = {frozenset(island['inner']): island for island in layered_islands}
    for path, known in rings:
        key = frozenset(graph.ids[arm.part] for arm in path)
        if key in layered:
            island = layered[key]
            if frroundabouts.has_island_in_tile([island], box):
                yield path, island
            continue
        poly = np.concatenate([arm.line[:-1, :2] for arm in path])
        area = islands._area(poly)
        if abs(area) <= islands.MAX_AREA_M2:
            continue
        island = dict(round=True, ring=None, poly=poly, large_sign_island=True,
                      inner={graph.ids[arm.part]: arm.sense for arm in path})
        if not frroundabouts.has_island_in_tile([island], box):
            continue
        if not any(panel['source'] == 'reviewed' for _, panel in known):
            if not islands.MAX_AREA_M2 < area <= LARGE_RING_MAX_AREA_M2:
                continue
            first, last = path[0].vertex, path[-1].line[-1]
            if len(island['inner']) != len(path) or _length(first[:2]-last[:2]) > 1.8 or abs(first[2]-last[2]) > 1.15:
                continue
            low, high = poly.min(0), poly.max(0)
            if any(fid not in island['inner'] and np.all(line[:, :2].min(0) <= high)
                   and np.all(line[:, :2].max(0) >= low) and islands._crosses(poly, line)
                   for fid, _, line, _ in roads):
                continue
        yield path, island


def _sign_island_arrows(graph, rings, roads, mesh, clearance, decks, pavement_rings, covered_routes):
    """Face incoming drivers from a clear island position on the same grade."""
    import frroundabouts

    result = []
    for path, island in rings:
        layered = island.get('layered')
        entries = [(graph.ids[arm.part], arm.spec, arm.line, 0.) for arm in _ring_legs(graph, path)
                   if arm.end and arm.allows(False)]
        arrows = frroundabouts.placements(entries, [island], roads, clearance.box,
                                          occupied=[p for p, _, _ in clearance.occupied],
                                          obstacles=clearance.obstacles, decks=[*decks, *covered_routes] if layered else decks,
                                          pavement_rings=pavement_rings)
        nearby = [(arm.line[:, :2].min(0), arm.line[:, :2].max(0), arm.line) for arm in path]
        for point, travel in arrows:
            lines = [line for lo, hi, line in nearby if np.all(lo-19. <= point) and np.all(point <= hi+19.)]
            if not lines:
                continue
            at = [furniture._at(line, furniture._project(line, point[None, :]))[0][0] for line in lines]
            reference = min(at, key=lambda p: _length(p[:2]-point))[2]
            z = clearance.obstacles.z(point, reference)
            if (not np.isfinite(z) or abs(z-reference) > (2. if layered else 3.) or not clearance.french(*point, z)
                    or layered and not clearance.rails.clear(point, .55)):
                continue
            position = (*map(float, point), float(z))
            mesh.roundabout_arrow(position, travel)
            clearance.occupied.append((point, 1.5, None))
            result.append(dict(kind='fr_roundabout_right', xy=point.tolist(), pos=position, into=travel.tolist()))
    return result


def add(
    frame,
    roads,
    box,
    french,
    mesh,
    way_ids=None,
    ground=None,
    obstacles=None,
    decks=(),
    guardrails=(),
    roundabouts=(),
    props=(),
    records=(),
    urban_fn=None,
    data=None,
    context_roads=(),
    pavement_rings=(),
    reviewed_bridges=(),
    connector_bridges=(),
    route_tags=None,
    town_entries=None,
    city_service_sources=None,
    layered_islands=(),
    covered_routes=(),
    diagnostics=None,
):
    if not roads or not any(sp.cls in RING_ROADS and sp.kind == 'paved' for _, sp, _, _ in roads):
        return []
    data = nearby(frame, box) if data is None else data
    if not data and not route_tags and diagnostics is None:
        # A tile without signed plans or rings can only produce a board
        # from a verified town entry. Avoid building the road graph when
        # the caller has already checked the catalogue and found none.
        if town_entries is not None and not town_entries and not roundabouts:
            return []
    possible = fallback_context(roads, box, french)
    if not data and not route_tags and not possible:
        if not roundabouts or not any(fid in roundabouts and french(*line[len(line)//2])
                                     for fid, _, line, _ in (*roads, *context_roads) if len(line)):
            return []
    way_ids = way_ids or {}
    ground_roads = [*roads, *context_roads]
    route_tags = route_tags or {}
    graph = RoadGraph([*ground_roads, *connector_bridges], way_ids, roundabouts, route_tags)
    audit = {} if diagnostics is not None else None
    found, rings, outlet_routes = _sites(frame, graph, data, box, french, route_tags,
                                         possible=possible, town_entries=town_entries, audit=audit)
    sites = {site.approach.key: site for site in found}
    import frroundaboutservices

    rings = frroundaboutservices.supplement(
        frame, graph, rings, box, french, lambda arm: _urban(frame, arm.vertex, arm.spec, urban_fn),
        city_service_sources)
    _roundabout_approaches(frame, graph, rings, sites, box, french, route_tags, outlet_routes)
    sign_islands = list(_sign_islands(graph, rings, ground_roads, box, layered_islands))
    if audit is not None:
        for site in sites.values():
            arm = site.approach
            if arm.key in audit:
                audit[arm.key]['reason'] = 'placement_or_owner'
                continue
            if not site.ring and all(p.get('legacy_priority') for _, p in site.outlets):
                connected = [a for a in _junction_arms(graph, arm) if _public(graph, a)]
                if len(_outbound_turns(arm, connected)) < 2:
                    continue  # A route confirmation on a simple continuation isn't a decision.
            incoming = _road_details(graph, arm)
            incoming['dir'] = -arm.sense
            branches = []
            for leave, panel in (*site.outlets, *site.network):
                turn, _ = _turn(arm.vertex[:2], _incoming_direction(arm), leave, site.ring)
                details = _road_details(graph, leave)
                details.update(turn=panel.get('guide_turn', panel.get('survey_turn', turn)), names=panel['names'],
                               source=panel.get('evidence', panel['source']), lanes=[])
                if panel.get('via'):
                    details['via'] = panel['via']
                branches.append(details)
            # Count a physical choice even when no register made it
            # through the catalogue, route or public-street fallback.
            if site.ring_choices:
                reached = {leave.key for leave, panel in (*site.outlets, *site.network) if panel['names']}
                for leave, turn in site.ring_choices:
                    if leave.key not in reached:
                        details = _road_details(graph, leave)
                        details.update(turn=turn, names=[], source='unknown', lanes=[],
                                       attempted=['signed', 'connected_exit', 'route', 'public_way'])
                        branches.append(details)
            audit[arm.key] = dict(id=site.plan['id'], at=arm.vertex.tolist(), incoming=incoming,
                                  junction='roundabout' if site.ring else 'channelized' if site.plan.get('channelized') else 'intersection', branches=branches,
                                  status='rejected', reason='placement_or_owner', emitted=[])
        diagnostics.extend(audit.values())
    if not sites and not sign_islands and not outlet_routes and not any(known for _, known in rings):
        return []
    pavement = signplacement.pavement(
        [(sp.width / 2, line) for _, sp, line, _ in roads] + [(half, line) for line, half in decks],
        rings=pavement_rings,
    )
    obstacles = obstacles if obstacles is not None else signplacement.Context(ground=ground)
    rails = barrier_context(guardrails)
    occupied = [(np.asarray(r[1:3]), 1.25, i) for i, r in enumerate(props) if isinstance(r[0], str)]
    occupied.extend((np.asarray(record['pos'][:2]), 2.5, None) for record in records if 'pos' in record)
    mounts = [(i, r) for i, r in enumerate(props) if r[0] == 'fr_giveway_m9c']
    clearance = Clearance(box, french, pavement, obstacles, rails, occupied)
    places = _settlements(frame, box) if sites or any(known for _, known in rings) else ()
    result = _exit_boards(frame, graph, rings, places, urban_fn, mesh, clearance, route_tags, outlet_routes)
    result.extend(_sign_island_arrows(graph, sign_islands, ground_roads, mesh, clearance, decks,
                                     pavement_rings, covered_routes))
    candidates = []
    for site in _one_diagram_per_approach(graph, sites.values()):
        at = site.approach.vertex
        urban = _urban(frame, at, site.approach.spec, urban_fn)
        locality = _settlement(at[:2], urban, places)
        rural = site.plan.get('connector') or site.lead_in is not None or _rural_choice(site, urban, graph, route_tags)
        if site.plan.get('guided'):
            outlets = list(_attach_routes(graph, site.outlets, route_tags))
            panels = list(_destination_colours(_panels(at[:2], site.approach, outlets, urban, locality)))
            diagram_panels = panels
        elif rural:
            outlets = [(leave, p) for leave, p in site.outlets if p['source'] == 'reviewed'] if site.plan.get('reviewed') else site.outlets
            if site.plan.get('route_cartouches', True):
                outlets = list(_rural_outlets(graph, outlets, route_tags))
            announced = {(leave.key, _name(ref)) for leave, panel in outlets
                         for ref in frrouterefs.labels(panel.get('cartouche'))}
            network = [(leave, panel) for leave, panel in site.network if not leave.spec.link
                       if not all((leave.key, _name(name)) in announced for name in panel['names'])]
            panels = list(_destination_colours(_panels(at[:2], site.approach, outlets, urban, locality)))
            diagram_panels = list(_destination_colours(
                _panels(at[:2], site.approach, [*outlets, *network], urban, locality))) if network else panels
        else:
            outlets = list(_attach_routes(graph, site.outlets, route_tags))
            panels = list(_destination_colours(_panels(at[:2], site.approach, outlets, urban, locality)))
            diagram_panels = panels
            if site.network:
                if site.ring:
                    outlets = list(_roundabout_access_symbols(outlets, site.network))
                diagram_panels = list(_destination_colours(
                    _panels(at[:2], site.approach, [*outlets, *site.network], urban, locality,
                            diagram_turns=site.diagram_turns)))
        if not diagram_panels and not site.unlabelled:
            continue
        turns = {panel['turn'] for panel in diagram_panels}
        if ('at' not in site.plan and not site.ring and turns == {'straight'}
                and not any(p.get('live_destination') for p in diagram_panels)):
            continue
        priority = (not (site.ring or site.plan.get('junction') == 'mini'),
                    min((_source_priority(panel) for panel in diagram_panels), default=SOURCE_ORDER['network']), -len(turns),
                    'junction' not in site.plan, site.plan['id'])
        additional = (panel for panel in diagram_panels if not urban or panel.get('network_class') == 'motorway')
        extra = list(_rural_routes(panels, additional)) if panels else []
        candidates.append((priority, site, panels, diagram_panels, extra, rural, urban))
    local_count = rural_advances = 0
    for _, site, panels, diagram_panels, extra, rural, urban in sorted(candidates, key=lambda row: row[0]):
        plan, approach = site.plan, site.approach
        roundabout = site.ring or plan.get('junction') in ('roundabout', 'mini')
        local = (not roundabout and local_count < 10 and not plan.get('advance_only')
                 and _near_box(box, approach.vertex, max(LOCAL_STATIONS) + 8))
        advance = (approach.spec.cls in RING_ROADS if roundabout
                   else rural_advances < 4 and rural and not plan.get('local_only'))
        original = [panel for panel in panels if not panel.get('live_destination')]
        hit = None
        if local and panels:
            line = _approach_line(graph, approach)
            choices = [[*panels, *extra], panels] if extra else [panels]
            if original and len(original) != len(panels):
                choices.append(original)
            owner_width = frroadmesh.local_layout(panels, separate_routes=rural)[2] if extra else None
            for candidate in choices:
                layout = frroadmesh.local_layout(candidate, separate_routes=rural)
                if not layout[0]:
                    continue
                owner_width = owner_width or layout[2]
                hit = _position(
                    frame,
                    plan,
                    approach,
                    line,
                    layout[2],
                    clearance,
                    mounts=mounts if len(layout[0]) <= 3 and layout[2] <= 2.45 else (),
                    across={p['turn'] for p in candidate} == {'left', 'right'},
                    owner_width=owner_width,
                )
                if hit is not None and not mesh.excluded(hit[0], layout[2]):
                    break
                hit = None
        if hit is not None:
            p, into, surveyed_position, station, yield_top = hit
            frroadmesh.local_direction(mesh, p, into, layout, yield_top=yield_top)
            occupied.append((p[:2], 5.0, None))
            local_count += 1
            result.append(_direction_record(plan['id'], 'direction', layout, p, surveyed_position,
                                            'yield' if yield_top is not None else None))
            result[-1].update(into=into.tolist(), distance_to_entry_m=round(station, 2))
        if advance:
            fallback = None
            original_diagram = [panel for panel in diagram_panels if not panel.get('live_destination')]
            has_live = len(original_diagram) != len(diagram_panels)
            crossroads = rural and plan.get('channelized') and len({p['turn'] for p in diagram_panels}) >= 2
            if crossroads:
                diagram = frroadmesh.roundabout_layout([dict(p, exit=(p['turn'],)) for p in diagram_panels])
                width_at = 1
            elif rural:
                # Avoid drawing a second board for an estimated destination at
                # a junction whose roads have no corroborating route or sign.
                if not any(p.get('cartouche') or p.get('live_destination') or p['source'] in ('reviewed', 'relation', 'road')
                           for p in panels):
                    continue
                diagram = frroadmesh.rural_advance_layout(diagram_panels)
                width_at = 2
                if has_live:
                    fallback = frroadmesh.rural_advance_layout(original_diagram)
            else:
                diagram = frroadmesh.roundabout_layout(diagram_panels, unlabelled=site.unlabelled, geometry=site.ring)
                width_at = 1
                if site.network and panels:
                    fallback = frroadmesh.roundabout_layout(original if has_live else panels)
                if has_live:
                    fallback = (frroadmesh.roundabout_layout(original_diagram, unlabelled=site.unlabelled,
                                                              geometry=site.ring) or fallback)
                if fallback is None and diagram_panels and not plan.get('reviewed') and not panels:
                    fallback = frroadmesh.roundabout_layout([], unlabelled=site.unlabelled, geometry=site.ring)
            compact = bool(site.ring and urban and not plan.get('reviewed') and plan.get('junction') != 'mini')
            choices = [layout for layout in (diagram, fallback) if layout is not None]
            if compact:
                geometry = frroadmesh.roundabout_layout([], unlabelled=site.unlabelled, geometry=True)
                # A short register on an ordinary three-arm diagram still
                # fits the narrow board. Retain it before geometry alone.
                if diagram is not None and diagram[2] <= 1.92 and any(p['names'] for p in diagram[0].values()):
                    choices.insert(1, (diagram[0], COMPACT_DIAGRAM_WIDTH_M, diagram[2]))
                if geometry is not None:
                    choices.append((geometry[0], COMPACT_DIAGRAM_WIDTH_M, geometry[2]))
            if not choices:
                continue
            reach = REVIEWED_REACH_M if any(key in plan for key in ('advance_m', 'advance_site', 'advance_anchor')) else 175.0
            approach_graph = graph
            host = plan.get('advance_way')
            hosts = [line for _, line, way, ring in graph.parts if way == host and not ring] if host else None
            if hosts is not None and 'advance_anchor' in plan:
                anchor = _xy(frame, plan['advance_anchor'])
                hosts = [line for line in hosts if _near_host(anchor, line, tolerance=3.0)]
                if not hosts:
                    continue
            if bridge_ways := set(plan.get('bridge_ways', ())):
                bridges = [row for row in reviewed_bridges if way_ids.get(row[0]) in bridge_ways]
                if not bridges:
                    continue
                approach_graph = RoadGraph([*ground_roads, *bridges], way_ids, roundabouts)
            # A long city approach may contain minor access roads or an outgoing slip along its same through road.
            line = _approach_line(approach_graph, approach, reach=reach, stop_at_junction=True,
                                  pass_minor_branches=roundabout and urban,
                                  paired_exits=site.paired_exits if roundabout and approach_graph is graph else ())
            if site.lead_in is not None:
                upstream = _approach_line(approach_graph, site.lead_in, reach=reach, stop_at_junction=True)
                line = np.concatenate((approach.line, upstream[1:]))
            owner_width = ROUNDABOUT_OWNER_WIDTH_M if roundabout and not plan.get('reviewed') else (
                fallback or choices[0])[width_at]
            for diagram in choices:
                hit = _position(frame, plan, approach, line, diagram[width_at], clearance, advance=True,
                                advance_hosts=None if roundabout else hosts, owner_width=owner_width,
                                roundabout=roundabout)
                if hit is not None and not mesh.excluded(hit[0], diagram[width_at]):
                    break
                hit = None
            if hit is None:
                continue
            p, into, _, station, _ = hit
            occupied.append((p[:2], 18.0, None))
            if rural:
                rural_advances += 1
            if rural and not crossroads:
                frroadmesh.rural_advance(mesh, p, into, diagram)
                result.append(dict(_direction_record(plan['id']+'/advance', 'direction-advance', diagram, p),
                                   into=into.tolist(), distance_to_entry_m=round(station)))
                continue
            frroadmesh.roundabout(mesh, p, into, diagram, distance_m=round(station),
                                  straight_stub=plan.get('straight_stub', False), crossroads=crossroads)
            result.append(
                {
                    'id': plan['id'] + ('/advance' if crossroads else '/roundabout'),
                    'kind': 'direction-advance' if crossroads else 'roundabout-advance',
                    **({'family': 'D42a'} if crossroads else {}),
                    'pos': p.tolist(),
                    'into': into.tolist(),
                    'name': ' / '.join(', '.join(panel['names']) for panel in diagram[0].values() if panel['names']),
                    'source': next((p['source'] for p in diagram[0].values() if p['names']), 'network'),
                    'branches': list(diagram[0]),
                    'geometry_only': not any(panel['names'] for panel in diagram[0].values()),
                    'approach_kmh': getattr(approach.spec, 'kmh', None),
                    'distance_to_entry_m': round(station),
                    'panels': [
                        {'names': panel['names'], 'turn': turn, 'source': panel['source'],
                         **({'evidence': panel['evidence']} if panel.get('evidence') else {}),
                         **({'outlet': graph.ids[panel['exit'][0]], 'outlet_dir': panel['exit'][1]}
                            if site.ring and not crossroads and 'exit' in panel else {}),
                         'registers': [{'name': name, 'colour': colour or 'white', 'symbol': symbol, 'italic': italic}
                                       for name, colour, symbol, italic in panel['registers']]}
                        for turn, panel in diagram[0].items() if panel['names']
                    ],
                }
            )
    if audit is not None:
        records_by_id = {}
        for record in result:
            records_by_id.setdefault(record['id'], []).append(record)
        for row in audit.values():
            emitted = [r for suffix in ('', '/advance', '/roundabout') for r in records_by_id.get(row['id']+suffix, ())]
            if emitted:
                if all(record.get('geometry_only') for record in emitted):
                    row.update(status='unresolved', reason='geometry_only', emitted=emitted)
                else:
                    row.update(status='emitted', reason=None, emitted=emitted)
    return result

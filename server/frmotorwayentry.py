"""French C207 advance signs at verified approaches to a motorway carriageway."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

import dnp
import euguardrails
import exitsigns
import frhighwaysigns
import frroadmesh
import frsignshoulder
import frmotorway_layout
import mapgeom
import roads
import signlayout
import signmesh as sm
import signroads


STATIONS = (900., 850., 950., 800., 1000., 750., 650., 550., 450., 350., 250., 150.)
APPROACH = frozenset(('trunk', 'primary', 'secondary', 'tertiary'))
APPROACH_CLASSES = tuple(sorted(APPROACH))
GRAPH_CLASSES = APPROACH | {'motorway', 'unclassified', 'residential', 'service'}
QUERY_M = 1600.
SIGN_MARGIN_M = 115.
MAX_EDGES = 18
CACHED_CONTEXTS = 3
CACHED_ARMS = 224
FACE_M = 1.25
PLAQUE_M = .43
GAP = .065
HEIGHT = FACE_M+PLAQUE_M+GAP
# Rocade Est southbound. OSM N216 ways 223863450 / 4914332 lead to
# the A216 start at node 295034273. Queried as a corridor because the
# 900 m station lies in a different map cell from this verified boundary.
REVIEWED = ((26925542, ((1.904021, 50.964502), (1.905330, 50.9594809), (1.9056911, 50.9553720))),)


@dataclass(frozen=True, eq=False)
class Edge:
    ident: str
    origin: str
    target: str
    kind: str
    link: bool
    path: np.ndarray
    length: float
    start: np.ndarray
    end: np.ndarray

    @property
    def motorway(self):
        return self.kind == 'motorway' and not self.link


def _near(box, bounds, margin=0.):
    return ((bounds[:, 0] <= box[2]+margin) & (bounds[:, 1] <= box[3]+margin)
            & (bounds[:, 2] >= box[0]-margin) & (bounds[:, 3] >= box[1]-margin))


def _lonlat(frame, points):
    xy = np.asarray(points, float)
    la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    return np.c_[lo, la]


def _course(path, begin, end, arc):
    inner = path[(arc > begin) & (arc < end)]
    endpoints = np.column_stack([dnp.interp([begin, end], arc, path[:, i]) for i in range(2)])
    return np.vstack([endpoints[0], inner, endpoints[1]])


def _edge(ident, origin, target, kind, link, path, length):
    reach = min(length*.75, 15.)
    a = exitsigns._station(path, reach)[0]-path[0]
    b = path[-1]-exitsigns._station(path, length-reach)[0]
    norms = dnp.norm([a, b], axis=1)
    if min(norms) > .1:
        return Edge(ident, origin, target, kind, link, path, length, a/norms[0], b/norms[1])


class Graph:
    """Read the geometry only of a motorway and the connector arms we visit."""

    def __init__(self, frame, features, context, area, box, *, reach=max(STATIONS)+40.):
        self.frame, self.features, self.context = frame, features, context
        self.nodes = features.rules.get('connectors')
        self.by_node = defaultdict(set)
        self.edges, self.visits, self.specs = {}, {}, {}
        self.main = ()
        self.transitions = ()
        classes = features.attrs.get('class')
        if classes is None or self.nodes is None:
            return
        bounds = features.boxes(frame)
        self.main = np.flatnonzero((classes == 'motorway') & _near(box, bounds, reach))
        if not len(self.main):
            return
        nearby = _near(area, bounds)
        feature = self.nodes.feature
        motorway = self.nodes.value[((classes == 'motorway') & nearby)[feature]]
        approach = self.nodes.value[(np.isin(classes, APPROACH_CLASSES) & nearby)[feature]]
        self.transitions = tuple(map(str, np.intersect1d(motorway, approach)))
        if not self.transitions:
            self.main = ()
            return
        eligible = np.isin(classes, tuple(sorted(GRAPH_CLASSES))) & nearby
        keep = eligible[self.nodes.feature]
        for i, node in zip(self.nodes.feature[keep], self.nodes.value[keep]):
            self.by_node[str(node)].add(int(i))
        tag = frame.lat0, frame.lon0, frame.h0, getattr(context, 'urban', None), getattr(context, 'widths', None)
        with context.lock:
            shared = features.__dict__.setdefault('_fr_motorway_arms', {})
            if tag not in shared and len(shared) >= CACHED_CONTEXTS:
                shared.pop(next(iter(shared)))
            self.shared_specs, self.shared_edges = shared.setdefault(tag, ({}, {}))

    @staticmethod
    def _remember(mapping, key, value):
        if len(mapping) >= CACHED_ARMS and key not in mapping:
            mapping.pop(next(iter(mapping)))
        return mapping.setdefault(key, value)

    def _specifications(self, indices):
        missing = sorted(set(indices).difference(self.specs))
        if missing:
            with self.context.lock:
                self.specs.update((i, self.shared_specs[i]) for i in missing if i in self.shared_specs)
            missing = [i for i in missing if i not in self.specs]
        if not missing:
            return
        # Widths and pavement for the final support come from the full road
        # context. The connector walk needs class and direction of these arms.
        mask = np.zeros(len(self.features), bool)
        mask[missing] = True
        arms = mapgeom.take(self.features, mask)
        ground = roads.road_specs(arms, getattr(self.context, 'urban', None), getattr(self.context, 'widths', None))
        decks = roads.bridge_specs(arms) if any(spec is None for spec in ground) else [None]*len(ground)
        with self.context.lock:
            self.specs.update((i, self._remember(self.shared_specs, i, spec or bridge))
                              for i, spec, bridge in zip(missing, ground, decks))

    def _make_edges(self, i):
        features, nodes = self.features, self.nodes
        spec = self.specs[i]
        parts = features.parts(i)
        if (spec is None or spec.kind != 'paved' or len(parts) != 1 or len(parts[0]) != 1
                or len(parts[0][0]) < 2 or (spec.oneway and spec.dir not in (-1, 1))
                or (spec.cls == 'motorway' and not spec.oneway)):
            return
        points = exitsigns._xy(self.frame, parts[0][0])
        arc = np.r_[0., np.cumsum(dnp.norm(np.diff(points, axis=0), axis=1))]
        if arc[-1] < 1.:
            return
        connectors = sorted({(float(nodes.start[j]), str(nodes.value[j])) for j in nodes.rows(i)
                             if 0. <= nodes.start[j] <= 1. and str(nodes.value[j])})
        ident = signroads.feature_id(features, i)
        link = signroads.is_link(features, i)
        directions = (spec.dir,) if spec.oneway else (1, -1)
        for (first, origin), (last, target) in zip(connectors, connectors[1:]):
            if origin == target or (last-first)*arc[-1] < .75:
                continue
            lo, hi = first*arc[-1], last*arc[-1]
            course = _course(points, lo, hi, arc)
            for direction in directions:
                a, b = (origin, target) if direction == 1 else (target, origin)
                edge = _edge(ident, a, b, spec.cls, link, course[::direction], hi-lo)
                if edge is not None:
                    yield edge

    def _road(self, i):
        if i not in self.edges:
            with self.context.lock:
                got = self.shared_edges.get(i)
            if got is None:
                made = tuple(self._make_edges(i))
                with self.context.lock:
                    got = self._remember(self.shared_edges, i, made)
            self.edges[i] = got
        return self.edges[i]

    def at(self, node):
        if node not in self.visits:
            indices = sorted(self.by_node[node])
            self._specifications(indices)
            arms = [edge for i in indices for edge in self._road(i)]
            self.visits[node] = ([e for e in arms if e.target == node], [e for e in arms if e.origin == node])
        return self.visits[node]

    def motorway_nodes(self):
        main = [i for i in self.main if not signroads.is_link(self.features, i)]
        self._specifications(main)
        return sorted({edge.origin for i in main for edge in self._road(i) if edge.motorway})


def _continues(before, after):
    return (before.origin != after.target and dnp.dot(before.end, after.start) >= .60
            and dnp.norm(before.path[-1]-after.path[0]) <= 6.)


def _entry_feeder(edge):
    return edge.kind in APPROACH and not edge.link


def _through(options, counterpart, *, backwards=False):
    if len(options) == 1:
        return options[0]
    mains = [edge for edge in options if not edge.link]
    if len(mains) != 1 or counterpart.link or mains[0].kind != counterpart.kind:
        return None
    first, second = (mains[0], counterpart) if backwards else (counterpart, mains[0])
    if dnp.dot(first.end, second.start) >= .96:
        return mains[0]


def _chain(first, graph):
    """Walk only the directed connector chain whose forward continuation is the motorway."""
    crossed = [first]
    length = first.length
    local_origin = _entry_feeder(first)
    visited = {first.target, first.origin}
    for _ in range(MAX_EDGES-1):
        here = crossed[-1]
        if local_origin and length >= max(STATIONS)+12.:
            break
        inward, outward = graph.at(here.origin)
        at_node = [edge for edge in inward if edge.origin != here.target]
        if any(edge.motorway and _continues(edge, here) for edge in at_node):
            return ()
        # Multiple ordinary arms can feed a dedicated access link. The link is
        # signed only downstream of that fork because those arms have choices.
        local_origin |= here.link and any(_entry_feeder(edge) and dnp.norm(edge.path[-1]-here.path[0]) <= 6.
                                          for edge in at_node)
        possible = [edge for edge in at_node if _continues(edge, here)
                    and (edge.kind in APPROACH or (edge.kind == 'motorway' and edge.link))]
        prev = _through(possible, here, backwards=True)
        if prev is None or prev.origin in visited:
            break
        continuations = [edge for edge in outward if _continues(prev, edge)]
        if _through(continuations, prev) is not here:
            break
        crossed.append(prev)
        visited.add(prev.origin)
        length += prev.length
        local_origin |= _entry_feeder(prev)
        if not local_origin and length >= QUERY_M:
            return ()
    return crossed if local_origin else ()


def _entrances(graph, box):
    reach = max(STATIONS)+40.
    for node in graph.motorway_nodes():
        _, roads_out = graph.at(node)
        motorway = next((edge for edge in roads_out if edge.motorway), None)
        if motorway is None:
            continue
        x, y = motorway.path[0]
        if not (box[0]-reach <= x <= box[2]+reach and box[1]-reach <= y <= box[3]+reach):
            continue
        for main, chain in _at_node(graph, node):
            yield node, main, chain


def _at_node(graph, node):
    roads_in, roads_out = graph.at(node)
    for edge in roads_in:
        if edge.kind not in APPROACH and not (edge.kind == 'motorway' and edge.link):
            continue
        continuations = [other for other in roads_out if _continues(edge, other)]
        if len(continuations) != 1 or not continuations[0].motorway:
            continue
        chain = _chain(edge, graph)
        if chain:
            yield continuations[0].ident, chain


def _at(chain, distance):
    for edge in chain:
        if distance < edge.length:
            at = exitsigns._station(edge.path, edge.length-distance)
            return edge, at[0], at[1]
        distance -= edge.length
    return None


def _stations(chain):
    length = sum(edge.length for edge in chain)
    return [(meters, at) for meters in STATIONS if meters+8. <= length and (at := _at(chain, meters)) is not None]


def _could_own(box, stations):
    x0, y0, x1, y1 = box
    return any(x0-SIGN_MARGIN_M <= at[1][0] < x1+SIGN_MARGIN_M and
               y0-SIGN_MARGIN_M <= at[1][1] < y1+SIGN_MARGIN_M for _, at in stations)


def _reviewed_graphs(frame, context, box):
    for motorway, path in REVIEWED:
        points = exitsigns._xy(frame, path)
        spans = (*points.min(0), *points.max(0))
        if not _near(box, np.array([spans]), SIGN_MARGIN_M)[0]:
            continue
        sco = tuple(v+d*SIGN_MARGIN_M for v, d in zip(spans, (-1., -1., 1., 1.)))
        graph = Graph(frame, context.around(path), context, sco, box)
        for node, main, chain in _entrances(graph, box):
            if exitsigns._way_id(main) == motorway and dnp.norm(chain[0].path[-1]-points[-1]) < 18.:
                yield node, main, chain


def _complete(frame, context, node, motorway, known):
    # Both adjacent tiles ask for the same source around the motorway
    # connection if their ordinary road data identifies the approach.
    boundary = known[0].path[-1]
    centre = (*boundary, *boundary)
    scope = tuple(v+d*QUERY_M for v, d in zip(centre, (-1., -1., 1., 1.)))
    full = context.around(_lonlat(frame, [boundary]), margin=QUERY_M)
    key = frame.lat0, frame.lon0, frame.h0, node, motorway, known[0].ident
    with context.lock:
        memo = full.__dict__.setdefault('_fr_motorway_entries', {})
        if key in memo:
            return memo[key]
    graph = Graph(frame, full, context, scope, centre)
    found = next((c for target, c in _at_node(graph, node) if target == motorway
                  and c[0].ident == known[0].ident), ())
    with context.lock:
        if len(memo) >= 24:
            memo.pop(next(iter(memo)))
        return memo.setdefault(key, found)


def mount_shoulder(frame, context, elev, chunks, station, width, height):
    """Fit a motorway-class board to the same ground shoulder as its directed source arm."""
    from frtollsites import local_decks

    edge, q, travel = station
    point = _lonlat(frame, [q])
    chunks = (*chunks, *local_decks(frame, context, point))
    if exitsigns._on_deck(q, chunks, 3.):
        return None
    pavements = context.pavements(frame, point, False)
    rows = [pavements[i] for i in exitsigns._near_rows(pavements, q, 7.) if pavements[i][0] == edge.ident]
    near = exitsigns._nearest(q, rows)
    if near is None or near[0] > 5.:
        return None
    q = near[6]
    direction = near[7] if dnp.dot(travel, near[7]) >= 0. else -near[7]
    if dnp.dot(direction, travel) < .94:
        return None
    right = np.array([direction[1], -direction[0]])
    edge = frmotorway_layout.lane_edge(near, near[2].width, right)
    outlines = exitsigns._outlines(pavements)
    for verge in (1.6, 2.3, 1.15, 3.2, 4.8, 6.5):
        centre = q+right*(edge+width/2+verge)
        if (not exitsigns._clear(centre, width/2+.50, outlines)
                or exitsigns._on_deck(centre, chunks, width/2+.7)):
            continue
        hold = frsignshoulder.supports(frame, elev, q, centre, direction, width, (0.,),
                                      clearance=1.55, road_clearance=2.25)
        if hold is None or euguardrails.country_at(frame, (*centre, hold[0])) != 'FR':
            continue
        base, _, bottom = hold
        return dict(centre=(*centre, base), travel=direction, road_point=q, bottom=bottom, width=width, height=height)
    return None


def placements(frame, context, features, box, elev, chunks=(), left_hand=False, occupied=()):
    """Measured C207/M1 boards; normal off-ramps and motorway-only forks do not qualify."""
    if left_hand or features is None or not len(features):
        return []
    classes = features.attrs.get('class')
    if classes is None:
        return []
    nearby = _near(box, features.boxes(frame), SIGN_MARGIN_M)
    subclass = features.rules.get('subclass')
    has_link = (subclass is not None and np.any((subclass.value == 'link')
                & ((classes == 'motorway') & nearby)[subclass.feature]))
    if not (np.any(np.isin(classes, APPROACH_CLASSES) & nearby) or has_link):
        return []
    x0, y0, x1, y1 = box
    area = (x0-QUERY_M, y0-QUERY_M, x1+QUERY_M, y1+QUERY_M)
    candidates = {(node, motorway, chain[0].ident): chain
                  for node, motorway, chain in _reviewed_graphs(frame, context, box)}
    local = Graph(frame, features, context, area, box)
    for node, motorway, known in _entrances(local, box):
        ident = (node, motorway, known[0].ident)
        if ident not in candidates and _could_own(box, _stations(known)):
            candidates[ident] = _complete(frame, context, node, motorway, known)
    planned = []
    for ident, chain in sorted(candidates.items()):
        stations = _stations(chain)
        if not _could_own(box, stations):
            continue
        for meters, at in stations:
            sign = mount_shoulder(frame, context, elev, chunks, at, FACE_M, HEIGHT)
            if sign is not None:
                if not any(signlayout.overlap(sign, other, clearance=1.4) for other in (*occupied, *planned)):
                    sign.update(kind='motorway_entry', id=ident, advance_m=meters, distance=f'{int(meters)} m')
                    planned.append(sign)
                break
    return [sign for sign in planned if signlayout.owns(box, sign)]


def mesh(placements, origin):
    mesh = sm.Mesh(origin)
    mesh.materials = frhighwaysigns.MATERIALS
    for sign in placements:
        mesh.transform(sign['centre'], sign['travel'])
        bottom = sign['bottom']-sign['centre'][2]
        plaque = bottom+PLAQUE_M/2
        face = bottom+PLAQUE_M+GAP+FACE_M/2
        frroadmesh.board(mesh, FACE_M, FACE_M, face, frhighwaysigns.BLUE, edge=sm.WHITE)
        frroadmesh.pictogram(mesh, 'motorway', 0., face, FACE_M*1.04, white=True)
        frroadmesh.board(mesh, FACE_M, PLAQUE_M, plaque, sm.WHITE, r=.035)
        frroadmesh.lettering(mesh, sign['distance'], plaque, .235, FACE_M-.13, mixed=True)
        top = face+.44*FACE_M
        mesh.box(sm.METAL, (0., .087, (top-.26)/2), (.042, .042, (top+.26)/2))
        for z in (face, plaque):
            mesh.box(sm.METAL, (0., .039, z), (.22, .028, .036))
    if not mesh.t:
        return None
    return np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), mesh.materials, np.asarray(mesh.tm)

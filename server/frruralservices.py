"""French campsite and local service signs on confirmed road approaches."""
from dataclasses import dataclass
import json
import math
import re

import numpy as np

import dmath
import dnp
import frdestinations
import frlocaldirections as local
import frroadmesh
import frscenery_signs
import furniture
import geotiles
import mapgeom
import signmesh as sm
import signplacement


SIGNATURE = 'fr-rural-services-3'
SOURCE_MARGIN_M = 340.
BRANCH_REACH_M = 285.
JUNCTION_MARGIN_M = 70.
MAX_PANELS = 3
ROW_HEIGHT = .29
ROW_STEP = .323
SIL_COLOURS = {'camping': 'bne_fr_local_service_blue', 'culture': frscenery_signs.BROWN,
               'activity': 'bne_fr_local_service_sage', 'local': 'bne_fr_local_service_mauve'}
SIL_ICONS = {'museum', 'castle', 'restaurant', 'hotel', 'bed_and_breakfast', 'guest_house', 'winery'}
CAMPS = frozenset({'camp_site', 'campground', 'campsite', 'camping', 'caravan_site', 'rv_park'})
FAMILIES = {**dict.fromkeys(CAMPS, 'camping'),
            **dict.fromkeys(('museum', 'tourist_attraction', 'castle', 'botanical_garden'), 'culture'),
            **dict.fromkeys(('adventure_park', 'theme_park', 'water_park', 'amusement_park'), 'activity'),
            **dict.fromkeys(('farm_shop', 'winery', 'hotel', 'bed_and_breakfast', 'guest_house', 'restaurant'), 'local')}
DISABLED = {'no', 'private', 'closed', 'permanently_closed', 'temporarily_closed', 'abandoned', 'disused'}
APPROACHES = local.LOCAL | {'trunk'}
ACCESS_ROADS = {'service', 'residential', 'unclassified', 'living_street', 'tertiary'}

# Ordinary village crossroads share the compact place inventory with rural SIL.
# Only named destinations on a verified outbound branch can become a blade.
TOWN_APPROACHES = {'primary', 'secondary', 'tertiary'}
TOWN_SERVICES = {
    **dict.fromkeys(('church', 'cathedral', 'chapel'), 'church'),
    **dict.fromkeys(('city_hall', 'town_hall', 'townhall'), 'mairie'),
    **dict.fromkeys(('community_centre', 'community_center', 'community_hall', 'village_hall'), 'hall'),
    **dict.fromkeys(('school', 'primary_school', 'elementary_school', 'secondary_school'), 'school'),
    **dict.fromkeys(('grave_yard', 'cemetery'), 'cemetery'),
    **dict.fromkeys(('resort', 'holiday_village', 'holiday_park'), 'lodging'),
    **dict.fromkeys(('parking', 'parking_lot', 'parking_garage'), 'parking'),
    **dict.fromkeys(('shopping_center', 'shopping_centre', 'mall', 'supermarket', 'shop', 'bakery'), 'shopping'),
    'beach': 'beach', 'tourist_attraction': 'attraction', 'museum': 'attraction', 'castle': 'attraction',
}
# Anchor the candidate scan on JSON values, so an address mentioning a shop
# or a street named after a school does not trigger a full tags decode.
SERVICE_TAGS = re.compile(r':\s*"(?:' + '|'.join((*sorted(FAMILIES), *TOWN_SERVICES, 'place_of_worship', 'farm'))
                          + ')"', re.IGNORECASE)
TOWN_MAX_PANELS = 6
# Dense street grids contain many more crossroads than roundabouts. Limit the
# search for each side street to the nearest few connected blocks.
TOWN_MAX_ARMS = 10

# The explicit CE4c capabilities are on the named campsite outline. Its
# public access connects via w24745685, w1148005311, w208630299 and
# w362454777 to N94 at n268930658. See OpenStreetMap contributors, ODbL 1.0.
REVIEWED = (('osm:w508812571', 'Camping Le Verger', 'CE4c', (6.5739932, 44.7570074),
             446646475, 24745685, (6.5741661, 44.7570408)),)


def _value(feats, name, i):
    column = feats.attrs.get(name)
    return str(column[i] or '').strip() if column is not None else ''


def _tag(value):
    return str(value or '').strip().lower().replace(' ', '_').replace('-', '_')


def _classified(feats, i, tags):
    status = {_tag(_value(feats, 'operating_status', i)), _tag(tags.get('access'))}
    if status & DISABLED or any(tags.get(key) == 'yes' for key in ('disused', 'abandoned')):
        return None
    values = tuple(_tag(v) for v in (tags.get('tourism'), tags.get('leisure'), tags.get('shop'),
                                    tags.get('craft'), tags.get('amenity'), tags.get('building'),
                                    tags.get('natural'), tags.get('landuse'), _value(feats, 'basic_category', i),
                                    _value(feats, 'taxonomy', i), _value(feats, 'class', i)))
    kind = next((v for v in values if v in FAMILIES), None)
    if kind is None and 'farm' in values and tags.get('shop') == 'farm':
        kind = 'farm_shop'
    if kind is None:
        kind = next((v for v in values if v in TOWN_SERVICES), None)
    name = sm.clean(_value(feats, 'name', i), False)
    if tags and ('name:fr' in tags or not name and 'name' in tags):
        # shelters._tags folds values to lower case. Keep the original lettering.
        source = json.loads(str(feats.attrs['tags'][i]))
        name = sm.clean(source.get('name:fr') or name or source.get('name'), False)
    if kind is None and 'place_of_worship' in values:
        first = frdestinations.key(name).partition(' ')[0]
        kind = {'EGLISE': 'church', 'CHAPELLE': 'chapel', 'CATHEDRALE': 'cathedral'}.get(first)
    if kind is None:
        return None
    if kind in TOWN_SERVICES:
        if status & {'customers', 'employees', 'permit'}:
            return None
        if TOWN_SERVICES[kind] == 'parking':
            capacity = str(tags.get('capacity', ''))
            if capacity.isdecimal() and len(capacity) < 10 and int(capacity) < 12:
                return None
    family = FAMILIES.get(kind)
    if name.casefold() in ('none', 'nan', 'null'):
        name = ''
    if not name and family == 'camping':
        name = 'Camping' if kind not in ('caravan_site', 'rv_park') else 'Aire de caravanes'
    if not name:
        return None
    tents = tags.get('tents') in ('yes', 'designated', 'only')
    caravans = (tags.get('caravans') in ('yes', 'designated', 'only')
                or (tags.get('caravans') is None and tags.get('tourism') == 'caravan_site'))
    code = ('CE4c' if tents and caravans else 'CE4a' if tents else 'CE4b' if caravans else '') if family == 'camping' else ''
    return i, name[:96], kind, code


def _classified_rows(feats):
    from shelters import _tags

    possible = np.zeros(len(feats), bool)
    for col in ('basic_category', 'taxonomy', 'class'):
        if (values := feats.attrs.get(col)) is not None:
            possible |= np.isin(values, (*FAMILIES, *TOWN_SERVICES, 'place_of_worship'))
    if (tags := feats.attrs.get('tags')) is not None:
        possible |= np.fromiter((SERVICE_TAGS.search(str(raw)) is not None for raw in tags), bool, count=len(feats))
    return [item for i in np.flatnonzero(possible) if (item := _classified(feats, int(i), _tags(feats, int(i))))]


def place_candidates(feats):
    """Compact Overture place rows whose metadata must survive slimming."""
    stored = feats.__dict__.get('_fr_rural_services')
    return stored if stored is not None else _classified_rows(feats)


@dataclass(frozen=True)
class Site:
    id: str
    name: str
    category: str
    ce: str
    low: np.ndarray
    high: np.ndarray
    geometry: tuple

    def reaches(self, point):
        q = point[:2]
        if np.any(q < self.low) or np.any(q > self.high):
            return False
        if not self.geometry:
            return dnp.norm(q - (self.low+self.high)/2.) <= 18.
        return any((signplacement.inside(q, outside) or signplacement.distance(q, outside) <= .65)
                   and not any(signplacement.inside(q, hole) for hole in holes) for outside, holes in self.geometry)


def _sites(frame, layers, box):
    sites = {}
    for feats in layers:
        if feats is None or not len(feats):
            continue
        rows = feats.__dict__.get('_fr_rural_services')
        if rows is None:
            rows = feats.__dict__.setdefault('_fr_rural_services', _classified_rows(feats))
        if not rows:
            continue
        boxes = feats.boxes(frame)
        owned = feats.own
        for i, name, category, ce in rows:
            kind = int(feats.kind[i])
            if kind not in (mapgeom.POINT, mapgeom.POLYGON) or (kind == mapgeom.POINT and owned is not None and not owned[i]):
                continue
            if np.any(boxes[i, :2] > box[2:]) or np.any(boxes[i, 2:] < box[:2]):
                continue
            source = _value(feats, 'src_record', i).split('@')[0]
            ident = 'osm:'+source if source[:1] in ('w', 'n', 'r') and source[1:].isdigit() else str(feats.ids[i])
            if ident in sites or any(ident == row[0] for row in REVIEWED):
                continue
            parts = feats.parts(i)
            if kind == mapgeom.POINT:
                q = boxes[i, :2]
                sites[ident] = Site(ident, name, category, ce, q-18., q+18., ())
            elif parts and all(part for part in parts):
                geometry = tuple(tuple(np.column_stack(mapgeom.enu_xy(feats, frame, ring)) for ring in part)
                                 for part in parts)
                rings = tuple((p[0], p[1:]) for p in geometry if len(p[0]) >= 3)
                if rings:
                    sites[ident] = Site(ident, name, category, ce, *np.array(boxes[i]).reshape(2, 2), rings)
    return tuple(sites.values())


def _xy(frame, point):
    return np.asarray(frame.geodetic_to_enu(point[1], point[0], 0.)[:2])


def _within(point, box, halo):
    return np.all(np.asarray(point)[:2] >= box[:2]-halo) and np.all(np.asarray(point)[:2] <= box[2:]+halo)


def _outlets(frame, roads, graph, sites, box, country_at):
    """Mapped destinations only where an outbound road reaches their access."""
    for ident, name, ce, at, main, access, toward in REVIEWED:
        q = _xy(frame, at)
        if not _within(q, box, JUNCTION_MARGIN_M):
            continue
        arms = graph.arms(q, 3.)
        outbound = local._match(arms, q, _xy(frame, toward), access, True, exact=True)
        if outbound is not None:
            yield q, outbound.line, graph.ids[outbound.part], main, (ident, name, 'camp_site', ce)
    if not sites:
        return
    for fid, spec, line, _ in roads:
        if spec.kind != 'paved' or spec.cls not in ACCESS_ROADS or spec.link or len(line) < 2:
            continue
        for direction in (-1, 1):
            if spec.oneway and spec.dir != direction:
                continue
            path = line[::direction]
            q, end = path[0], path[-1]
            if not _within(q, box, JUNCTION_MARGIN_M) or dnp.norm(end[:2]-q[:2]) < 15.:
                continue
            hits = [s for s in sites if s.reaches(end) and not s.reaches(q)]
            if not hits or furniture._arclen(path)[-1] > BRANCH_REACH_M or country_at(*end) != 'FR':
                continue
            for site in hits:
                yield q[:2], path, fid, None, (site.id, site.name, site.category, site.ce)


def _main_approaches(graph, outlets, drawn):
    grouped = {}
    for point, path, branch, main, site in outlets:
        leave, _ = furniture._at(path, np.array([min(16., furniture._arclen(path)[-1])]))
        ray = leave[0, :2] - path[0, :2]
        for arm in graph.arms(point, 3. if main is not None else 1.25):
            fid = graph.ids[arm.part]
            if (fid not in drawn or fid == branch or arm.spec.link or arm.ring or arm.spec.cls not in APPROACHES
                    or not arm.allows(False) or abs(arm.vertex[2]-path[0, 2]) > 1.15):
                continue
            if main is not None and arm.way != main:
                continue
            if main is None and (getattr(arm.spec, 'urban', False) or arm.spec.cls == 'trunk' and arm.spec.oneway):
                continue
            approach = local._incoming_direction(arm)
            angle = math.degrees(dmath.atan2(signplacement.cross(approach, ray), float(dnp.dot(approach, ray))))
            if not 32. <= abs(angle) <= 135.:
                continue
            key = (arm.part, arm.sense, tuple(np.round(arm.vertex[:2], 2)))
            group = grouped.setdefault(key, (arm, {}))[1]
            turn = 'left' if angle > 0 else 'right'
            identity = turn, frdestinations.key(site[1])
            chosen = group.get(identity)
            if chosen is None or (site[3] and not chosen[1][3]):
                group[identity] = turn, site
    return grouped.values()


def _camp_plate(mesh, kind, z):
    frroadmesh.board(mesh, .70, .70, z, sm.BLUE, edge=sm.BLUE, r=.040)
    y = frroadmesh.LETTERING_Y
    mesh.rect(sm.print_ink(sm.WHITE), .55, .55, z, y, r=.022)
    black = sm.print_ink(sm.BLACK)

    def mark(points):
        mesh.face(black, [(x, y-sm.PRINT_GAP_M, z+v) for x, v in points])

    if kind in ('CE4a', 'CE4c'):
        shift = -.065 if kind == 'CE4c' else 0.
        lift = .080 if kind == 'CE4c' else 0.
        mark([(x+shift, v+lift) for x, v in ((-.164, -.108), (.164, -.108), (0., .166))])
        mesh.face(sm.print_ink(sm.WHITE), [(x+shift, y-2*sm.PRINT_GAP_M, z+v+lift)
                  for x, v in ((-.056, -.108), (.056, -.108), (0., .032))])
    if kind in ('CE4b', 'CE4c'):
        shift = .065 if kind == 'CE4c' else 0.
        drop = -.105 if kind == 'CE4c' else 0.
        mark([(x+shift, v+drop) for x, v in ((-.155, -.075), (.129, -.075), (.129, .070),
                                             (.089, .110), (-.119, .110), (-.155, .071))])
        mark([(x+shift, v+drop) for x, v in ((.128, -.065), (.205, -.065), (.205, -.047), (.128, -.047))])
        wheel = [(shift+.034*dmath.cos(i*math.tau/12.), drop-.081+.034*dmath.sin(i*math.tau/12.))
                 for i in range(12)]
        mark(wheel)
        mesh.face(sm.print_ink(sm.WHITE), [(x+shift, y-2*sm.PRINT_GAP_M, z+v+drop)
                  for x, v in ((.017, .015), (.087, .015), (.087, .068), (.017, .068))])


def _width(rows):
    return max(1.15, min(2.9, max(.48+.21*(category in SIL_ICONS)+.151*sm.measure(name, 'din')[0]
                                 for _, (_, name, category, _) in rows)))


def _sil_icon(mesh, category, x, z):
    if category in ('museum', 'castle'):
        frroadmesh.pictogram(mesh, 'monument' if category == 'museum' else 'chateau', x, z, .17, white=True)
        return
    ink = sm.print_ink(sm.WHITE)
    y = frroadmesh.LETTERING_Y

    def mark(points):
        mesh.face(ink, [(x+u, y, z+v) for u, v in points])

    def rect(left, right, down, up):
        mark(((left, down), (right, down), (right, up), (left, up)))

    if category == 'restaurant':
        for tine in (-.077, -.057, -.037):
            rect(tine, tine+.010, .020, .076)
        rect(-.077, -.028, .004, .024)
        rect(-.058, -.044, -.073, .010)
        mark(((.033, -.073), (.049, -.073), (.049, .074), (.034, .060), (.018, -.010), (.033, -.016)))
    elif category == 'winery':
        mark(((-.064, .067), (.064, .067), (.043, .001), (.015, -.020), (-.015, -.020), (-.043, .001)))
        rect(-.008, .008, -.062, -.020)
        rect(-.037, .037, -.074, -.062)
    else:                                # the selected POI explicitly offers lodging
        rect(-.079, -.063, -.057, .055)
        rect(.066, .080, -.057, .017)
        rect(-.077, .080, -.022, .009)
        rect(-.056, -.025, .016, .046)
        rect(-.017, .073, .015, .037)


def _stack(mesh, position, facing, rows, width, camp):
    mesh.transform(position, facing)
    y = frroadmesh.LETTERING_Y
    white = sm.print_ink(sm.WHITE)
    lower = 1.78
    for i, (turn, (_, name, category, _)) in enumerate(reversed(rows)):
        z = lower+i*ROW_STEP+ROW_HEIGHT/2.
        bg = frscenery_signs._colour(mesh, SIL_COLOURS[FAMILIES[category]])
        frroadmesh.board(mesh, width, ROW_HEIGHT, z, bg, edge=sm.WHITE, r=.025)
        side = -1. if turn == 'left' else 1.
        x = side*(width/2.-.185)
        # The arrow consists of two convex parts. This keeps the area around its stem clear.
        for poly in (((-.086, -.015), (.010, -.015), (.010, .015), (-.086, .015)),
                     ((.008, -.051), (.091, 0.), (.008, .051))):
            ink = [(x+side*a, y, z+b) for a, b in poly]
            mesh.face(white, ink if side > 0. else ink[::-1])
        left = -width/2.+(.32 if side < 0. else .11)
        right = width/2.-(.32 if side > 0. else .11)
        if category in SIL_ICONS:
            _sil_icon(mesh, category, left+.088, z)
            left += .20
        frroadmesh.lettering(mesh, name, z, .151, right-left, white=True, x=(left+right)/2., mixed=True)
    top = lower+len(rows)*ROW_STEP
    if camp:
        _camp_plate(mesh, camp, top+.39)
        top += .70
    mesh.box(sm.METAL, (0., .062, (top-.20)/2.), (.044, .045, (top+.20)/2.))


def _town_routes(graph, legs, sites, centre, country_at):
    """Compare competing outgoing streets using the same access search as city exit signs."""
    import frroundaboutservices as city

    points = []
    for site in sites:
        # A church or a public square can front the street while its centre sits well back.
        samples = [ring[::max(1, len(ring)//12)] for ring, _ in site.geometry]
        if not samples:
            samples = [[(site.low + site.high) / 2.]]
        for part in samples:
            for q in part:
                if 25. <= local._length(q-centre) <= BRANCH_REACH_M and country_at(*q, 0.) == 'FR':
                    points.append((site, q))
    if len({s.id for s, _ in points}) < 2:
        return
    votes = {}
    for leave in legs:
        if not leave.allows(True):
            continue
        matches = city._route_matches(graph, leave, points, local_only=True, reach=BRANCH_REACH_M,
                                      max_arms=TOWN_MAX_ARMS)
        for i, cost in matches.items():
            site = points[i][0]
            key = frdestinations.key(site.name)
            exits = votes.setdefault(key, {})
            if leave.key not in exits or cost < exits[leave.key][0]:
                exits[leave.key] = cost, leave, site
    for name, exits in votes.items():
        ranked = sorted(exits.values(), key=lambda row: (row[0], row[1].key))
        cost, leave, site = ranked[0]
        if len(ranked) == 1 or ranked[1][0] - cost >= max(24., .14 * cost):
            yield cost, name, leave, site


def _town_stacks(frame, graph, drawn, sites, clearance, mesh, country_at, records):
    for _, legs in local._decision_legs(graph, clearance.box, branches=local.LOCAL, approaches=TOWN_APPROACHES):
        approaches = [a for a in legs if a.spec.cls in TOWN_APPROACHES and getattr(a.spec, 'urban', False)
                      and a.allows(False) and graph.ids[a.part] in drawn]
        if not approaches:
            continue
        centre = approaches[0].vertex[:2]
        if any(a.ring or a.spec.link for a in graph.arms(centre, 3.)):
            continue
        existing = {frdestinations.key(name) for record in records if 'pos' in record
                    and local._length(centre - record['pos'][:2]) <= 40.
                    for panel in record.get('panels') or () if isinstance(panel, dict)
                    for name in panel.get('names') or ()}
        routes = sorted(_town_routes(graph, legs, sites, centre, country_at), key=lambda row: row[:2])
        for approach in approaches:
            rows = []
            families = set()
            travel = local._incoming_direction(approach)
            for _, name, leave, site in routes:
                family = TOWN_SERVICES[site.category]
                if name in existing or family in families:
                    continue
                turn, _ = local._turn(centre, travel, leave, False)
                if turn not in ('left', 'right'):
                    continue
                rows.append(dict(turn=turn, names=[site.name], source='route', local=True, compact=True))
                families.add(family)
                if len(rows) == TOWN_MAX_PANELS:
                    break
            if len(rows) < 2 or families <= {'shopping', 'parking'}:
                continue
            rows.sort(key=lambda panel: panel['turn'])
            layout = frroadmesh.local_layout(rows, max_base=TOWN_MAX_PANELS)
            line = local._approach_line(graph, approach, stop_at_junction=True)
            mounted = local._position(frame, {}, approach, line, layout[2], clearance, owner_width=2.1)
            if mounted is None:
                continue
            pos, facing, _, distance, _ = mounted
            station, _ = furniture._at(line, np.array([distance]))
            if not np.isfinite(pos).all() or abs(pos[2]-station[0, 2]) > 1.5 or mesh.excluded(pos, layout[2]):
                continue
            frroadmesh.local_direction(mesh, pos, facing, layout)
            clearance.occupied.append((pos[:2], 6., None))
            lat, lon, _ = frame.enu_to_geodetic(*approach.vertex)
            ident = f'town-service/{graph.ids[approach.part]}/{lon:.7f},{lat:.7f}/{approach.sense}'
            yield local._direction_record(ident, 'fr-town-service', layout, pos)


def needs_sources(roads, box):
    """Read services only near a public approach and a possible side street."""
    box = np.asarray(box, float)
    rural = any(spec.kind == 'paved' and spec.cls in APPROACHES and not spec.link
                and not getattr(spec, 'urban', False) for _, spec, _, _ in roads)
    public = [(sp, line) for _, sp, line, _ in roads
              if sp.kind == 'paved' and not sp.link and sp.cls in local.LOCAL and len(line) >= 2]
    town = len(public) >= 2 and any(sp.cls in TOWN_APPROACHES and getattr(sp, 'urban', False) for sp, _ in public)
    if not rural and not town:
        return False
    return any(spec.kind == 'paved' and not spec.link and len(line) >= 2
               and (rural and spec.cls in ACCESS_ROADS or town and spec.cls in local.LOCAL)
               and (_within(line[0], box, JUNCTION_MARGIN_M) or _within(line[-1], box, JUNCTION_MARGIN_M))
               for _, spec, line, _ in roads)


def add(frame, roads, box, mesh, *, country_at, way_ids=None, land_use=(), places=(), ground=None,
        obstacles=None, decks=(), guardrails=(), occupied=(), pavement_rings=(), roundabouts=(), context_roads=(), records=()):
    """Draw one small stack per directed turn with already available evidence."""
    box = np.asarray(box, float)
    if not roads or not any(spec.cls in APPROACHES and not spec.link for _, spec, _, _ in roads):
        return []
    area = box+SOURCE_MARGIN_M*np.array([-1., -1., 1., 1.])
    sites = _sites(frame, (*land_use, *places), area)
    rural = [s for s in sites if s.category in FAMILIES]
    town = [s for s in sites if s.category in TOWN_SERVICES]
    if (len({TOWN_SERVICES[s.category] for s in town}) < 2
            or not any(getattr(sp, 'urban', False) and sp.cls in TOWN_APPROACHES for _, sp, *_ in roads)):
        town = []
    if not town and not rural and not any(_within(_xy(frame, item[3]), box, JUNCTION_MARGIN_M) for item in REVIEWED):
        return []
    drawn = {fid for fid, *_ in roads}
    network = [*roads, *(r for r in context_roads if r[0] not in drawn)]
    graph = local.RoadGraph(network, way_ids or {}, roundabouts)
    groups = list(_main_approaches(graph, _outlets(frame, network, graph, rural, box, country_at), drawn))
    if not groups and not town:
        return []
    pavement = signplacement.pavement([(sp.width/2., line) for _, sp, line, _ in roads]
                                      + [(half, line) for line, half in decks], pavement_rings)
    clear = local.Clearance(box, lambda *p: country_at(*p) == 'FR', pavement,
                            obstacles or signplacement.Context(ground=ground), local.barrier_context(guardrails),
                            [(np.asarray(p)[:2], 6., None) for p in occupied])
    records = list(_town_stacks(frame, graph, drawn, town, clear, mesh, country_at, records)) if town else []
    for arm, choices in groups:
        ordered = sorted(choices.values(), key=lambda item: (FAMILIES[item[1][2]] != 'camping', item[1][1], item[1][0]))
        rows = ordered[:MAX_PANELS]
        width = _width(rows)
        line = local._approach_line(graph, arm)
        mounted = local._position(frame, {}, arm, line, width, clear)
        if mounted is None:
            continue
        pos, facing, _, distance, _ = mounted
        station, _ = furniture._at(line, np.array([distance]))
        if not np.isfinite(pos).all() or abs(pos[2]-station[0, 2]) > 1.5:
            continue
        allowed = {s[3] for _, s in rows if FAMILIES[s[2]] == 'camping'}
        ce = next(iter(allowed)) if len(allowed) == 1 else ''
        _stack(mesh, pos, facing, rows, width, ce)
        clear.occupied.append((pos[:2], 6., None))
        lat, lon, _ = frame.enu_to_geodetic(*arm.vertex)
        ident = f'rural-service/{graph.ids[arm.part]}/{lon:.7f},{lat:.7f}/{arm.sense}'
        records.append(dict(id=ident, kind='fr-rural-service', pos=pos.tolist(), into=facing.tolist(),
                            name=' / '.join(s[1] for _, s in rows),
                            destinations=[{'id': s[0], 'name': s[1], 'turn': turn, 'family': FAMILIES[s[2]], 'category': s[2]}
                                          for turn, s in rows], camp_code=ce))
    return records

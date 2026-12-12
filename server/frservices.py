"""French rest-area advance boards and blue service destinations on exit guides."""
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

import dmath
import dnp
import exitsigns
import frroadmesh
import mapcells
import signlayout
import signmesh as sm
import signshards

SERVICE_NAME = re.compile(r"^aire\s+(?:d(?:e|u|es)\s+|d[’']|pays\b)", re.I)
DISTANCES = (1000, 750, 500, 250)
DATA = Path(__file__).with_name('data') / 'fr_service_areas.json'
APPROACH_DATA = DATA.with_name('fr_service_approaches.json.gz')
FACILITIES = DATA.with_name('fr_service_facilities.json.gz')
VERSION = 8
APPROACH_SAMPLE_M = (0., 12., 24., 36.)
APPROACH_MATCH_M = 4.
ALTERNATES_M = (0, -25, 25, -50, 50)
GUIDE_GAP_M = 60.
SPACING_ALTERNATES_M = (-75, 75, -100, 100)
COUNTDOWN_GROUND_CLEARANCE_M = 1.05
COUNTDOWN_ROAD_CLEARANCE_M = 1.30
STATION_MARGIN_M = 260.  # Adjacent tiles see alternate positions and competing boards before assigning ownership.
SITE_HALO_M = max(DISTANCES) + STATION_MARGIN_M
EXIT_REF = re.compile(r'\d{1,3}(?:\s*(?:[a-z]|bis|ter))?', re.I)
ICONS = {'parking': 'P', 'toilets': 'WC', 'fuel': 'fuel', 'food': 'food', 'information': 'i',
         'charging': 'charging', 'accessible': 'accessible', 'picnic': 'picnic', 'wash': 'wash',
         'lodging': 'lodging', 'coffee': 'coffee', 'truck_parking': 'PL', 'shop': 'shop'}
PANEL_BACK_Y = .025
RAIL_Y = .055
RAIL_HALF_DEPTH = .033


def names(content):
    """Keep posted service names, distinct from French towns such as Aire-sur-la-Lys."""
    explicit = content.get('fr_services', ())
    posted = content.get('fr_full_names') or content.get('names', ())
    values = [*explicit, *(name for name in posted if SERVICE_NAME.match(name))]
    result = {}
    for value in values:
        name = sm.clean(value, False)
        if name:
            result.setdefault(name.casefold(), name)
    return list(result.values())


@lru_cache(maxsize=1)
def version():
    def fingerprint(path):
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        except OSError:
            return None

    return VERSION, fingerprint(DATA), fingerprint(APPROACH_DATA), fingerprint(FACILITIES)


def facility_version():
    """Physical scenery depends on polygon and POI data, not sign positions."""
    return 1, version()[3]


def facility_kind(osm_site, fallback):
    """Keep next-service boards aligned with the same rest/service classification."""
    site = _inventory()[0].get(osm_site)
    return site['kind'] if site else fallback


@lru_cache(maxsize=1)
def _inventory():
    """One facility record per closed OSM site, independent of approach count."""
    try:
        doc = json.loads(gzip.decompress(FACILITIES.read_bytes()))
        if doc['format'] != 1 or not doc['areas']:
            return {}, {}, {}
        # Batch projection once per process. Per-site cell queries would call
        # the native lat/lon kernels thousands of times on the first tile.
        bounds = []
        for site in doc['areas'].values():
            site['icons'] = tuple(site['icons'])
            ring = site['ring'] = np.asarray(site['ring'], float)
            bounds.append((*ring.min(axis=0), *ring.max(axis=0)))
        west, south, east, north = np.asarray(bounds).T
        ranges = mapcells.bbox_ranges(south, west, north, east)
        index = defaultdict(list)
        for ident, x0, x1, y0, y1 in zip(doc['areas'], *ranges):
            for y in range(y0, y1+1):
                for x in range(x0, x1+1):
                    index[mapcells.CellKey(mapcells.ZOOM, x, y)].append(ident)
        # Name matches are tied to a specific snapshot of directed ramps.
        extra = doc['extra_ramps'] if doc['service_sha256'] == version()[1] else {}
        return doc['areas'], dict(index), extra
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return {}, {}, {}


def areas(frame, box):
    """Whole site footprints and primary POIs in local metres, including across tile seams."""
    sites, index, _ = _inventory()
    ids = {ident for cell in mapcells.cells_for_frame_box(frame, box, pad=1.) for ident in index.get(cell, ())}
    west, south, east, north = box
    result = []
    for ident in sorted(ids):
        site = sites[ident]
        ring = exitsigns._xy(frame, site['ring'])
        x0, y0 = ring.min(axis=0)
        x1, y1 = ring.max(axis=0)
        if x1 < west or x0 > east or y1 < south or y0 > north:
            continue
        pois = site['pois']
        xy = exitsigns._xy(frame, [p[1:] for p in pois]) if pois else ()
        result.append(dict(osm_site=ident, name=site['name'], kind=site['kind'], icons=site['icons'], ring=ring,
                           pois=tuple((p[0], x, y) for p, (x, y) in zip(pois, xy))))
    return result


@lru_cache(maxsize=1)
def _catalogue():
    try:
        data = json.loads(DATA.read_bytes())
        if data['format'] != 1:
            return {}, {}
        by_tile, by_ramp = defaultdict(list), {}
        sites, _, extra = _inventory()
        for row in data['sites']:
            ident = row.get('osm_site') or extra.get(str(row['ramp_id']))
            if ident in sites:
                site = sites[ident]
                row.update(osm_site=ident, kind=site['kind'], icons=site['icons'])
            elif 'parking' in row['icons']:
                # Legacy unknown-site rows gained parking before terminal POIs
                # were gathered. Retain the POIs without that synthetic claim.
                row['icons'] = tuple(icon for icon in row['icons'] if icon != 'parking')
            by_ramp[row['ramp_id']] = row
            if 'fallback' in row:
                lon, lat = row['junction']
                by_tile[signshards.tile(lat, lon)].append(row)
        return dict(by_tile), by_ramp
    except (OSError, ValueError, KeyError, TypeError):
        return {}, {}


@lru_cache(maxsize=1)
def _approach_index():
    try:
        doc = json.loads(gzip.decompress(APPROACH_DATA.read_bytes()))
        if doc['format'] == 1 and doc['service_sha256'] == version()[1]:
            return doc['approaches']
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        pass
    return {}


def same_approach(frame, current, historical):
    """A replacement way ID must still match the final directed road to the gore."""
    import furniture

    offsets = np.array(APPROACH_SAMPLE_M)
    sampled = []
    for approach in (current, historical):
        if len(approach) < 2:
            return False
        line = exitsigns._xy(frame, approach)
        arc = furniture._arclen(line)
        if arc[-1] < offsets[-1]:
            return False
        sampled.append(furniture._at(line, arc[-1] - offsets))
    (first, first_travel), (second, second_travel) = sampled
    return (bool(np.all(dnp.norm(first - second, axis=1) <= APPROACH_MATCH_M))
            and bool(np.all(np.sum(first_travel * second_travel, axis=1) >= .94)))


def _matches(frame, extra, row):
    """After matching the exact ramp ID, verify its directed approach."""
    approach = extra.get('approach', ())
    if len(approach) < 2:
        return False
    a, b, point = exitsigns._xy(frame, [*approach[-2:], row['junction']])
    tangent = b - a
    norm = dnp.norm(tangent)
    if norm <= .1 or dnp.norm(b - point) > 80. or dnp.dot(tangent, row['travel']) <= .85 * norm:
        return False
    if set(extra.get('main_ids', ())).intersection(row['main_ids']):
        return True
    historical = row.get('fallback', {}).get('approach') or _approach_index().get(str(row['ramp_id']), ())
    return same_approach(frame, approach, historical)


def _label(original, row):
    label = dict(original)
    if not names(original):
        label['fr_services'] = [row['name']]
    label['fr_service_icons'] = row['icons']
    return label


def enrich(objects, frame, box):
    """Add verified service data to a known exit without replacing its geometry."""
    _, by_ramp = _catalogue()
    result = []
    for obj in objects:
        extra = obj.get('exit', {})
        row = by_ramp.get(extra.get('ramp_id'))
        if row is not None and _matches(frame, extra, row):
            extra = dict(extra, label=_label(extra['label'], row))
            obj = dict(obj, exit=extra)
        result.append(obj)
    return result


def _fallbacks(objects, frame, box):
    by_tile, _ = _catalogue()
    if not by_tile:
        return
    seen = {obj['exit'].get('ramp_id') for obj in objects if obj.get('exit')}
    w, s, e, n = box
    h = SITE_HALO_M
    lat, lon, _ = frame.enu_to_geodetic(np.array([w-h, e+h, w-h, e+h]),
                                        np.array([s-h, s-h, n+h, n+h]), 0.)
    west, east, south, north = min(lon), max(lon), min(lat), max(lat)
    xa, ya = signshards.tile(north, west)
    xb, yb = signshards.tile(south, east)
    for x in range(xa, xb+1):
        for y in range(ya, yb+1):
            for row in by_tile.get((x, y), ()):
                ramp_id = row['ramp_id']
                lon, lat = row['junction']
                if ramp_id in seen or not (west <= lon <= east and south <= lat <= north):
                    continue
                extra = dict(row['fallback'], fr_bundled=True)
                extra['label'] = _label(dict(names=[], ref='', routes=[]), row)
                yield dict(id=-ramp_id, lon=lon, lat=lat, exit=extra)


def icons_for(label):
    return tuple(dict.fromkeys(key for key in label.get('fr_service_icons', ()) if key in ICONS))


def _columns(count):
    return 4 if count > 9 else 3


def size(legend, icons):
    count = sum(key != 'accessible' for key in icons)
    columns = _columns(count)
    rows = (count + columns - 1) // columns
    width = max(3.20 if columns == 4 else 2.55, min(5.6, sm.measure(legend, 'din')[0] * .38 + .5))
    return width, 1.25 + rows * .77 + (.67 if 'accessible' in icons else 0.)


def _plate_icon(mesh, key, x, z, width):
    """Original pictograms on a framed white tile."""
    half, gap = width / 2., sm.PRINT_GAP_M
    y = frroadmesh.BOARD_FACE_Y
    corners = [(x+a, z+b) for a, b in ((-half, -.316), (half, -.316), (half, .316), (-half, .316))]
    front = [(a, y, b) for a, b in corners]
    back = [(a, PANEL_BACK_Y, b) for a, b in corners]
    mesh.face(sm.BLUE, front)
    mesh.face(sm.METAL, back[::-1])
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
        mesh.face(sm.METAL, [front[i], back[i], back[j], front[j]])
    mesh.face(sm.print_ink(sm.WHITE), [(x+a, y-gap, z+b) for a, b in ((-half+.043, -.273), (half-.043, -.273),
                                                                          (half-.043, .273), (-half+.043, .273))])

    def shape(points):
        mesh.face(sm.print_ink(sm.BLACK), [(x+a, y-2*gap, z+b) for a, b in points])

    def bar(a, b, c, d):
        shape(((a, c), (b, c), (b, d), (a, d)))

    if key == 'fuel':
        bar(-.155, .025, -.204, .195)
        bar(.025, .13, -.153, -.11)
        bar(.11, .156, -.155, .106)
        bar(.065, .155, .083, .127)
        mesh.face(sm.print_ink(sm.WHITE), [(x+a, y-3*gap, z+b) for a, b in ((-.117, .040), (-.012, .040),
                                                                             (-.012, .145), (-.117, .145))])
    elif key == 'coffee':
        shape(((-.112, -.113), (.016, -.113), (.056, -.068), (.070, .052), (-.174, .052), (-.155, -.073)))
        bar(-.184, .156, -.162, -.129)
        bar(.048, .163, .012, .047)
        bar(.130, .163, -.059, .023)
        bar(.047, .152, -.076, -.045)
        for at in (-.110, -.026):
            shape(((at, .090), (at+.025, .090), (at+.043, .126), (at+.018, .126)))
            shape(((at+.018, .126), (at+.043, .126), (at+.019, .163), (at-.006, .163)))
            shape(((at-.006, .163), (at+.019, .163), (at+.031, .201), (at+.005, .201)))
    elif key == 'charging':
        shape(((-.04, .22), (.12, .22), (.04, .035), (-.102, .035)))
        shape(((-.065, .074), (.137, .074), (.038, -.082), (-.142, -.082)))
        shape(((-.047, -.04), (.07, -.04), (-.087, -.217)))
    elif key == 'food':
        bar(-.115, -.062, -.19, .08)
        bar(-.167, -.010, .045, .089)
        for q in (-.158, -.103, -.050):
            bar(q, q+.025, .07, .192)
        bar(.074, .126, -.19, .15)
        shape(((.037, .0), (.126, .0), (.126, .198), (.078, .161)))
    elif key == 'picnic':
        bar(-.175, .175, .093, .154)
        bar(-.207, .207, -.048, -.003)
        shape(((-.113, .1), (-.065, .1), (-.119, -.152), (-.172, -.152)))
        shape(((.065, .1), (.113, .1), (.172, -.152), (.119, -.152)))
    elif key == 'wooded_picnic':
        shape(((-.245, -.023), (-.041, -.023), (-.142, .154)))
        shape(((-.211, .098), (-.073, .098), (-.142, .217)))
        bar(-.165, -.121, -.206, -.023)
        bar(.015, .216, .022, .060)
        bar(-.006, .234, -.098, -.065)
        shape(((.053, .023), (.089, .023), (.063, -.189), (.021, -.189)))
        shape(((.141, .023), (.177, .023), (.210, -.189), (.169, -.189)))
    elif key == 'viewpoint':
        origin = np.array([0., -.143])
        for angle in np.linspace(.19, dmath.pi-.19, 7):
            apex = origin + .093*np.array([dmath.cos(angle), dmath.sin(angle)])
            tips = [origin + .34*np.array([dmath.cos(a), dmath.sin(a)]) for a in (angle-.072, angle+.072)]
            shape([apex, *tips])
        shape([origin + .057*np.array([dmath.cos(a), dmath.sin(a)])
               for a in np.linspace(0., 2*dmath.pi, 17, endpoint=False)])
    elif key == 'exhibition':
        bar(-.216, .216, .151, .194)
        bar(-.216, .216, -.123, -.080)
        bar(-.216, -.174, -.08, .151)
        bar(.174, .216, -.08, .151)
        bar(-.152, -.108, -.216, -.123)
        bar(.108, .152, -.216, -.123)
        bar(-.122, .121, .070, .101)
        bar(-.122, .080, .013, .045)
        bar(-.122, .110, -.044, -.012)
    elif key == 'coach':
        shape(((-.24, -.106), (.231, -.106), (.231, .067), (.173, .140), (-.24, .140)))
        bar(-.181, -.106, -.167, -.106)
        bar(.106, .181, -.167, -.106)
        light = sm.print_ink(sm.WHITE)
        for left, right in ((-.209, -.107), (-.078, .024), (.053, .156)):
            cutout = ((left, .013), (right, .013), (right, .106), (left, .106))
            mesh.face(light, [(x+a, y-3*gap, z+b) for a, b in cutout])
    elif key == 'lodging':
        bar(-.188, -.141, -.15, .16)
        bar(-.14, .189, -.058, .050)
        bar(.144, .189, -.15, -.057)
        bar(-.122, -.035, .057, .103)
        bar(-.016, .157, .048, .086)
    elif key == 'accessible':
        angles = np.linspace(0., 2.*dmath.pi, 15)
        for a, b in zip(angles[:-1], angles[1:]):
            shape([(-.047+r*dmath.cos(t), -.078+r*dmath.sin(t)) for t, r in
                   ((a, .13), (b, .13), (b, .093), (a, .093))])
        bar(-.050, .013, .117, .185)
        bar(-.071, -.023, .004, .127)
        bar(-.041, .117, -.005, .039)
        shape(((.082, .031), (.132, .041), (.179, -.102), (.126, -.101)))
    elif key == 'shop':
        shape(((-.18, -.18), (.18, -.18), (.15, .07), (-.15, .07)))
        bar(-.09, -.055, .07, .17)
        bar(.055, .09, .07, .17)
        bar(-.09, .09, .17, .20)
    elif key == 'wash':
        for a in (-.123, -.041, .041, .123):
            shape(((a-.025, .11), (a+.025, .11), (a, .025)))
        bar(-.13, .13, -.143, -.033)
        shape(((-.10, -.043), (.10, -.043), (.060, .00), (-.060, .00)))
    else:
        mesh.text(ICONS[key], z, y-2*gap, .31, width-.15, x_offset=x, uppercase=False, centre_ink=True, printed=True)


def _mount(mesh, z, width):
    for height in (z-.17, z+.17):
        mesh.box(sm.METAL, (0., RAIL_Y, height), (width / 2., RAIL_HALF_DEPTH, .027))


def draw(mesh, sign):
    """Two blue text bands, compact white amenity tiles and ground-based uprights."""
    label, icons = sign['service'], sign['icons']
    width, height = sign['width'], sign['height']
    base = sign['bottom'] - sign['centre'][2]
    mesh.transform(sign['centre'], sign['travel'])
    top = base + height
    posts = tuple(offset * width for offset in sign['post_offsets'])
    post_span = 2. * (max(map(abs, posts)) + .055)
    if 'accessible' in icons:
        centre = top-.30
        _plate_icon(mesh, 'accessible', 0., centre, .68)
        _mount(mesh, centre, .64)
        low, high = top-.82, centre+.18
        mesh.box(sm.METAL, (0., RAIL_Y+.03, (low+high)/2.), (.045, .039, (high-low)/2.))
        top -= .67
    for index, text in enumerate((label, sign['distance'])):
        centre = top-.28
        frroadmesh.board(mesh, width, .56, centre, sm.BLUE, back_y=PANEL_BACK_Y)
        _mount(mesh, centre, max(post_span, width-.10))
        ref = sign.get('exit_ref', '') if index else ''
        if ref:
            mesh.text('Sortie ' + ref, centre, frroadmesh.LETTERING_Y, .22, width*.41, x_offset=-width*.23,
                      white=True, uppercase=False, font_key='din', centre_ink=True, printed=True)
        text_width = width*.43 if ref else width-.18
        mesh.text(text, centre, frroadmesh.LETTERING_Y, .31, text_width, x_offset=width*.23 if ref else 0.,
                  white=True, uppercase=False,
                  font_key='din', centre_ink=True, printed=True)
        top -= .625
    regular = [key for key in icons if key != 'accessible']
    columns = _columns(len(regular))
    for i in range(0, len(regular), columns):
        row = regular[i:i+columns]
        panel_width = min(.94, (width-.13)/len(row))
        centre = top-.34
        span = len(row) * panel_width + (len(row)-1) * .035
        _mount(mesh, centre, max(post_span, span-.06))
        for j, key in enumerate(row):
            x = (j-(len(row)-1)/2.) * (panel_width + .035)
            _plate_icon(mesh, key, x, centre, panel_width)
        top -= .77
    for x, ground in zip(posts, sign['bases']):
        low = ground - sign['centre'][2] - .24
        high = base + height - (.72 if 'accessible' in icons else .07)
        mesh.box(sm.METAL, (x, .11, (low+high)/2.), (.065, .071, (high-low)/2.))


def _sightline_gap(sign, other):
    direction = np.asarray(sign['travel'])
    if dnp.dot(direction, other['travel']) < .94:
        return float('inf')
    delta = np.asarray(sign['centre'][:2])-other['centre'][:2]
    along = abs(dnp.dot(delta, direction))
    if along >= GUIDE_GAP_M:
        return float('inf')
    a, b = sign.get('road_point'), other.get('road_point')
    if a is not None and b is not None:
        delta, reach = np.asarray(a[:2])-b[:2], 6.
    else:
        reach = 12.
    return along if abs(dnp.dot(delta, [direction[1], -direction[0]])) < reach else float('inf')


def sightline_conflict(sign, other):
    """Keep consecutive independently read signs apart on the same approach."""
    return _sightline_gap(sign, other) < GUIDE_GAP_M


def _fuel_guide(extra):
    label = extra['label']
    legends = label.get('fr_full_names') or label.get('names', ())
    return (len(legends) == 1 and re.sub(r'[\s-]+', ' ', sm.clean(legends[0], False).casefold()) == 'station service')


def space_guide_stations(frame, objects, area):
    """Separate stand-alone fuel and city guides on their shared directed approach."""
    import frmotorway_layout

    ordinary = frmotorway_layout.ADVANCE_STATIONS
    rows = [(o['id'], e) for o in objects if (e := o.get('exit')) and exitsigns.sign_style(e['label']) == 'exit']
    fuel_ids = {i for i, e in rows if _fuel_guide(e) and 'fr_advance_only_m' not in e}
    if not fuel_ids:
        return {}
    shared_ways = set().union(*(e['main_ids'] for i, e in rows if i in fuel_ids))
    pad = GUIDE_GAP_M + max(SPACING_ALTERNATES_M)
    x0, y0, x1, y1 = np.asarray(area) + np.array([-pad, -pad, pad, pad])
    paths = []
    for oid, extra in rows:
        ways = set(extra['main_ids'])
        if ways.isdisjoint(shared_ways):
            continue
        path = exitsigns._xy(frame, extra['approach'])
        end = exitsigns._station(path, 1e12)
        if end is None or path[:, 0].max() < x0 or path[:, 0].min() > x1 or path[:, 1].max() < y0 or path[:, 1].min() > y1:
            continue
        distances = (extra['fr_advance_only_m'],) if 'fr_advance_only_m' in extra else ordinary
        movable = not extra.get('fr_reference') and 'fr_advance_only_m' not in extra
        paths.append((oid, ways, path, end[2], distances, movable))

    def station(source, metres):
        oid, ways, path, length, *_ = source
        if length < metres + 20.:
            return None
        q, travel, _ = exitsigns._station(path, length-metres)
        if x0 <= q[0] < x1 and y0 <= q[1] < y1:
            return oid, ways, dict(centre=q, road_point=q, travel=travel)
        return None

    def conflicts(candidate, others):
        oid, ways, sign = candidate
        return any(other_id != oid and not ways.isdisjoint(other_ways) and sightline_conflict(sign, other)
                   for other_id, other_ways, other in others)

    fuel = [source for source in paths if source[0] in fuel_ids]
    cities = [source for source in paths if source[0] not in fuel_ids]
    # Preserve the fixed junction and gore. Adjust advance notices on either
    # side only when an exact source route and directed proximity agree.
    fuel_fixed = [point for source in fuel for d in (0., exitsigns.DECISION_M)
                  if (point := station(source, d)) is not None]
    city_fixed = [point for source in cities if len(source[4]) == len(ordinary)
                  if (point := station(source, exitsigns.DECISION_M)) is not None]
    overrides = {}

    def planned(source, other):
        oid, *_, distances, movable = source
        accepted, revised = [], []
        for metres in distances:
            point = station(source, metres)
            if point is not None and movable and conflicts(point, other):
                for shift in (*ALTERNATES_M[1:], *SPACING_ALTERNATES_M):
                    replacement = station(source, metres+shift)
                    if replacement is not None and not conflicts(replacement, other):
                        point, metres = replacement, metres+shift
                        break
            if point is not None:
                accepted.append(point)
            revised.append(metres)
        if tuple(revised) != distances:
            overrides[oid] = tuple(revised)
        return accepted

    city_stations = [point for source in cities for point in planned(source, fuel_fixed)]
    for source in fuel:
        planned(source, [*city_fixed, *city_stations])
    return overrides


def placements(frame, objects, context, box, elev, chunks, left_hand, occupied):
    """Lay out a countdown on each directed service approach before assigning tile ownership."""
    import euguardrails

    placed = None
    objects = tuple(objects)
    result = []
    seen = set()
    x0, y0, x1, y1 = box
    margin = STATION_MARGIN_M
    area = (x0-margin, y0-margin, x1+margin, y1+margin)
    shortest_offset = min(ALTERNATES_M)
    for obj in (*objects, *_fallbacks(objects, frame, box)):
        extra = obj.get('exit')
        if not extra or extra.get('fr_advance_only_m') is not None:
            continue
        ramp_id = extra.get('ramp_id', obj['id'])
        if ramp_id in seen:
            continue
        label = extra['label']
        legends = names(label)
        if not legends:
            continue
        path = exitsigns._xy(frame, extra['approach'])
        approach = exitsigns._station(path, 1e12)
        if approach is None:
            continue
        stations = []
        for distance in DISTANCES:
            if approach[2] < distance + shortest_offset + 20.:
                continue
            point, _, _ = exitsigns._station(path, approach[2] - distance)
            if area[0] <= point[0] < area[2] and area[1] <= point[1] < area[3]:
                stations.append(distance)
        if not stations:
            continue
        seen.add(ramp_id)
        legend = legends[0]
        icons = icons_for(label)
        dimensions = size(legend, icons)
        ref = sm.clean(label.get('ref') or '', False)
        ref = ref if EXIT_REF.fullmatch(ref) else ''
        pavements, mains = exitsigns.source_pavements(frame, obj, context, left_hand)
        tags = extra.get('main_tags', {})
        main_classes = exitsigns.MAIN_CLASSES
        if exitsigns.is_expressway(tags):
            main_classes = (*main_classes, *exitsigns.EXPRESSWAY_CLASSES)
        for distance in stations:
            guide_blocked = False
            best, best_gap = None, -1.
            for offset in (*ALTERNATES_M, *SPACING_ALTERNATES_M):
                if abs(offset) > 50 and not guide_blocked:
                    break
                at = distance+offset
                if approach[2] < at + 20.:
                    continue
                posted = at if guide_blocked else distance
                choices = exitsigns.place(frame, [obj], (), area, elev, chunks, left_hand, False,
                                          pavements=pavements, ramp_mains=mains, advance_only=True,
                                          advance_stations=((at, f'{posted} m'),), roadside_side=1,
                                          ground_clearance=COUNTDOWN_GROUND_CLEARANCE_M,
                                          profile=lambda *_: dimensions, main_classes=main_classes,
                                          french_shoulder=True, shoulder_road_clearance=COUNTDOWN_ROAD_CLEARANCE_M)
                if not choices:
                    continue
                sign, = choices
                if euguardrails.country_at(frame, sign['centre']) != 'FR':
                    continue
                if placed is None:
                    placed = list(occupied() if callable(occupied) else occupied)
                gap = min((_sightline_gap(sign, other) for other in placed), default=float('inf'))
                guide_blocked |= gap < GUIDE_GAP_M
                if any(signlayout.overlap(sign, other) for other in placed):
                    continue
                if gap > best_gap:
                    best, best_gap = sign, gap
                if gap >= GUIDE_GAP_M:
                    break
            if best is not None:
                sign = dict(best, service=legend, icons=icons, exit_ref=ref)
                placed.append(sign)
                if signlayout.owns(box, sign):
                    result.append(sign)
    return result


def mesh(placements, origin):
    shape = sm.Mesh(origin)
    for sign in placements:
        draw(shape, sign)
    return (np.asarray(shape.p), np.asarray(shape.t), np.asarray(shape.uv), sm.MATERIALS,
            np.asarray(shape.tm)) if shape.t else None


def build(frame, objects, context, box, elev, chunks, left_hand, occupied, origin):
    return mesh(placements(frame, objects, context, box, elev, chunks, left_hand, occupied), origin)

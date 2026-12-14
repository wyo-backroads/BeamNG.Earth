"""Mapped French roadside signs, matched to the driven carriageway."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

import dnp
import frlocaldirections as local
import frprioritywarning
import frradioplaques
import frregulatorymesh
import frroadmesh
import frwarningart
import furniture
import geotiles
import mapgeom
import signmesh as sm
import signplacement
import signshards


DATA = Path(__file__).with_name('data') / 'fr_regulatory_signs.json.gz'
RADIO_DATA = DATA.with_name('fr_radio_signs.json.gz')
PRIORITY_ENDS = DATA.with_name('fr_priority_ends.json.gz')
CYCLE_DATA = DATA.with_name('fr_cycle_signs.json.gz')
WINTER_DATA = DATA.with_name('fr_winter_signs.json.gz')
WINTER_PASSES = DATA.with_name('fr_winter_passes.json.gz')
WINTER_ZONES = DATA.with_name('fr_winter_zones.json.gz')
WINTER_CHAIN = DATA.with_name('fr_winter_chain_sections.json.gz')
STREET_RESTRICTIONS = DATA.with_name('fr_street_restrictions.json.gz')
HALO_M = 22.
WINTER_WARNING_CLEARANCE_M = 55.
PASS_WAY_REMAP_M = 2.5
PASS_STATION_OFFSETS_M = (6., -6., 13., -13.)
ICE_CODES = frozenset(('A4',))
CHAIN_CODES = frozenset(('B26', 'B44'))
ZONE_CODES = frozenset(('B58', 'B59'))
WINTER_CODES = ICE_CODES | CHAIN_CODES | ZONE_CODES
PRIORITY_END_CODES = frozenset(('AB7',))
CYCLE_INFORMATION = frozenset(('C113', 'C114'))
REMAP_CODES = PRIORITY_END_CODES | CYCLE_INFORMATION | {'B9B'}
PASS_CLASSES = frozenset(('primary', 'secondary', 'tertiary', 'unclassified'))
TAG_SIDES = {'forward': 1, 'backward': -1}
DIRECTED_TAGS = ('traffic_sign:forward', 'traffic_sign:backward')
TAG_SPLIT = re.compile(r'[;,](?![^\[\]()]*[\])])')
TOKEN = re.compile(r'([A-Z0-9]+(?:-[0-9]+)?)(?:\[([^\[\]]+)\]|\(([^()]+)\))?')
LENGTH = re.compile(r'([1-9]\d{0,4}(?:[.,]\d{1,2})?)\s*(KM|M)?')
DRIVABLE = frozenset(('paved', 'cobble', 'gravel', 'dirt', 'sand'))
NUMERIC = frregulatorymesh.SPEED_CODES | {'C4A', 'C4B'}
PARKING = frozenset(('B6A1', 'B6A2', 'B6A3', 'B6D'))
PARALLEL_EXTENTS = frozenset(('M8D', 'M8E', 'M8F'))
EXTENT_LENGTHS = frozenset(('M8A', 'M8C', 'M8D', 'M8E'))
# Shared crossing / cycle sign planners can emit these elsewhere already.
OWNED_BY_STREET_SIGNS = frozenset(('C6', 'C20A'))
METRIC = frozenset(('M1', 'M2'))
WINTER_PERIOD = ('M11B1', 'du 01/11 au 31/03')
WINTER_LEGENDS = {
    'A4': {'VERGLAS FREQUENT': 'VERGLAS FRÉQUENT', 'RISQUE DE VERGLAS': 'RISQUE DE VERGLAS'},
    'B26': {'EN CAS DE NEIGE OU DE VERGLAS': 'EN CAS DE NEIGE OU DE VERGLAS',
             'SUR ROUTES ENNEIGEES': 'SUR ROUTES ENNEIGÉES',
             'CHAINES A NEIGE OBLIGATOIRES': 'CHAÎNES À NEIGE OBLIGATOIRES',
             'PNEUS NEIGE ADMIS': 'PNEUS NEIGE ADMIS'},
    'B58': {'RAPPEL': 'RAPPEL',
             "SUR L'ENSEMBLE DU DEPARTEMENT": "SUR L’ENSEMBLE DU DÉPARTEMENT"},
}
_WINTER_LINES = {
    'VERGLAS FRÉQUENT': ('VERGLAS', 'FRÉQUENT'),
    'EN CAS DE NEIGE OU DE VERGLAS': ('EN CAS DE NEIGE', 'OU', 'DE VERGLAS'),
    'SUR ROUTES ENNEIGÉES': ('SUR ROUTES', 'ENNEIGÉES'),
    'CHAÎNES À NEIGE OBLIGATOIRES': ('CHAÎNES À NEIGE', 'OBLIGATOIRES'),
    "SUR L’ENSEMBLE DU DÉPARTEMENT": ('SUR L’ENSEMBLE', 'DU DÉPARTEMENT'),
}
_ASCII_LEGEND = str.maketrans({'É': 'E', 'È': 'E', 'À': 'A', 'Î': 'I', '’': "'"})


@dataclass(frozen=True)
class Face:
    code: str
    speed: int | None = None
    plate: tuple | None = None
    extent: tuple | None = None
    frequency: str | None = None


@dataclass(frozen=True)
class Site:
    ident: str
    xy: tuple
    faces: tuple
    side: int = 0
    bearing: float | None = None
    way: int | None = None
    inferred: bool = False


def _renderer(code):
    if code in OWNED_BY_STREET_SIGNS:
        return None
    if code in frregulatorymesh.CODES:
        return frregulatorymesh
    import frwarningsmesh

    return frwarningsmesh if code in frwarningsmesh.CODES else None


def _winter_legend(value):
    return sm.clean(value).translate(_ASCII_LEGEND)


def _is_winter_period(value):
    return not value or _winter_legend(value) in ('DU 01/11 AU 31/03', '01/11-31/03', '01/11 AU 31/03',
                                                'DU 1ER NOVEMBRE AU 31 MARS', 'DU 1 NOVEMBRE AU 31 MARS')


def _plate(code, supplement, value):
    length = LENGTH.fullmatch((value or '').strip())
    if length and (supplement in METRIC or (code in PARKING and supplement in EXTENT_LENGTHS)):
        number, unit = length.groups()
        return supplement, number.replace('.', ',')+' '+(unit or 'M').lower()
    if supplement == 'M6A' and code in PARKING and _winter_legend(value) in ('', 'FOURRIERE'):
        return supplement, ''
    if (code in PARKING and supplement in frregulatorymesh.PARKING_EXTENTS
            and (not value or (supplement == 'M8A' and value.strip() == 'UP'))):
        return supplement, ''
    if code == 'A13A' and supplement in ('M9', 'M9Z') and _winter_legend(value) == 'ECOLE':
        return 'M9Z', 'ÉCOLE'
    if code == 'CE22' and supplement in ('M9', 'M9Z') and (label := frradioplaques.legend(value)):
        return 'M9Z', label
    if supplement in ('M9', 'M9Z') and (legend := WINTER_LEGENDS.get(code, {}).get(_winter_legend(value))):
        return 'M9Z', legend
    return None


def _faces(text):
    """Read ordered French signs and any supported supplementary plate."""
    groups = []
    for word in TAG_SPLIT.split(str(text).upper()):
        raw = word.strip()
        raw = raw.removeprefix('FR:')
        if raw.startswith(('[', '(')) and groups:
            # Free-text exemptions belong to the preceding sign. Applying
            # its restriction without the omitted qualification changes it.
            groups[-1][2].append(('', None))
            continue
        token = TOKEN.fullmatch(raw)
        if token is None:
            if groups and re.match(r'M[1-9]', raw):
                groups[-1][2].append(('', None))
            continue
        code, square, round_ = token.groups()
        value = square or round_
        if code.startswith('M'):
            if groups:
                groups[-1][2].append((code, value))
        else:
            groups.append((code, value, []))
    rows = []
    for code, value, plates in groups:
        # C18 is consumed only by the complementary passage planner.
        if code != 'C18' and _renderer(code) is None:
            continue
        speed = frequency = None
        if code in NUMERIC:
            if not (value and value.isascii() and value.isdigit() and 5 <= int(value) <= 130):
                continue
            speed = int(value)
        elif code == 'CE22' and value:
            match = re.fullmatch(r'\s*(?:FM\s*)?(\d{2,3})(?:[.,](\d))?\s*(?:MHZ)?\s*', value)
            if match is None:
                continue
            mhz = float(f'{match[1]}.{match[2] or 0}')
            if not 87.5 <= mhz <= 108.:
                continue
            frequency = f'{mhz:.1f}'
        elif value and not (code == 'B58' and _is_winter_period(value)):
            continue
        if code == 'B58':
            # The official winter dates are drawn on every entry/reminder board.
            plates = [(supp, text) for supp, text in plates if supp != 'M11B1' or not _is_winter_period(text)]
        plate = extent = None
        if plates:
            parsed = [_plate(code, supplement, value) for supplement, value in plates]
            if None in parsed:
                continue
            if len(parsed) == 1:
                plate = parsed[0]
            elif len(parsed) == 2 and ('M6A', '') in parsed:
                plate = ('M6A', '')
                extent = parsed[1] if parsed[0] == plate else parsed[0]
                if extent[0] not in frregulatorymesh.PARKING_EXTENTS:
                    continue
            else:
                continue
        face = Face(code, speed, plate, extent, frequency)
        if face not in rows:
            rows.append(face)
    return tuple(rows)


def _directions(tags):
    # Explicit per-direction sign lists describe a way-relative installation.
    # A numeric direction on a freestanding sign describes the front of its face.
    directions = {}
    for key, side in zip(DIRECTED_TAGS, TAG_SIDES.values()):
        if names := _faces(tags.get(key, '')):
            directions[(side, None)] = names
    if names := _faces(tags.get('traffic_sign', '')):
        direct = str(tags.get('traffic_sign:direction', tags.get('direction', ''))).strip().lower()
        if ';' in direct and all(face.code == 'CE22' for face in names):
            bearings = [frprioritywarning._bearing(value.strip()) for value in direct.split(';')]
            if all(bearing is not None for bearing in bearings):
                directions.update({(0, bearing): names for bearing in bearings})
            return directions
        side = TAG_SIDES.get(direct, 0)
        bearing = frprioritywarning._bearing(direct)
        if not direct or side or bearing is not None:
            if not directions or (side or bearing is not None) and (side, bearing) not in directions:
                directions[(side, bearing)] = names
    # Never discard a live exception, vehicle scope or time condition and
    # retain the unconditional prohibition underneath it.
    if any('conditional' in k or k in ('except', 'opening_hours', 'vehicle', 'access') for k in tags):
        scoped = PARKING | {'B2A', 'B2B', 'B15', 'C18', 'B33'}
        directions = {k: faces for k, v in directions.items()
                      if (faces := tuple(face for face in v if face.code not in scoped))}
    return directions


def _source_rows(source, inferred, allowed=ICE_CODES):
    rows = []
    for ident, lon, lat, tags, way in source['sites']:
        x, y = lon / 1.e7, lat / 1.e7
        ident = str(ident)
        if not inferred and not ident.startswith('n'):
            ident = 'n'+ident
        for (side, bearing), faces in _directions(tags).items():
            if inferred:
                if way is None or bearing is None:
                    continue
                # Source rules keep the heuristic pass warnings separate from
                # the prescribed winter zones and the reviewed chain sections.
                faces = tuple(face for face in faces if face.code in allowed and
                              (face.code != 'B26' or face.plate in (('M9Z', 'SUR ROUTES ENNEIGÉES'),
                                                                   ('M9Z', 'EN CAS DE NEIGE OU DE VERGLAS'))))
            if faces:
                rows.append((ident, (x, y), faces, side, bearing, way, inferred))
    return rows


@lru_cache(maxsize=1)
def _bundle():
    buckets = defaultdict(list)
    digests = []
    sources = ((DATA, None), (RADIO_DATA, None), (STREET_RESTRICTIONS, None), (WINTER_DATA, None), (CYCLE_DATA, None),
               (PRIORITY_ENDS, PRIORITY_END_CODES),
               (WINTER_PASSES, ICE_CODES), (WINTER_ZONES, ZONE_CODES), (WINTER_CHAIN, CHAIN_CODES | ICE_CODES))
    for path, allowed in sources:
        try:
            content = path.read_bytes()
            source = json.loads(gzip.decompress(content))
            if not isinstance(source, dict) or source.get('format') != 1:
                continue
            rows = _source_rows(source, inferred=allowed is not None, allowed=allowed)
        except (OSError, ValueError, TypeError, KeyError, EOFError):
            continue
        digests.append(hashlib.sha256(content).hexdigest())
        for row in rows:
            lon, lat = row[1]
            buckets[signshards.tile(lat, lon)].append(row)
    version = (hashlib.sha256(''.join(digests).encode('ascii')).hexdigest()[:16] if len(digests) > 1
               else digests[0][:16] if digests else None)
    return dict(buckets), version


def version():
    return frwarningart.SIGNATURE + ':regulatory-cycle-priority:' + (_bundle()[1] or 'no-mapped-regulatory-index')


def _in_frame(frame, rows):
    if not rows:
        return []
    lon, lat = np.array([r[1] for r in rows]).T
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    return [Site(ident, (float(a), float(b)), faces, side, bearing, way, inferred)
            for a, b, (ident, _, faces, side, bearing, way, inferred) in zip(x, y, rows)]


def nearby(frame, box, halo=HALO_M):
    """Return dated exact sign nodes within the mounting halo."""
    buckets = _bundle()[0]
    if not buckets:
        return []
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-halo, x0-halo, x1+halo, x1+halo]),
                                        np.array([y0-halo, y1+halo, y0-halo, y1+halo]), 0.)
    south, north = min(lat), max(lat)
    west, east = min(lon), max(lon)
    xa, ya = signshards.tile(north, west)
    xb, yb = signshards.tile(south, east)
    return _in_frame(frame, [row for a in range(xa, xb+1) for b in range(ya, yb+1)
                             for row in buckets.get((a, b), ())
                             if west <= row[1][0] <= east and south <= row[1][1] <= north])


def _mapped_rows(feats):
    from shelters import _tags

    cached = feats.__dict__.get('_fr_regulatory_nodes')
    if cached is not None:
        return cached
    rows = []
    source = feats.attrs.get('src_record', feats.ids)
    raw = feats.attrs.get('tags')
    if raw is not None:
        for i in np.flatnonzero(feats.kind == mapgeom.POINT):
            if 'traffic_sign' not in str(raw[i]):
                continue
            parts = feats.parts(int(i))
            if not parts or not parts[0] or len(parts[0][0]) != 1:
                continue
            ident = str(source[i]).partition('@')[0]
            if not re.fullmatch(r'n\d+', ident):
                ident = str(feats.ids[i])
            lonlat = tuple(map(float, parts[0][0][0, :2]))
            for (side, bearing), faces in _directions(_tags(feats, int(i))).items():
                rows.append((ident, lonlat, faces, side, bearing, None, False))
    feats.__dict__['_fr_regulatory_nodes'] = rows
    return rows


def mapped(frame, cells):
    """Use explicit live sign tags from the already-read infrastructure."""
    rows = {}
    for features in cells:
        for row in _mapped_rows(features):
            rows[(row[0], row[3], row[4])] = row
    return _in_frame(frame, tuple(rows.values()))


def _road_candidates(roads):
    return [(fid, spec, line, line[:, :2].min(0), line[:, :2].max(0)) for fid, spec, line, _ in roads
            if spec.kind in DRIVABLE and len(line) > 1]


def _match(site, roads, way_ids, parallel=False):
    at = np.asarray(site.xy)
    best = []
    codes = {face.code for face in site.faces}
    chain_section = site.inferred and bool(codes & CHAIN_CODES)
    priority_end = site.inferred and codes == PRIORITY_END_CODES
    for fid, spec, line, lo, hi in roads:
        exact = site.way is None or site.way == way_ids.get(fid)
        # Remap rare explicit signs across GERS splits only with absolute facing
        # or a one-way carriageway. A bare two-way road can reverse its axis.
        directed_remap = bool(codes & REMAP_CODES) and (site.bearing is not None or spec.oneway)
        if not exact and not (site.inferred or directed_remap):
            continue
        good_class = spec.cls in PASS_CLASSES or chain_section and spec.cls == 'trunk'
        if priority_end:
            good_class = spec.cls in PASS_CLASSES | {'trunk', 'residential', 'living_street'}
        if site.inferred and (not good_class or spec.kind != 'paved' or getattr(spec, 'link', False)):
            continue
        # A centreline pin can survive an Overture way merge or split when
        # there is a single nearby alignment in the signed direction.
        reach = min(15., spec.width/2 + 5.) if exact else PASS_WAY_REMAP_M
        if ((at < lo-reach) | (at > hi+reach)).any():
            continue
        station, point, axis, distance = frprioritywarning._course(line, at)
        if distance > reach:
            continue
        total = float(furniture._arclen(line)[-1])
        for sense in (spec.dir,) if spec.oneway else (-1, 1):
            travel = axis * sense
            if not sense:
                continue
            right = local._right(travel)
            offset = float(dnp.dot(at-point[:2], right))
            if parallel:
                if abs(offset) < 1.1 or (offset < 0. and not spec.oneway and not site.side):
                    continue
                into = right if offset > 0. else -right
            else:
                explicit = bool(site.side or site.bearing is not None)
                if (offset < -1.0 and not explicit) or (not explicit and not spec.oneway and offset < 1.10):
                    continue
                into = travel
            if not frprioritywarning._direction(site, into, sense):
                continue
            # A sign at the start of a way legitimately has no road behind
            # it on this line. The projected point still identifies the post.
            eyes, _ = furniture._at(line, np.clip(station-sense*np.array([12., 22.]), 0., total))
            best.append((not exact, float(distance), str(fid), spec, point, travel, offset, eyes[:, :2], line, station, sense))
    if not best:
        return None
    best.sort(key=lambda row: row[:3])
    remapped, distance, _, spec, point, travel, offset, eyes, line, station, sense = best[0]
    for other_remapped, gap, _, _, other, direction, *_ in best[1:]:
        if remapped != other_remapped or gap-distance >= 1.15:
            break
        if dnp.norm(point[:2]-other[:2]) > 1.1 or dnp.dot(travel, direction) < .96:
            return None
    return spec, point, travel, offset, eyes, line, station, sense


def _post_locations(site, road, travel, eyes, line, station, sense, edge, side, near):
    yield road, travel, eyes, near
    if not site.inferred:
        return
    end = float(furniture._arclen(line)[-1])
    for delta in PASS_STATION_OFFSETS_M:
        s = station+delta*sense
        if 0. <= s <= end:
            (p,), (axis,) = furniture._at(line, np.array([s]))
            into = axis*sense
            if dnp.dot(travel, into) >= .90:
                front, _ = furniture._at(line, np.clip(s-sense*np.array([12., 22.]), 0., end))
                yield p, into, front[:, :2], max(edge, side*dnp.dot(np.asarray(site.xy)-p[:2], local._right(into)))


def _draw_plate(mesh, width, height, plate):
    kind, text = plate
    if kind == 'M9Z' and (top := frradioplaques.draw(mesh, text, height, width)) is not None:
        return top + .035
    if kind == 'M6A' or kind in frregulatorymesh.PARKING_EXTENTS:
        return frregulatorymesh.parking_plate(mesh, width, height, kind, text)
    lines = _WINTER_LINES.get(text, (text,))
    winter = kind in ('M9Z', 'M11B1')
    blue = kind == 'M9Z' and text == 'EN CAS DE NEIGE OU DE VERGLAS'
    plate_w = max(.47, width*(.90 if winter else .70))
    plate_h = .228 + .080*(len(lines)-1)
    z = height+plate_h/2
    bg, border = (sm.BLUE, sm.WHITE) if blue else (sm.WHITE, sm.BLACK)
    frroadmesh.board(mesh, plate_w, plate_h, z, bg, border, r=.026)
    for i, line in enumerate(lines):
        frroadmesh.lettering(mesh, line, z+.047*(len(lines)-1-2*i), .143 if len(lines) == 1 else .080,
                             plate_w-(.13 if winter else .17), mixed=True, white=blue)
    if kind == 'M2':
        for x in (-plate_w/2+.055, plate_w/2-.055):
            y = frroadmesh.LETTERING_Y
            colour = sm.print_ink(sm.BLACK)
            mesh.face(colour, [(x-.020, y, z+.020), (x+.020, y, z+.020), (x, y, z+.064)])
            mesh.face(colour, [(x-.007, y, z-.061), (x+.007, y, z-.061),
                               (x+.007, y, z+.024), (x-.007, y, z+.024)])
    return height+plate_h+.035


def _draw(mesh, position, travel, faces, size):
    # Set each sign above normal roadside clearance. Plates remain attached
    # to the particular sign they qualify.
    height = frwarningart.BEND_CLEARANCE_M if faces[-1].code in frwarningart.BENDS else 1.36
    mesh.transform(position, travel)
    for face in reversed(faces):
        renderer = _renderer(face.code)
        w, h = renderer.dimensions(face.code, size=size)
        if face.extent:
            height = _draw_plate(mesh, w, height, face.extent)
        if face.plate:
            height = _draw_plate(mesh, w, height, face.plate)
        if face.code == 'B58':
            height = _draw_plate(mesh, w, height, WINTER_PERIOD)
        if face.code == 'CE22':
            renderer.draw(mesh, face.code, size=size, centre_z=height+h/2, frequency=face.frequency)
        else:
            renderer.draw(mesh, face.code, size=size, centre_z=height+h/2, speed=face.speed)
        height += h+.046
    mesh.box(sm.METAL, (0., .064, (height-.19)/2), (.033, .034, (height+.13)/2))
    return [face.code for face in faces]


def _covered_by_mapping(site, mapped, xy):
    if not len(xy):
        return False
    codes = {face.code for face in site.faces}
    if codes <= ICE_CODES:
        return bool(np.any(dnp.norm(xy-site.xy, axis=1) < WINTER_WARNING_CLEARANCE_M))
    family = CHAIN_CODES if codes & CHAIN_CODES else ZONE_CODES
    for i in np.flatnonzero(dnp.norm(xy-site.xy, axis=1) < WINTER_WARNING_CLEARANCE_M):
        other = mapped[i]
        if not any(face.code in family for face in other.faces):
            continue
        if other.bearing is None or site.bearing is None or abs((other.bearing-site.bearing+180.) % 360.-180.) < 80.:
            return True
    return False


def _pins(bundled, mapped_sites, box, halo):
    pins = {}
    for site in (*bundled, *mapped_sites):
        if local._near_box(box, site.xy, halo):
            key = site.ident, site.side, site.bearing, site.inferred
            if key in pins and site.way is None:
                site = Site(site.ident, site.xy, site.faces, site.side, site.bearing, pins[key].way, site.inferred)
            pins[key] = site
    return pins


def include_priority_sites(mapped_sites, priority_sites):
    """Retain explicit AB2 nodes received through the dedicated priority feed."""
    mapped_sites = tuple(mapped_sites)
    existing = {(site.ident, site.side, site.bearing) for site in mapped_sites
                if any(face.code == 'AB2' for face in site.faces)}
    extra = tuple(Site(site.ident, site.point, (Face('AB2'),), site.side, site.bearing)
                  for site in priority_sites if site.kind == 'warning'
                  and (site.ident, site.side, site.bearing) not in existing)
    return (*mapped_sites, *extra)


def priority_anchors(frame, box, roads, way_ids, mapped_sites=()):
    """Find directed mapped AB2 approaches before the priority planner fills gaps."""
    margin = frprioritywarning.MARGIN_M
    pins = _pins(nearby(frame, box, halo=margin), mapped_sites, box, margin)
    sites = [site for site in pins.values() if not site.inferred and any(f.code == 'AB2' for f in site.faces)]
    if not sites:
        return []
    rows = _road_candidates(roads)
    return [(found[1][:2], found[2]) for site in sites if (found := _match(site, rows, way_ids)) is not None]


def add(frame, roads, box, mesh, *, way_ids, country_at, mapped_sites=(), ground=None, obstacles=None,
        decks=(), guardrails=(), pavement_rings=(), occupied=(), roundabout_arrows=(), sites=None,
        cycle_roads=None):
    """Fit verified regulatory/information signs to the visible shoulder."""
    bundled = nearby(frame, box) if sites is None else sites
    pins = _pins(bundled, mapped_sites, box, HALO_M)
    if not pins:
        return []
    rows = _road_candidates(roads)
    cycles, cycle_ids = [], {}
    if cycle_roads is not None and any(any(face.code in CYCLE_INFORMATION for face in site.faces) for site in pins.values()):
        paths, cycle_ids = cycle_roads()
        cycles = _road_candidates(paths)
    if not (rows or cycles):
        return []
    pavement = signplacement.pavement([(sp.width/2, line) for _, sp, line, *_ in (*rows, *cycles)]
                                      + [(half, line) for line, half in decks], rings=pavement_rings)
    clearance = local.Clearance(box, lambda x, y, z: country_at(x, y, z) == 'FR', pavement,
                                obstacles or signplacement.Context(ground=ground),
                                local.barrier_context(guardrails),
                                [(np.asarray(p)[:2], 2.9, None) for p in occupied])
    result = []
    actual_winter, actual_xy, actual_priority = (), (), ()
    if any(site.inferred for site in pins.values()):
        nearby_posts = nearby(frame, box, HALO_M+WINTER_WARNING_CLEARANCE_M) if sites is None else bundled
        actual_winter = [site for site in (*nearby_posts, *mapped_sites)
                         if not site.inferred and any(face.code in WINTER_CODES for face in site.faces)]
        actual_xy = np.asarray([site.xy for site in actual_winter])
        if any(site.inferred and any(f.code == 'AB7' for f in site.faces) for site in pins.values()):
            actual_priority = [(hit[1][:2], hit[2]) for site in (*nearby_posts, *mapped_sites)
                               if not site.inferred and any(f.code == 'AB7' for f in site.faces)
                               and (hit := _match(site, rows, way_ids)) is not None]
    for site in sorted(pins.values(), key=lambda row: (row.inferred, row.ident.startswith('pass-'), row.ident,
                                                       row.side, row.bearing or 0.)):
        priority_end = site.inferred and any(face.code == 'AB7' for face in site.faces)
        if site.inferred and not priority_end and _covered_by_mapping(site, actual_winter, actual_xy):
            continue
        # Resolve both ends of a single-lane passage together. A mapped
        # pin by itself cannot authorize priority on an ordinary bridge.
        faces = tuple(f for f in site.faces if f.code not in ('B15', 'C18'))[:3]
        if not faces:
            continue
        parallel = any(p and p[0] in PARALLEL_EXTENTS for f in faces for p in (f.plate, f.extent))
        if parallel:
            # A parallel-facing parking panel takes its own orientation. Leave
            # mixed stacks with approach-facing controls to the mapped layout.
            faces = tuple(f for f in faces if any(p and p[0] in PARALLEL_EXTENTS for p in (f.plate, f.extent)))
        use_cycleway = any(face.code in CYCLE_INFORMATION for face in faces)
        found = _match(site, cycles, cycle_ids, parallel) if use_cycleway else None
        if found is None:
            found = _match(site, rows, way_ids, parallel)
        if found is None:
            continue
        spec, road, travel, offset, eyes, line, station, sense = found
        if priority_end:
            from inferredsigns import directed_conflict

            if any(directed_conflict(road[:2], travel, p, axis, distance=35., lateral=5.) for p, axis in actual_priority):
                continue
        sign_size = .93 if spec.cls in ('motorway', 'trunk') else .75
        if any(face.code == 'B21-1' for face in faces) and any(
                dnp.norm(np.asarray(pos)[:2] - site.xy) <= 6. and dnp.dot(travel, into) >= .91
                for pos, into in roundabout_arrows):
            faces = tuple(face for face in faces if face.code != 'B21-1')
            if not faces:
                continue
        width = max(_renderer(r.code).dimensions(r.code, size=sign_size)[0] for r in faces)
        right = local._right(travel)
        side = -1. if offset < -1.8 else 1.
        edge = spec.width/2+max(.65, width*.54)
        near = max(side*offset, edge)
        nominal = road[:2]+side*right*near
        if not geotiles.box_owns(box, *nominal):
            continue
        for road, travel, eyes, near in _post_locations(site, road, travel, eyes, line, station, sense, edge, side, near):
            right = local._right(travel)
            facing = side*right if parallel else travel
            for distance in (near, max(near+.8, edge+1.3), max(near+1.7, edge+2.25), max(near+2.6, edge+3.3)):
                point = road[:2]+side*right*distance
                if not clearance.face(point, road[2], facing, width, eyes):
                    continue
                z = clearance.obstacles.z(point, road[2])
                if not math.isfinite(z) or abs(z-road[2]) > 1.8:
                    continue
                pos = (float(point[0]), float(point[1]), float(z))
                codes = _draw(mesh, pos, facing, faces, sign_size)
                clearance.occupied.append((point, 2.9, None))
                if priority_end:
                    kind = 'fr-priority-end'
                else:
                    kind = ('fr-winter-warning' if codes == ['A4'] else 'fr-winter-sign') if site.inferred else 'fr-mapped-sign'
                result.append({'id': site.ident, 'kind': kind,
                               'code': codes[0], 'codes': codes, 'pos': list(pos), 'into': facing.tolist()})
                break
            else:
                continue
            break
    return result

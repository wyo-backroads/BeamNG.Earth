"""Original temporary French road signs fitted to mapped works sites and signs."""

from dataclasses import dataclass
import math
import re

import numpy as np

import dnp
import frlocaldirections as directions
import frprioritywarning
import frregulatorymesh
import frregulatorysigns as regulatory
import frroadmesh
import frwarningsmesh
import furniture
import geotiles
import mapgeom
import shelters
import signmesh as sm
import signplacement


HALO_M = 86.
MAX_POSTS = 6
MAX_AREAS = 8
WORKS_ROADS = frozenset(('primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street', 'service'))
TRIANGLES = frozenset(('AK2', 'AK3', 'AK3A', 'AK3B', 'AK4', 'AK5', 'AK14', 'AK17', 'AK22'))
END_RESTRICTIONS = frozenset(('B31', 'B34', 'B34A'))
UNNUMBERED_RESTRICTIONS = END_RESTRICTIONS | {'B1', 'B3'}
RESTRICTIONS = UNNUMBERED_RESTRICTIONS | {'B14'}
LEGENDS = {'TRAVAUX': ('TRAVAUX',), 'FIN DE CHANTIER': ('FIN DE', 'CHANTIER'),
           'ROUTE BARREE': ('ROUTE', 'BARRÉE'), 'CIRCULATION ALTERNEE': ('CIRCULATION', 'ALTERNÉE'),
           'DEVIATION': ('DÉVIATION',), 'SORTIE DE CHANTIER': ('SORTIE DE', 'CHANTIER'),
           'CHAUSSEE RETRECIE': ('CHAUSSÉE', 'RÉTRÉCIE'), 'ACCOTEMENTS INSTABLES': ('ACCOTEMENTS', 'INSTABLES'),
           'VERGLAS': ('VERGLAS',), 'RISQUE DE VERGLAS': ('RISQUE DE', 'VERGLAS'),
           'FAUCHAGE EN COURS': ('FAUCHAGE', 'EN COURS'), 'TRAVAUX DE FAUCHAGE': ('TRAVAUX DE', 'FAUCHAGE')}
WIDTH = 1.05
TRIANGLE_WIDTH_M = .88
TEXT_HEIGHT = (.29, .42)
TEMP_SPEEDS = frozenset(('20', '30', '40', '50', '60', '70', '80', '90', '110'))
CODES = re.compile(r'(?<!\w)(?:FR:)?(?:AK(?:2|3[AB]?|4|5|14|17|22)|K2|KC1|KD(?:21|22))(?=[;,\s:"\[(]|$)', re.I)


@dataclass(frozen=True)
class Face:
    code: str
    legend: str = ''


def _faces(raw, temporary=False):
    if not temporary and not CODES.search(raw):
        return ()
    faces = []
    items = regulatory.TAG_SPLIT.split(raw.upper())
    qualified = any(item.strip().removeprefix('FR:').startswith(('KM', 'M', '[')) for item in items)
    for item in items:
        token = regulatory.TOKEN.fullmatch(item.strip().removeprefix('FR:'))
        if token is None:
            continue
        code, bracketed, parenthesized = token.groups()
        text = regulatory._winter_legend(bracketed or parenthesized or '')
        if code in TRIANGLES or code == 'K2':
            faces.append(Face(code))
        elif code == 'KC1' and text in LEGENDS and (not qualified or text in ('TRAVAUX', 'SORTIE DE CHANTIER')):
            faces.append(Face(code, text))
        elif code in ('KD21', 'KD22') and text in ('GAUCHE', 'DROITE') and not qualified:
            faces.append(Face(code, text))
        elif code == 'B14' and not qualified and text in TEMP_SPEEDS:
            faces.append(Face(code, text))
        elif code in UNNUMBERED_RESTRICTIONS and not qualified and not text:
            faces.append(Face(code))
    if not temporary and not any(face.code not in RESTRICTIONS for face in faces):
        return ()
    return tuple(dict.fromkeys(faces))[:3]


def _triangle(mesh, code, z):
    outer, trim, inner = frwarningsmesh._triangle_rings()
    front = frroadmesh.BOARD_FACE_Y
    a, b, c = ([(x*TRIANGLE_WIDTH_M, front, z+h*TRIANGLE_WIDTH_M) for x, h in ring]
               for ring in (outer, trim, inner))
    back = [(x, .026, h) for x, _, h in a]
    mesh.face(sm.METAL, back[::-1])
    for i in range(len(a)):
        j = (i+1) % len(a)
        mesh.face(sm.METAL, (a[i], back[i], back[j], a[j]))
        mesh.face(sm.YELLOW, (a[i], a[j], b[j], b[i]))
        mesh.face(sm.RED, (b[i], b[j], c[j], c[i]))
    mesh.face(sm.YELLOW, c)
    # The yellow field narrows toward the apex. Center the printing lower on it.
    ink = frwarningsmesh._Ink(mesh, TRIANGLE_WIDTH_M * .94, z - .060)
    if code == 'AK5':
        ink.disc(-.04, .118, .047)
        ink.polygon(((-.118,.082),(-.037,.059),(.025,-.064),(-.011,-.103),(-.153,.011)))
        ink.stroke(((-.086,-.012),(-.119,-.125),(-.172,-.208)), .051)
        ink.stroke(((-.059,-.050),(-.025,-.126),(.043,-.207)), .048)
        ink.stroke(((-.069,.025),(.020,-.019),(.082,-.064)), .036)
        ink.stroke(((.034,.015),(.158,-.154)), .018)
        ink.polygon(((.118,-.214),(.161,-.147),(.197,-.172),(.251,-.211)))
    elif code == 'AK2':
        ink.stroke(((-.20,-.18),(-.14,-.18),(-.10,-.10),(-.06,-.068),(.01,-.068),
                    (.055,-.10),(.10,-.18),(.20,-.18)), .039)
    elif code in ('AK3', 'AK3A', 'AK3B'):
        for side, bend in ((-1, code != 'AK3A'), (1, code != 'AK3B')):
            base = side * (.152 if bend else .090)
            top = side * (.073 if bend else .090)
            ink.stroke(((base, -.205), (base, -.082), (top, .039), (top, .117)), .040)
    elif code == 'AK4':
        frwarningsmesh._slippery_road(ink)
    elif code == 'AK17':
        ink.rect(-.071, -.214, .071, .201)
        for color, h in ((sm.RED, .127), (sm.YELLOW, -.006), (sm.GREEN, -.141)):
            ink.disc(0., h, .045, color, layer=1)
    elif code == 'AK22':
        ink.polygon(((-.17,-.13),(-.132,-.065),(-.045,-.065),(-.011,.013),(.086,.013),
                     (.129,-.065),(.166,-.082),(.166,-.151),(-.17,-.151)))
        for x in (-.109,.105):
            ink.disc(x, -.162, .043)
        for x, y, radius in ((-.177, -.027, .022), (-.141, .025, .020), (-.110, .060, .018),
                             (-.074, .114, .019), (-.100, .007, .016), (-.053, .052, .016)):
            ink.disc(x, y, radius)
    else:
        ink.rect(-.026, -.086, .026, .171)
        ink.disc(0., -.162, .031)


def _restriction(mesh, face, z):
    if face.code in END_RESTRICTIONS:
        frregulatorymesh.draw(mesh, face.code, size=.72, centre_z=z)
        return
    plane = frroadmesh.BOARD_FACE_Y
    ring = frregulatorymesh._circle(.36)
    back = [(x,.026,z+y) for x,y in ring]
    mesh.face(sm.METAL, back[::-1])
    inner = .94 if face.code == 'B1' else .77
    edge, field = (sm.WHITE, sm.RED) if face.code == 'B1' else (sm.RED, sm.WHITE)
    for i, (x,y) in enumerate(ring):
        a,b = ring[(i+1)%len(ring)]
        mesh.face(sm.METAL, ((x,plane,z+y),(x,.026,z+y),(a,.026,z+b),(a,plane,z+b)))
        mesh.face(edge, ((x,plane,z+y),(a,plane,z+b),(inner*a,plane,z+inner*b),(inner*x,plane,z+inner*y)))
    mesh.face(field, [(x*inner,plane,z+y*inner) for x,y in ring])
    if face.code == 'B14':
        frroadmesh.lettering(mesh, face.legend, z, .207, .46)
    else:
        ink = frwarningsmesh._Ink(mesh, 1., z)
        if face.code == 'B1':
            ink.rect(-.245,-.068,.245,.068,sm.WHITE)
        else:
            for x,color in ((-.118,sm.RED),(.118,sm.BLACK)):
                ink.polygon(((x-.089,-.075),(x+.089,-.075),(x+.089,.008),(x+.056,.066),
                             (x-.056,.066),(x-.089,.008)), color)
                ink.rect(x-.072,-.098,x-.039,-.062,color)
                ink.rect(x+.039,-.098,x+.072,-.062,color)
                ink.polygon(((x-.060,.014),(x+.060,.014),(x+.045,.046),(x-.045,.046)),sm.WHITE,layer=1)


def _board(mesh, face, z):
    if face.code == 'K2':
        frroadmesh.board(mesh, WIDTH, .27, z, sm.WHITE, sm.RED)
        y = frroadmesh.LETTERING_Y
        for x in (-.32, -.07, .18):
            mesh.face(sm.print_ink(sm.RED), ((x-.09,y,z-.091),(x+.025,y,z-.091),
                                            (x+.145,y,z+.091),(x+.030,y,z+.091)))
    elif face.code in RESTRICTIONS:
        _restriction(mesh, face, z)
    else:
        names = LEGENDS.get(face.legend, ('DÉVIATION',))
        frroadmesh.board(mesh, WIDTH, TEXT_HEIGHT[len(names)-1], z, sm.YELLOW, sm.BLACK)
        for i, name in enumerate(names):
            width, shift = (.67, .09 if face.legend == 'GAUCHE' else -.09) if face.code.startswith('KD') else (.88, 0.)
            frroadmesh.lettering(mesh, name, z+.083*(len(names)-1-2*i), .126, width, x=shift)
        if face.code.startswith('KD'):
            x = -.40 if face.legend == 'GAUCHE' else .40
            side = -1 if x < 0 else 1
            ink = frwarningsmesh._Ink(mesh, 1., z)
            ink.stroke(((x-side*.09,0.),(x+side*.075,0.)), .032)
            ink.polygon(((x+side*.085,0.),(x-side*.011,.065),(x-side*.011,-.065)))


def _height(face):
    if face.code in TRIANGLES:
        return TRIANGLE_WIDTH_M * frwarningsmesh.TRIANGLE_RATIO
    if face.code in RESTRICTIONS:
        return .72
    return TEXT_HEIGHT[len(LEGENDS.get(face.legend, ('',)))-1]


def _cone(mesh):
    x, y = .43, .08
    mesh.box(sm.BLACK, (x,y,.017), (.095,.094,.016))
    sides = frregulatorymesh._circle(1., count=8)
    rings = [[(x+dx*r,y+dy*r,z) for dx,dy in sides] for z,r in ((.030,.075),(.113,.059),(.169,.041),(.257,.014))]
    for lower, upper, color in zip(rings, rings[1:], (sm.RED, sm.WHITE, sm.RED)):
        for i, p in enumerate(lower):
            j = (i+1) % len(lower)
            mesh.face(color, (p,lower[j],upper[j],upper[i]))
    mesh.face(sm.RED, rings[-1])


def _delineator(mesh):
    x = -.43
    mesh.box(sm.BLACK, (x,.12,.023), (.106,.10,.022))
    mesh.box(sm.METAL, (x,.125,.22), (.019,.022,.205))
    y, z = .10, .39
    mesh.box(sm.METAL, (x,.113,z), (.062,.009,.169))
    mesh.face(sm.WHITE, ((x-.062,y,z-.169),(x+.062,y,z-.169),(x+.062,y,z+.169),(x-.062,y,z+.169)))
    for h in (-.120, -.014, .092):
        ink = y-sm.PRINT_GAP_M
        mesh.face(sm.print_ink(sm.RED), ((x-.061,ink,z+h-.043),(x+.061,ink,z+h+.014),
                                        (x+.061,ink,z+h+.065),(x-.061,ink,z+h+.008)))


def draw(mesh, position, travel, faces, cone=False):
    """Draw one retroreflective sign stack on portable metal trestle feet."""
    mesh.transform(position, travel)
    lower = .40
    for face in reversed(faces):
        height = _height(face)
        z = lower + height/2
        if face.code in TRIANGLES:
            _triangle(mesh, face.code, z)
        else:
            _board(mesh, face, z)
        lower += height+.045
    for x in (-.25,.25):
        mesh.box(sm.METAL, (x, .02, (lower-.20)/2), (.021,.022,(lower-.20)/2))
        mesh.box(sm.METAL, (x, .07, .025), (.034,.215,.022))
        brace = ((x-.020,.05,.47),(x-.020,.268,.036),(x-.020,.237,.036),(x-.020,.029,.47))
        right = [(a+.040,b,c) for a,b,c in brace]
        mesh.face(sm.METAL, brace)
        mesh.face(sm.METAL, right[::-1])
        for i, a in enumerate(brace):
            j = (i+1) % len(brace)
            mesh.face(sm.METAL, (a,right[i],right[j],brace[j]))
    mesh.box(sm.BLACK, (0.,.12,.047), (.13,.09,.044))
    if cone:
        _cone(mesh)
        _delineator(mesh)
    return faces


def _frame_points(feats, frame, points):
    x, y = mapgeom.enu_xy(feats, frame, points)
    return np.column_stack((x, y))


def _feature_id(feats, i):
    rec = feats.attrs.get('src_record')
    return (str(rec[i]).partition('@')[0] if rec is not None else '') or str(feats.ids[i])


def _mapped_nodes(frame, layers, box):
    seen = set()
    for feats in layers:
        if feats is None or not len(feats):
            continue
        rows = feats.__dict__.get('_frworks_nodes')
        if rows is None:
            rows = []
            raw = feats.attrs.get('tags')
            if raw is not None:
                for i in np.flatnonzero(feats.kind == mapgeom.POINT):
                    text = str(raw[i])
                    if 'traffic_sign' not in text or not (CODES.search(text) or 'temporary' in text):
                        continue
                    tags = shelters._tags(feats, int(i))
                    temporary = tags.get('traffic_sign:temporary', '')
                    explicit = tags.get('temporary') == 'yes' or bool(temporary and temporary != 'no')
                    faces = _faces(temporary if temporary not in ('', 'yes', 'no') else tags.get('traffic_sign', ''), explicit)
                    bearing = frprioritywarning._bearing(tags.get('traffic_sign:direction', tags.get('direction', '')))
                    parts = feats.parts(int(i))
                    if faces and bearing is not None and parts and parts[0]:
                        rows.append((_feature_id(feats, i), parts[0][0], faces, bearing))
            feats.__dict__['_frworks_nodes'] = rows
        for key, src, faces, bearing in rows:
            if key in seen:
                continue
            seen.add(key)
            point = _frame_points(feats, frame, src)[0]
            if directions._near_box(box, point, 18.):
                yield regulatory.Site(key, tuple(point), faces, bearing=bearing)


def _areas(frame, layers, box):
    seen = set()
    result = []
    for feats in layers:
        if feats is None or not len(feats):
            continue
        rows = feats.__dict__.get('_frworks_areas')
        if rows is None:
            rows = []
            tags = feats.attrs.get('tags')
            for i in np.flatnonzero(feats.kind == mapgeom.POLYGON):
                if shelters._cls(feats, i) != 'construction' and (tags is None or 'construction' not in str(tags[i]).lower()):
                    continue
                t = shelters._tags(feats, int(i))
                if t.get('landuse', shelters._cls(feats, i)) == 'construction' and t.get('construction') != 'no':
                    for part in feats.parts(int(i)):
                        if part and len(part[0]) >= 4:
                            src = part[0]
                            rows.append((_feature_id(feats, i), src, src.min(0), src.max(0)))
            feats.__dict__['_frworks_areas'] = rows
        if not rows:
            continue
        lat, lon, _ = frame.enu_to_geodetic(np.asarray([box[0]-HALO_M, box[2]+HALO_M]),
                                            np.asarray([box[1]-HALO_M, box[3]+HALO_M]), 0.)
        lo, hi = (min(lon),min(lat)), (max(lon),max(lat))
        for key, source, lower, upper in rows:
            if key in seen:
                continue
            if ((lower > hi) | (upper < lo)).any():
                continue
            p = _frame_points(feats, frame, source[::max(1, len(source)//22)])
            ring = signplacement.ring_of(p)
            if ring is not None:
                result.append((key, ring, .5*(p.min(0)+p.max(0))))
                seen.add(key)
    return sorted(result, key=lambda row: row[0])[:MAX_AREAS]


def _work_approach(ring, center, roads):
    best = None
    probes = np.vstack((center, ring))
    lo, hi = ring.min(0)-20., ring.max(0)+20.
    for key, spec, line, left, right in roads:
        if spec.cls not in WORKS_ROADS or getattr(spec, 'link', False) or ((left > hi) | (right < lo)).any():
            continue
        along = furniture._project(line, probes)
        points, tangents = furniture._at(line, along)
        dist = dnp.norm(points[:, :2]-probes, axis=1)
        i = int(dist.argmin())
        if dist[i] <= spec.width/2+18. and (best is None or (dist[i], str(key)) < best[:2]):
            best = dist[i], str(key), spec, line, along[i], points[i], tangents[i]
    if best is None:
        return None
    _, key, spec, line, at, point, axis = best
    sense = spec.dir if spec.oneway else (1 if dnp.dot(center-point[:2], directions._right(axis)) >= 0. else -1)
    if not sense:
        return None
    length = float(furniture._arclen(line)[-1])
    station = at-sense*19.
    if station < 5. or station > length-5.:
        return None
    (q,), (u,) = furniture._at(line, np.array([station]))
    eyes, _ = furniture._at(line, np.clip(station-sense*np.array([8., 15.]), 0., length))
    if dnp.dot(axis, u) < .70:
        return None
    return key, spec, q, u*sense, eyes[:, :2], 1.


def _temporary_roads(layers):
    signs = {}
    for feats in layers:
        if feats is None or not len(feats):
            continue
        rows = feats.__dict__.get('_frworks_roads')
        if rows is None:
            rows = {}
            raw = feats.attrs.get('tags')
            if raw is not None:
                for i in np.flatnonzero(feats.kind == mapgeom.LINE):
                    text = str(raw[i]).lower()
                    if 'construction' not in text and 'roadwork' not in text:
                        continue
                    tags = shelters._tags(feats, int(i))
                    if tags.get('roadworks') != 'yes' and tags.get('construction') not in ('minor', 'roadworks'):
                        continue
                    speed = tags.get('maxspeed:temporary')
                    hazard = tags.get('hazard')
                    if speed in TEMP_SPEEDS:
                        rows[str(feats.ids[i])] = Face('B14', speed)
                    elif hazard in ('loose_gravel', 'chippings'):
                        rows[str(feats.ids[i])] = Face('AK22')
                    elif hazard in ('bumps', 'bump'):
                        rows[str(feats.ids[i])] = Face('AK2')
                    elif hazard == 'road_narrows':
                        rows[str(feats.ids[i])] = Face('AK3')
                    elif hazard == 'ice':
                        rows[str(feats.ids[i])] = Face('KC1', 'VERGLAS')
                    elif hazard == 'slippery':
                        rows[str(feats.ids[i])] = Face('AK4')
                    elif hazard in ('soft_shoulder', 'unstable_shoulder'):
                        rows[str(feats.ids[i])] = Face('KC1', 'ACCOTEMENTS INSTABLES')
                    elif tags.get('roadworks') == 'yes' and tags.get('roadworks:kind') == 'mowing':
                        rows[str(feats.ids[i])] = Face('KC1', 'FAUCHAGE EN COURS')
            feats.__dict__['_frworks_roads'] = rows
        signs.update(rows)
    return signs


def add(frame, roads, box, mesh, *, land_use=(), infrastructure=(), road_features=(), way_ids=None,
        country_at=None, ground=None, obstacles=None, decks=(), guardrails=(), pavement_rings=(),
        occupied=()):
    """One render mesh for the optional signs. No traffic, collisions or speed rules are changed."""
    areas = _areas(frame, land_use, box)
    mapped = sorted(_mapped_nodes(frame, infrastructure, box), key=lambda site: site.ident)[:MAX_POSTS]
    if not areas and not mapped:
        return []
    rows = regulatory._road_candidates(roads)
    if not rows:
        return []
    pavement = signplacement.pavement([(sp.width/2, line) for _, sp, line, *_ in rows]
                                      + [(d[1], d[0]) for d in decks], rings=pavement_rings)
    allowed = country_at or (lambda *_: 'FR')
    context = directions.Clearance(box, lambda x,y,z: allowed(x,y,z) == 'FR', pavement,
                                   obstacles or signplacement.Context(ground=ground),
                                   directions.barrier_context(guardrails),
                                   [(np.asarray(p)[:2], 2.2, None) for p in occupied])
    temporary = sm.Mesh(mesh.origin)
    result = []

    def fit(key, faces, spec, at, travel, eyes, side, cone=False):
        offset = spec.width/2 + .95
        shoulder = directions._right(travel)*side
        if not geotiles.box_owns(box, *(at[:2]+shoulder*offset)):
            return
        for extra in (0., .55, 1.2):
            p = at[:2] + shoulder*(offset+extra)
            if not context.face(p, at[2], travel, WIDTH, eyes):
                continue
            right = directions._right(travel)
            footprint = np.asarray([p+right*x+travel*y for x,y in ((-.52,-.17),(.54,-.17),(.54,.31),(-.52,.31))])
            if not (pavement.clear_polygon(footprint, .23) and context.rails.clear_polygon(footprint, .20)
                    and context.obstacles.clear_polygon(footprint)):
                continue
            z = context.obstacles.z(p, at[2])
            if not math.isfinite(z) or abs(z-at[2]) > .65:
                continue
            current = sm.Mesh(temporary.origin)
            draw(current, (*p,z), travel, faces, cone=cone)
            if not temporary.append_mesh(current):
                break
            context.occupied.append((p, 7., None))
            codes = [face.code for face in faces]
            result.append({'id': key, 'kind': 'fr-work-sign', 'code': codes[0], 'codes': codes,
                           'pos': [float(p[0]),float(p[1]),float(z)], 'into': travel.tolist()})
            return

    for site in mapped:
        found = regulatory._match(site, rows, way_ids or {})
        if found and found[0].cls in WORKS_ROADS:
            spec, point, travel, offset, eyes, *_ = found
            fit(site.ident, site.faces, spec, point, travel, eyes, -1. if offset < -1.8 else 1.)
    tagged_roads = _temporary_roads(road_features) if areas else {}
    for key, ring, center in areas:
        if len(result) >= MAX_POSTS:
            break
        if any(signplacement.distance(site.xy, ring) < 24. for site in mapped):
            continue
        approach = _work_approach(ring, center, rows)
        if approach:
            fid, spec, *place = approach
            detail = tagged_roads.get(fid, Face('AK22') if spec.kind == 'gravel' else Face('KC1', 'TRAVAUX'))
            fit(key, (Face('AK5'), detail), spec, *place, cone=True)
    return result if result and mesh.append_mesh(temporary) else []

"""French school warnings on approaches to mapped schools and kindergartens."""

from dataclasses import dataclass
import math
import re
import unicodedata

import numpy as np

import dnp
import frlocaldirections as local
import frpavementtext
import frroadmesh as fr
import frwarningsmesh
import furniture
import geotiles
import mapgeom
import signmesh as sm
import signplacement


SIGNATURE = 'fr-school-zones-1'
SOURCE_MARGIN_M = 100.
FRONTAGE_M = 38.
ROAD_CLASSES = frozenset(('primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street'))
FASTER_CLASSES = frozenset(('primary', 'secondary', 'tertiary'))
CATEGORIES = ('school', 'elementary_school', 'primary_school', 'secondary_school', 'middle_school', 'high_school',
              'kindergarten', 'preschool', 'nursery_school')
POSITIVE_NAME = re.compile(r'\b(ecoles?|college|lycee|school|kindergarten)\b')
OTHER_SCHOOLS = re.compile(r"\b(auto[- ]?ecole|driving|pilotage|formation|superieur[e]?|universit[ey]|musique|danse|yoga)\b")
CLOSED = frozenset(('closed', 'permanently_closed', 'temporarily_closed', 'disused', 'abandoned'))


@dataclass(frozen=True)
class Site:
    ident: str
    point: np.ndarray
    ring: np.ndarray | None


def _name(feats, i):
    values = feats.attrs.get('name')
    value = str(values[i]).casefold() if values is not None else ''
    return ''.join(c for c in unicodedata.normalize('NFD', value) if not unicodedata.combining(c))


def place_candidates(feats):
    """Row indices of school POIs to preserve when the places layer is compacted."""
    cached = feats.__dict__.get('_fr_school_places')
    if cached is not None:
        return cached
    selected = np.zeros(len(feats), bool)
    for key in ('basic_category', 'taxonomy', 'class'):
        if (values := feats.attrs.get(key)) is not None:
            selected |= np.isin(values, CATEGORIES)
    if (confidence := feats.attrs.get('confidence')) is not None:
        selected &= np.asarray(confidence, dtype=float) >= .68
    if (status := feats.attrs.get('operating_status')) is not None:
        selected &= ~np.isin(status, tuple(CLOSED))
    found = tuple(int(i) for i in np.flatnonzero(selected & (feats.kind == mapgeom.POINT))
                  if not OTHER_SCHOOLS.search(_name(feats, i)))
    feats.__dict__['_fr_school_places'] = found
    return found


def _land_candidates(feats):
    from shelters import _tags

    found = feats.__dict__.get('_fr_school_land')
    if found is not None:
        return found
    selected = np.zeros(len(feats), bool)
    for key in ('class', 'subtype'):
        if (values := feats.attrs.get(key)) is not None:
            selected |= np.isin(values, (*CATEGORIES, 'education'))
    if (raw := feats.attrs.get('tags')) is not None:
        selected |= np.fromiter((('"school"' in str(v) or '"kindergarten"' in str(v)) for v in raw),
                                bool, count=len(feats))
    found = []
    for i in np.flatnonzero(selected & (feats.kind == mapgeom.POLYGON)):
        tags = _tags(feats, int(i))
        name = _name(feats, i)
        labels = {tags.get('amenity'), tags.get('landuse')}
        labels.update(str(feats.attrs[k][i]) for k in ('class', 'subtype') if k in feats.attrs)
        if (not OTHER_SCHOOLS.search(name) and not any(tags.get(k) == 'yes' for k in ('abandoned', 'disused'))
                and (labels.intersection(CATEGORIES) or 'education' in labels and POSITIVE_NAME.search(name))):
            found.append(int(i))
    feats.__dict__['_fr_school_land'] = tuple(found)
    return found


def _sources(frame, box, land_use, places):
    sites = {}
    for layers, candidates in ((land_use, _land_candidates), (places, place_candidates)):
        for feats in layers:
            if feats is None or not len(feats) or not (indices := candidates(feats)):
                continue
            source = feats.attrs.get('src_record', feats.ids)
            for i in indices:
                ident = str(source[i]).partition('@')[0] or str(feats.ids[i])
                if ident in sites:
                    continue
                if feats.kind[i] == mapgeom.POINT and feats.own is not None and not feats.own[i]:
                    continue
                outer = [part[0] for part in feats.parts(i) if part and len(part[0])]
                for shape in outer:
                    xy = np.column_stack(mapgeom.enu_xy(feats, frame, shape))
                    if ((xy.min(0) > np.asarray(box[2:])+SOURCE_MARGIN_M).any()
                            or (xy.max(0) < np.asarray(box[:2])-SOURCE_MARGIN_M).any()):
                        continue
                    if feats.kind[i] == mapgeom.POLYGON:
                        ring = signplacement.ring_of(xy)
                        if ring is None:
                            continue
                        sites[ident] = Site(ident, ring.mean(0), ring)
                    else:
                        sites[ident] = Site(ident, xy[0], None)
                    break
    return sorted(sites.values(), key=lambda site: (site.ring is None, site.ident))


def _eligible(spec):
    return (spec.cls in ROAD_CLASSES and spec.kind in ('paved', 'cobble') and not spec.link
            and spec.width >= (3. if spec.oneway else 4.) and (not spec.kmh or spec.kmh <= 70))


def needs_sources(roads):
    return any(_eligible(spec) for _, spec, line, *_ in roads if len(line) > 1)


def _road_rows(roads, roundabouts):
    return [(fid, spec, line, line[:, :2].min(0), line[:, :2].max(0), furniture._arclen(line)[-1])
            for fid, spec, line, *_ in roads if fid not in roundabouts and _eligible(spec) and len(line) > 1]


def _frontage(site, rows):
    points = site.point[None, :]
    if site.ring is not None:
        # Include long boundary stretches, as a road may pass the middle of a campus wall.
        ring = site.ring
        points = np.vstack((points, ring, (ring+np.roll(ring, -1, axis=0))*.5))
    low, high = points.min(0)-FRONTAGE_M, points.max(0)+FRONTAGE_M
    candidates = []
    for fid, spec, line, lo, hi, length in rows:
        if (lo > high).any() or (hi < low).any():
            continue
        stations = furniture._project(line, points)
        ground, _ = furniture._at(line, stations)
        distance = dnp.norm(ground[:, :2]-points, axis=1)
        if distance.min() > FRONTAGE_M:
            continue
        # Prefer the school point or the middle of the frontage over the tip of its parcel.
        rank = distance + np.minimum(dnp.norm(points-site.point, axis=1), 80.)*.09
        j = int(np.argmin(rank))
        if distance[j] > FRONTAGE_M:
            continue
        score = rank[j]-spec.width*.5 + (3. if spec.cls in ('primary', 'secondary') else 0.)
        candidates.append((float(score), str(fid), fid, spec, line, float(stations[j]), float(length)))
    return min(candidates, key=lambda row: row[:2])[2:] if candidates else None


def _draw(mesh, pos, into, yellow):
    mesh.transform(pos, into)
    if yellow:
        fr.board(mesh, .91, 1.15, 1.97, sm.YELLOW, sm.BLACK, r=.046, face_y=.008, back_y=.045)
        frwarningsmesh.draw(mesh, 'A13A', size=.71, centre_z=1.89)
        fr.lettering(mesh, 'PRUDENCE', 2.423, .111, .73, face_y=.008)
        fr.lettering(mesh, 'ENFANTS', 2.291, .106, .73, face_y=.008)
        fr.lettering(mesh, 'RALENTISSEZ', 1.515, .112, .76, face_y=.008)
    else:
        frwarningsmesh.draw(mesh, 'A13A', size=.72, centre_z=2.01)
        fr.board(mesh, .69, .204, 1.558, sm.WHITE, sm.BLACK, r=.031)
        fr.lettering(mesh, 'ÉCOLE', 1.558, .121, .51)
    mesh.box(sm.METAL, (0., .075, 1.181), (.032, .038, 1.27))


def _near_explicit(records, point, travel):
    return any(dnp.norm(p-point) <= 48. and dnp.dot(t, travel) >= .88 for p, t in records)


def _paint_blockers(crosswalks, existing_marks):
    bounds = []
    for cw in crosswalks:
        if cw.get('paint', True):
            a, b = np.array([cw['a'], cw['b']])[:, :2]
            pad = cw['w']/2 + .35
            bounds.append((np.minimum(a, b)-pad, np.maximum(a, b)+pad))
    for chunk in existing_marks:
        poly = chunk.get('poly')
        if chunk.get('layer') != 'mark' or poly is None or len(poly) < 3:
            continue
        xy = np.asarray(poly)[:, :2]
        bounds.append((xy.min(0)-.20, xy.max(0)+.20))
    return np.asarray(bounds).reshape(-1, 2, 2)


def _legends(lane_width):
    width = min(2.04, lane_width-.46)
    outer = np.array(((-width/2, .10), (width/2, .10), (0., 2.23)))
    inner = np.array(((-width/2+.22, .255), (width/2-.22, .255), (0., 1.86)))
    triangle = tuple(np.array([outer[i], outer[j], inner[j], inner[i]]) for i, j in ((0, 1), (1, 2), (2, 0)))
    text = tuple(poly+(0., -.94) for poly in frpavementtext.word('ÉCOLE', width, 1.20))
    return (*triangle, *text)


def _paint(line, station, length, sense, spec, box, blockers, other_roads, country_at):
    import roads

    drive, lanes = roads.lane_layout(spec)
    width = drive/max(1 if spec.oneway else 2, lanes)
    if width < 1.75:
        return []
    offset = drive/2 - width/2 - sense*roads.driving_offset(spec)
    legend = _legends(width)
    for back in (13., 19., 8., 25., 30.):
        at = station-sense*back
        if not 3. <= at <= length-3.:
            continue
        check, tangents = furniture._at(line, np.array([at-2.5, at, at+2.5]))
        if dnp.dot(tangents[0], tangents[2]) < .96 or country_at(*check[1]) != 'FR':
            continue
        chunks = frpavementtext.chunks(legend, line, at, sense, offset)
        xy = np.vstack([chunk['poly'] for chunk in chunks])
        lo, hi = xy.min(0), xy.max(0)
        if np.any(np.all(blockers[:, 1] >= lo, axis=1) & np.all(blockers[:, 0] <= hi, axis=1)):
            continue
        if any(not other_roads.clear(p, 0.22) for p in (*check[:, :2], *xy[::3])):
            continue
        if (lo < box[:2]).any() or (hi >= box[2:]).any():
            return []
        return [dict(chunk, school_zone_paint=True) for chunk in chunks]
    return []


def add(frame, roads, box, mesh, *, country_at, paint_out, places=(), land_use=(), records=(), crosswalks=(),
        roundabouts=(), ground=None, obstacles=None, decks=(), guardrails=(), pavement_rings=(), occupied=(),
        existing_marks=(), rail_cuts=()):
    sites = _sources(frame, box, land_use, places)
    if not sites or not (rows := _road_rows(roads, roundabouts)):
        return []
    deck_and_track = [(half, line) for line, half in (*decks, *rail_cuts)]
    road_pavement = [(fid, sp.width/2, line) for fid, sp, line, *_ in roads]
    all_pavement = [(half, line) for _, half, line in road_pavement] + deck_and_track
    pavement = signplacement.pavement(all_pavement, rings=pavement_rings)
    clearance = local.Clearance(box, lambda x, y, z: country_at(x, y, z) == 'FR', pavement,
                                obstacles or signplacement.Context(ground=ground), local.barrier_context(guardrails),
                                [(np.asarray(p)[:2], 3., None) for p in occupied])
    explicit = [(np.asarray(record['pos'])[:2], np.asarray(record['into'])) for record in records
                if 'A13A' in record.get('codes', ()) and 'pos' in record and 'into' in record]
    blockers = _paint_blockers(crosswalks, existing_marks)
    accepted, found, paints = [], [], []
    warned = {}
    temporary = sm.Mesh(mesh.origin)
    for site in sites:
        if any(dnp.norm(site.point-old.point) <= 25. or old.ring is not None
               and site.ring is None and signplacement.inside(site.point, old.ring) for old in accepted):
            continue
        match = _frontage(site, rows)
        if match is None:
            continue
        fid, spec, line, school, length = match
        (at,), (axis,) = furniture._at(line, np.array([school]))
        if country_at(*at) != 'FR' or any(abs(school-other) < 38. for other in warned.get(fid, ())):
            continue
        accepted.append(site)
        warned.setdefault(fid, []).append(school)
        others = signplacement.pavement([(half, path) for f, half, path in road_pavement if f != fid]
                                        + deck_and_track)
        yellow = spec.cls in FASTER_CLASSES
        width = .91 if yellow else .72
        for sense in ((spec.dir,) if spec.oneway else (-1, 1)):
            if sense not in (-1, 1):
                continue
            paints.extend(_paint(line, school, length, sense, spec, box, blockers, others, country_at))
            if _near_explicit(explicit, at[:2], axis*sense):
                continue
            stops = (38., 31., 25., 21., 17., 13., 9.) if yellow else (24., 19., 15., 11., 8.)
            for back in stops:
                station = school-sense*back
                if not 4. <= station <= length-4.:
                    continue
                (road,), (direction,) = furniture._at(line, np.array([station]))
                travel = direction*sense
                right = local._right(travel)
                edge = spec.width/2+width/2+.63
                if not geotiles.box_owns(box, *(road[:2]+right*edge)):
                    break
                eyes, _ = furniture._at(line, station-sense*np.array([8., 16.]))
                for shift in (0., .72, 1.44, 2.22):
                    point = road[:2]+right*(edge+shift)
                    if not clearance.face(point, road[2], travel, width, eyes[:, :2]):
                        continue
                    z = clearance.obstacles.z(point, road[2])
                    if not math.isfinite(z) or abs(z-road[2]) > 1.15:
                        continue
                    pos = (*map(float, point), z)
                    face = sm.Mesh(mesh.origin)
                    _draw(face, pos, travel, yellow)
                    if not temporary.append_mesh(face):
                        break
                    clearance.occupied.append((point, 8., None))
                    found.append({'id': site.ident, 'kind': 'fr-school-zone', 'code': 'A13A', 'codes': ['A13A'],
                                  'style': 'yellow' if yellow else 'triangle', 'pos': list(pos),
                                  'into': travel.tolist(), 'school': site.point.tolist()})
                    break
                else:
                    continue
                break
    paint_out.extend(paints)
    return found if mesh.append_mesh(temporary) else []

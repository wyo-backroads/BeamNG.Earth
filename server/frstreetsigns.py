"""French crossing boards and the signed ends of mapped public cycleways."""
import math

import numpy as np

import dmath
import dnp
import exitsigns
import frregulatorymesh
import frroadmesh
import furniture
import geotiles
import signmesh as sm
import signplacement


SIGNATURE = 'fr-crossing-cycle-2'
WIDTH, CENTRE_Z = .68, 2.34
NEAR_M = 16.
STREETS = {'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street', 'service'}
PRIVATE = {'no', 'private', 'permit', 'delivery', 'customers'}


def _shape(mesh, material, points, layer=0):
    y = frroadmesh.LETTERING_Y - layer*sm.PRINT_GAP_M
    mesh.face(sm.print_ink(material), [(x, y, CENTRE_Z+z) for x, z in points])


def _stroke(mesh, material, points, width):
    for a, b in zip(points, points[1:]):
        a, b = np.asarray(a), np.asarray(b)
        dx, dz = b-a
        offset = np.array([-dz, dx]) * (width/(2.*dnp.hypot(dx, dz)))
        _shape(mesh, material, (a-offset, b-offset, b+offset, a+offset), layer=1)


def _disc(mesh, material, x, z, radius):
    circle = [(x+radius*dmath.cos(t*math.tau/20), z+radius*dmath.sin(t*math.tau/20)) for t in range(20)]
    _shape(mesh, material, circle, layer=1)


def draw(mesh, point, travel, code):
    mesh.transform(point, travel)
    post_bottom, post_top = -.18, CENTRE_Z+.13
    mesh.box(sm.METAL, (0., .066, (post_bottom+post_top)/2), (.033, .033, (post_top-post_bottom)/2))
    if code in ('C113', 'C114'):
        frregulatorymesh.draw(mesh, code, size=WIDTH, centre_z=CENTRE_Z)
        return
    frroadmesh.board(mesh, WIDTH, WIDTH, CENTRE_Z, sm.BLUE, edge=sm.WHITE, r=.035)
    if code == 'C20a':
        _shape(mesh, sm.WHITE, [(-.259, -.218), (.259, -.218), (0., .244)])
        for x in (-.151, -.097, -.042, .014, .070, .126):
            _shape(mesh, sm.BLACK, [(x-.012, -.193), (x+.02, -.193), (x+.038, -.15), (x+.011, -.15)], layer=1)
        _disc(mesh, sm.BLACK, -.033, .115, .025)
        for branch in (((-.029, .078), (.004, -.036), (-.039, -.077), (-.077, -.135)),
                       ((.004, -.036), (.042, -.09), (.072, -.132)),
                       ((-.025, .068), (-.050, .028), (-.081, .010)),
                       ((-.018, .060), (.027, .046), (.053, .012))):
            _stroke(mesh, sm.BLACK, branch, .023)


def _in_area(point, box):
    return (box[0]-NEAR_M <= point[0] < box[2]+NEAR_M
            and box[1]-NEAR_M <= point[1] < box[3]+NEAR_M)


def marked_crosswalks(roads, mapped, painted, box):
    """Reuse mapped crossing geometry where a zebra is still missing."""
    import secrossings

    centres = [(.5*(np.asarray(c['a'])+c['b']))[:2] for c in painted
               if not c.get('stop') and c.get('paint', True)]
    points = [(*p[:2], secrossings.M15) for p in mapped if _in_area(p, box)
              and all(dnp.norm(np.asarray(p[:2])-q) >= 5. for q in centres)]
    if not points:
        return []
    eligible = [r for r in roads if r[1].cls in STREETS]
    crossings, _, _ = secrossings.place(eligible, {'crossings': points})
    centres = [(.5*(np.asarray(c['a'])+c['b']))[:2] for c in crossings]
    nearest = _streets(eligible)
    if nearest is None:
        return crossings
    for x, y, _ in points:
        point = np.array([x, y])
        if any(dnp.norm(point-q) < 5. for q in centres):
            continue
        crossing = _marked_at_split(roads, nearest(point), point)
        if crossing is not None:
            crossings.append(crossing)
            centres.append(point)
    return crossings


def _marked_at_split(roads, match, point):
    """A marked crossing on a split vertex can sit on an adjoining clear ribbon."""
    import secrossings
    from roads import _blocker_segments
    from streetfront import _road_overlap

    if match is None or match[0] > secrossings.NODE_NEAR_M:
        return None
    _, fid, spec, line, _, _, _, _ = match
    width = secrossings.M15_L
    station = float(furniture._project(line, point[None])[0])
    last = furniture._arclen(line)[-1]
    # Test only nearby pieces of other carriageways. Paint stays clear of the
    # actual fork and remains within a few metres of the mapped crossing.
    paths = [(ln[:, :2], sp.width/2) for fid2, sp, ln, _ in roads if fid2 != fid and len(ln) > 1
             and np.all(ln[:, :2].min(0) <= point+8.+sp.width/2)
             and np.all(ln[:, :2].max(0) >= point-8.-sp.width/2)]
    blockers = _blocker_segments(paths) if paths else None
    for shift in (0., -2.4, 2.4, -3.5, 3.5, -4.5, 4.5):
        at = station+shift
        if not width/2 < at < last-width/2:
            continue
        positions, directions = furniture._at(line, np.array([at]))
        p, travel = positions[0], directions[0]
        across = np.array([travel[1], -travel[0]]) * spec.width/2
        a, b = p[:2]-across, p[:2]+across
        d = travel*(width/2-.15)
        if _road_overlap(np.array([[a-d, a+d, b+d, b-d]]), blockers)[0]:
            continue
        return dict(a=np.r_[a, p[2]], b=np.r_[b, p[2]], w=width)
    return None


def _streets(roads):
    rows = [(fid, spec, line, spec.width) for fid, spec, line, _ in roads
            if spec.cls in STREETS and spec.kind in ('paved', 'cobble') and len(line) > 1]
    if not rows:
        return None
    bounds = np.array([[*line[:, :2].min(0)-width/2, *line[:, :2].max(0)+width/2]
                       for _, _, line, width in rows])

    def nearest(point):
        nearby = np.flatnonzero(np.all(bounds[:, :2] <= point+1.3, axis=1)
                                & np.all(bounds[:, 2:] >= point-1.3, axis=1))
        return exitsigns._nearest(point, [rows[i] for i in nearby])

    return nearest


def _crossings(nearest_street, crosswalks, signals, box):
    crossing_rows = []
    lights = np.asarray(signals, float).reshape(-1, 2) if signals is not None else None
    for crosswalk in crosswalks:
        if crosswalk.get('stop') or not crosswalk.get('paint', True):
            continue
        a, b = np.asarray(crosswalk['a']), np.asarray(crosswalk['b'])
        centre = (a[:2]+b[:2])/2
        if not _in_area(centre, box) or (lights is not None and np.any(dnp.norm(lights-centre, axis=1) < 25.)):
            continue
        across = b[:2]-a[:2]
        span = dnp.norm(across)
        if span < 2.8:
            continue
        near = nearest_street(centre)
        if near is None or near[0] > 1.25:
            continue
        _, fid, spec, line, _, _, _, tangent = near
        if span < .72*spec.width or abs(dnp.dot(across, tangent)) > .34*span:
            continue
        crossing_rows.append((centre, fid, spec, line, float(crosswalk['w'])))
    seen = []
    for centre, fid, spec, line, width in sorted(crossing_rows, key=lambda row: (str(row[1]), *row[0])):
        if any(old_fid == fid and dnp.norm(centre-q) < 3.5 for old_fid, q in seen):
            continue
        seen.append((fid, centre))
        station = float(furniture._project(line, centre[None])[0])
        last = furniture._arclen(line)[-1]
        directions = (spec.dir,) if spec.oneway else (-1, 1)
        for direction in directions:
            if direction not in (-1, 1):
                continue
            advance = station-direction*(width/2+.48)
            if 0. < advance < last:
                positions, travel = furniture._at(line, np.array([advance]))
                yield 'C20a', positions[0], travel[0]*direction, spec.width/2


def _attribute(features, i, name):
    values = features.attrs.get('osm_'+name)
    return str(values[i]).strip().lower() if values is not None and values[i] else ''


def _cycle_sources(frame, cells, box):
    import mapgeom
    import osmtags
    import roads

    seen = set()
    for feats in cells:
        if feats is None or not len(feats) or (classes := feats.attrs.get('class')) is None:
            continue
        indices = np.flatnonzero((classes == 'cycleway') & (feats.kind == mapgeom.LINE))
        if not len(indices):
            continue
        bounds = feats.boxes(frame)[indices]
        keep = np.all(bounds[:, :2] <= np.asarray(box[2:])+NEAR_M, axis=1) & np.all(
            bounds[:, 2:] >= np.asarray(box[:2])-NEAR_M, axis=1)
        for i in indices[keep]:
            fid = str(feats.ids[i])
            if (fid in seen or roads.unbuilt(feats, i) or _attribute(feats, i, 'access') in PRIVATE
                    or _attribute(feats, i, 'bicycle') in PRIVATE):
                continue
            seen.add(fid)
            # Height transitions are artificial endpoints. Reuse only the original ground-way ends.
            ends = [r[[0, -1], :2] for part in feats.parts(i) for r in part if len(r) > 1]
            if not ends:
                continue
            originals = np.concatenate(ends)
            width = roads._osm(feats, 'width', i, .8, 6.) or 2.5
            direction = int(roads._rule_value(feats.rules.get('oneway'), i) or 0)
            bicycle = _attribute(feats, i, 'oneway_bicycle')
            direction = {'no': 0, '-1': -1, 'yes': direction or 1}.get(bicycle, direction)
            source = feats.attrs.get('src_record')
            way = osmtags.way_id(str(source[i])) if source is not None else None
            for ring in roads.quick_ground_parts(feats, i):
                if len(ring) < 2:
                    continue
                e, n = mapgeom.enu_xy(feats, frame, ring)
                path = np.column_stack((e, n))
                for k, forward in ((0, 1), (-1, -1)):
                    if (_in_area(path[k], box) and np.min(np.max(np.abs(originals-ring[k, :2]), axis=1)) < 1e-8):
                        yield fid, path if forward > 0 else path[::-1], width/2, forward, direction, way


def regulatory_cycle_roads(frame, cells, box, ground):
    """Supply the actual public cycle ribbon to directed mapped C113/C114 signs."""
    import roads

    paths, way_ids = {}, {}
    for fid, path, half, forward, direction, way in _cycle_sources(frame, cells, box):
        path = path[::forward]
        key = fid, *path[0]
        if key not in paths:
            levels = np.zeros(len(path)) if ground is None else np.broadcast_to(np.asarray(ground(*path.T)), len(path))
            ident = f'{fid}:{len(paths)}'
            spec = roads.Spec(2*half, 'paved', False, 'cycleway', bool(direction), dir=direction)
            paths[key] = ident, spec, np.c_[path, levels], None
            if way is not None:
                way_ids[ident] = way
    return list(paths.values()), way_ids


def _cycle_signs(nearest_street, sources, mapped):
    from frprioritywarning import _direction

    for fid, path, half, forward, direction, way in sources:
        start = path[0]
        if any(other != fid and dnp.norm(branch[0]-start) < 1.6 for other, branch, *_ in sources):
            continue  # a split of a continuous cycleway is neither an entrance nor a terminus
        road = nearest_street(start)
        if road is None or road[0] > road[2].width/2+.85:
            continue
        line, k, fraction = road[3:6]
        z = line[k, 2]*(1.-fraction)+line[k+1, 2]*fraction
        length = furniture._arclen(path)[-1]
        if length < 8.:
            continue
        codes = ((forward, 'C113'), (-forward, 'C114'))
        # Both faces stay on the cycleway side of the junction.
        for advance in (2.5, 4.5, 6.5, 8.5):
            if advance >= length-1.:
                break
            points, tangents = furniture._at(path, np.array([advance]))
            travel = tangents[0]
            # A mapped track running along the road is not a turn into a new facility.
            if abs(dnp.dot(travel, road[7])) > .9 and 1e-4 < fraction < 1.-1e-4:
                break
            for sense, code in codes:
                if direction and direction != sense:
                    continue
                into = (sense * forward) * travel
                at = points[0, :2]
                across = (into[1], -into[0])
                if any(code in faces and (site.way is None or way is None or way == site.way)
                       and dnp.norm(np.asarray(site.xy)-at) < 24.
                       and abs(dnp.dot(np.asarray(site.xy)-at, across)) < 5.
                       and (site.way is None and site.bearing is None or _direction(site, into, sense))
                       for site, faces in mapped):
                    continue
                yield (fid, *start, code), code, np.r_[points[0, :2], z], into, half


def add(frame, roads, cells, crosswalks, box, mesh, *, country_at, left_hand=False, signals=None, ground=None,
        obstacles=None, decks=(), guardrails=(), occupied=(), pavement_rings=(), mapped_sites=()):
    """Add signs to the normal regional mesh, deciding each position before tile ownership."""
    if left_hand or not roads:
        return []
    nearest_street = _streets(roads)
    if nearest_street is None:
        return []
    cycleways = list(_cycle_sources(frame, cells, box))
    mapped = []
    if cycleways:
        from frregulatorysigns import nearby

        for site in (*nearby(frame, box), *mapped_sites):
            codes = {face.code for face in site.faces} & {'C113', 'C114'}
            if codes:
                mapped.append((site, codes))
    crossings = [(None, *pose) for pose in _crossings(nearest_street, crosswalks, signals, box)]
    candidates = [*crossings, *_cycle_signs(nearest_street, cycleways, mapped)]
    if not candidates:
        return []
    from frlocaldirections import barrier_context

    pavement = signplacement.pavement([(spec.width/2, path) for _, spec, path, _ in roads]
                                       + [(half, path) for path, half in decks], rings=pavement_rings)
    barriers = barrier_context(guardrails)
    clear = obstacles if obstacles is not None else signplacement.Context()
    posts, result, used = [np.asarray(point)[:2] for point in occupied], [], set()
    for identity, code, position, travel, half in candidates:
        if identity is not None and identity in used:
            continue
        right = np.array([travel[1], -travel[0]])
        at = position[:2]
        eye = at-9.*travel+right*.55*half
        for verge in (.67, .96, 1.25, 1.55, 1.9, 2.45):
            point = at+right*(half+verge)
            a, _, b = signplacement.span(point, travel, WIDTH)
            if (not _in_area(point, box) or country_at(*point, 0.) != 'FR'
                    or not pavement.visible(a, b, .18) or not barriers.visible(a, b, .35)
                    or not clear.post(point, travel, WIDTH, [eye])
                    or any(dnp.norm(point-q) < 2.0 for q in posts)):
                continue
            z = position[2] if ground is None else float(np.asarray(ground(*point)).item())
            if not np.isfinite(z) or abs(z-position[2]) > 1.45:
                continue
            posts.append(point)
            used.add(identity)
            if geotiles.box_owns(box, *point):
                base = (*point.tolist(), float(z))
                draw(mesh, base, travel, code)
                result.append({'kind': 'crosswalk' if code == 'C20a' else 'cycleway', 'code': code,
                               'pos': base, 'into': travel.tolist()})
            break
    return result

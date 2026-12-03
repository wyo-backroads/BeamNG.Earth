"""Footprint-fitted cathedrals, castles and country houses for French scenery."""
from dataclasses import dataclass
import math

import numpy as np

import dmath
import dnp
from frchurchfacades import Detail, wall


@dataclass(frozen=True)
class Design:
    family: str
    roof: str
    towers: tuple[str, ...]
    eave: float
    ridge: float
    masonry: str
    tint: tuple[float, ...]
    clay: bool = False
    pointed: bool = True


DESIGNS = {
    'gothic': Design('cathedral', 'gable', ('square', 'square'), .46, .67, 'stone', (.88, .84, .75)),
    'asymmetric': Design('cathedral', 'gable', ('spire', 'short'), .43, .61, 'stone', (.92, .86, .75)),
    'gothic_needle': Design('cathedral', 'gable', ('gothic_needle', 'short'), .45, .65, 'stone', (.89, .85, .77)),
    'gothic_flanked': Design('cathedral', 'gable', ('gothic_flanked',), .46, .67, 'stone', (.94, .89, .79)),
    'gothic_twin_spire': Design('cathedral', 'gable', ('gothic_twin_spire', 'gothic_twin_spire'),
                               .43, .64, 'stone', (.91, .85, .76)),
    'romanesque': Design('cathedral', 'gable', ('bell', 'bell'), .61, .78, 'rubble', (.81, .77, .69), pointed=False),
    'classical_cathedral': Design('cathedral', 'gable', ('bell',), .64, .81, 'stone', (.92, .86, .76), pointed=False),
    'southern': Design('cathedral', 'gable', ('bell',), .55, .70, 'brick', (.90, .76, .65), True),
    'round_keep': Design('fort', 'terrace', ('round', 'round'), .67, .72, 'rubble', (.76, .73, .64)),
    'square_keep': Design('fort', 'terrace', ('square_keep', 'short_keep'), .63, .71, 'rubble', (.68, .66, .57)),
    'loire': Design('estate', 'hip', ('pavilion', 'pavilion'), .49, .83, 'stone', (.99, .93, .81)),
    'classical': Design('estate', 'hip', (), .68, 1., 'stone', (.91, .87, .76)),
    'southern_manor': Design('estate', 'hip', (), .78, 1., 'plaster', (.94, .84, .68), True),
}

CATHEDRAL_NAMES = ('cathédrale ', 'cathedrale ', 'cathedral ')
CASTLE_NAMES = ('château ', 'chateau ', 'castle ')
MANOR_NAMES = ('manoir ', 'manor ')
NAME_CLASSES = {'', 'yes', 'religious', 'public', 'civic', 'church', 'house', 'residential', 'detached'}
SOUTH = {'toulouse', 'southwest', 'basque', 'mediterranean', 'southern_alps', 'corsica'}
CHURCHES = {'church', 'chapel', 'cathedral'}


def _text(value):
    return str(value or '').strip().lower().replace('’', "'")


def kind(attrs):
    """Classify mapped places without mistaking a business or a water tower for one."""
    cls = _text(attrs.get('class'))
    tagged = _text(attrs.get('building'))
    historic = _text(attrs.get('historic'))
    name = _text(attrs.get('name'))
    castle_type = _text(attrs.get('castle_type'))
    if (historic in ('ruins', 'archaeological_site') or _text(attrs.get('ruins')) in ('yes', 'true')
            or any(w in name for w in ('ruines', 'ruins', "château d'eau", "chateau d'eau", 'water tower'))):
        return None
    if cls == 'cathedral' or tagged == 'cathedral' or (cls in NAME_CLASSES and name.startswith(CATHEDRAL_NAMES)):
        return 'cathedral'
    if cls in CHURCHES or tagged in CHURCHES:
        return 'church'
    if cls in ('manor', 'manor_house', 'chateau') or tagged in ('manor', 'manor_house', 'chateau'):
        return 'estate'
    if cls in ('castle', 'fort', 'fortress') or tagged in ('castle', 'fort', 'fortress') or historic in ('castle', 'fort'):
        if (castle_type in ('fortress', 'defensive', 'keep', 'citadel') or cls in ('fort', 'fortress')
                or tagged in ('fort', 'fortress') or historic == 'fort'):
            return 'fort'
        return 'fort' if not castle_type and not name.startswith(CASTLE_NAMES) else 'estate'
    if cls in NAME_CLASSES and name.startswith((*CASTLE_NAMES, *MANOR_NAMES)):
        return 'estate'
    return None


def profile(spec, attrs, region, category, half, length, area):
    """Choose a stable silhouette and a height envelope for a validated exterior."""
    import buildings as b
    from frchurchprofiles import era_from

    measured = attrs.get('height')
    measured = float(measured) if measured is not None and np.isfinite(measured) and measured > 0 else None
    if category == 'church':
        if spec.cls == 'chapel' or area < 1050. or (measured is not None and measured < 15.):
            return None
        category = 'cathedral'
    if category == 'cathedral':
        if area < 390. or length < 11. or half < 4.0:
            return None
        era = getattr(spec, 'fr_church_era', None) or era_from(attrs)
        source = attrs.get('height_src')
        if era == 'gothic' and (measured is None or measured >= 18. or source == 'ign_bdtopo_eave'
                                or source in b.ML_HEIGHT_SOURCES):
            variation = b._hash01(spec.seed, 'Gothic cathedral spires')
            variant = 'gothic_needle'
            if variation < .60 and half >= 5.5:
                variant = 'gothic_flanked'
            if variation < .36 and half >= 6.3 and _twin_sites_fit(spec):
                variant = 'gothic_twin_spire'
        elif era == 'romanesque':
            variant = 'romanesque'
        elif era in ('renaissance', 'baroque', 'neoclassical'):
            variant = 'classical_cathedral'
        elif region in SOUTH and b._hash01(spec.seed, 'cathedral-region') < .68:
            variant = 'southern'
        else:
            variant = 'asymmetric' if b._hash01(spec.seed, 'cathedral-towers') < .48 else 'gothic'
    else:
        if not (140. if category == 'estate' else 105.) <= area <= 40_000. or length < 5.0 or half < 3.7:
            return None
        if category == 'fort':
            variant = 'round_keep' if b._hash01(spec.seed, 'castle-towers') < .54 else 'square_keep'
        elif region in SOUTH:
            variant = 'southern_manor'
        else:
            variant = 'loire' if b._hash01(spec.seed, 'estate-roof') < .61 else 'classical'
    design = DESIGNS[variant]
    expected = {
        'cathedral': np.clip(half*1.9 + length*.61 + 7., 19., 62.),
        'fort': np.clip(half*1.1 + 4., 8., 29.),
        'estate': np.clip(half*.96 + 5., 8., 28.),
    }[category]
    source = attrs.get('height_src')
    if measured is None:
        levels = attrs.get('num_floors')
        leveled = levels is not None and np.isfinite(levels) and levels >= 1.
        total = max(float(expected), spec.height / design.eave if leveled else 0.)
        eave = total * design.eave
    elif source in b.ML_HEIGHT_SOURCES:
        total = max(float(expected), measured)
        eave = total * design.eave
    elif source == 'ign_bdtopo_eave':
        eave = measured
        total = max(measured + 2.5, measured / design.eave)
    else:
        if measured < (10. if category == 'cathedral' else 4.):
            return None
        total = measured
        eave = total * design.eave
    return variant, eave, total


def _hipped(mesh, ring, faces, centre, axis, across, length, half, eave, rise, roof):
    """Clip the mapped polygon against four roof planes so its original corners remain covered."""
    import buildings as b
    from frchurches import _clip, _surface

    run = min(half, length)
    planes = ((across/half, 1.), (-across/half, 1.), (axis/run, length/run), (-axis/run, length/run))

    def height(p):
        return eave + rise*max(0., min(offset-float(dnp.matmul(p-centre, normal)) for normal, offset in planes))

    def uv(p):
        delta = np.asarray(p[:2])-centre
        return (float(dnp.matmul(delta, axis))/b.ROOF_UV_M,
                float(dnp.matmul(delta, across))/b.ROOF_UV_M)

    for indexes in faces:
        for k, (slope, level) in enumerate(planes):
            piece = ring[indexes]
            for j, (other, offset) in enumerate(planes):
                if k != j:
                    piece = _clip(np.asarray(piece), offset-level+dnp.matmul(np.asarray(piece)-centre, slope-other))
                    if len(piece) < 3:
                        break
            _surface(mesh, piece, height, roof, uv)
    return height, planes


def _hip_joints(planes, start, step, size):
    """Wall break points where two active hip planes meet on a mapped edge."""
    starts = [c-float(dnp.matmul(start, d)) for d, c in planes]
    slopes = [-float(dnp.matmul(step, d)) for d, _ in planes]
    joints = set()
    for i in range(len(planes)):
        for j in range(i):
            delta = slopes[i]-slopes[j]
            if abs(delta) > 1.e-9:
                t = (starts[j]-starts[i])/delta
                if 1.e-5 < t < 1.-1.e-5 and starts[i]+t*slopes[i] <= min(
                        a+t*v for a, v in zip(starts, slopes)) + 1.e-7:
                    joints.add(round(t*size, 7))
    return tuple(sorted(joints))


def _tower_sites(ring, centre, axis, across, length, half, forms, family, end):
    """Find full tower footprints within the original exterior, even on a stepped plan."""
    from frchurches import _inside_rectangle

    scale = min(5., max(1., half * (.31 if family == 'cathedral' else .26)))
    for k, form in enumerate(forms):
        for size in (scale, scale*.72, scale*.47):
            front = end if family == 'cathedral' else (-1. if k else 1.)
            side = -1. if k else 1.
            goal = 0. if len(forms) == 1 else side * max(0., half-size-.24)
            for along, cross in ((.91, .91), (.76, .91), (.87, .61), (.63, .72), (.47, .65), (.24, .0)):
                centre_t = centre + axis*front*(length-size-.24)*along + across*goal*cross
                if _inside_rectangle(ring, centre_t, axis, across, size+.19, size+.19):
                    yield k, form, centre_t, size
                    break
            else:
                continue
            break


def _west(axis, seed):
    return -1. if axis[0] > .12 else 1. if axis[0] < -.12 else (-1. if seed < .5 else 1.)


def _separate_towers(towers):
    return len(towers) == 2 and math.hypot(*(towers[0][2]-towers[1][2])) > math.sqrt(2.)*(towers[0][3]+towers[1][3])


def _twin_sites_fit(spec):
    import buildings as b

    ring = np.asarray(spec.ring, np.float64)
    centre, axis, length, half = b.oriented_box(ring)
    across = np.array((-axis[1], axis[0]))
    forms = DESIGNS['gothic_twin_spire'].towers
    towers = list(_tower_sites(ring, centre, axis, across, length, half, forms, 'cathedral', _west(axis, spec.seed)))
    return _separate_towers(towers)


def _ornamental_cap(mesh, centre, axis, across, size, top, mat, circular=False):
    """Capped crenellations used on fortified keeps and the towers of Gothic fronts."""
    import buildings as b

    spacing = min(.42, size*.22)
    cap_height = min(.75, size*.39)
    if circular:
        for i in range(8):
            angle = i*math.tau/8
            spoke = np.array((dmath.cos(angle), dmath.sin(angle)))
            b._box_tiled(mesh, centre+spoke*(size-spacing*.9), spoke, spacing*.42, spacing*.56,
                         top-cap_height, top, mat)
    else:
        radius = size-spacing*.55
        for a, bdir in ((axis, across), (-axis, across), (across, axis), (-across, axis)):
            for offset in (-.59, 0., .59):
                b._box_tiled(mesh, centre+a*radius+bdir*(radius*offset), a, spacing*.50, spacing*.60,
                             top-cap_height, top, mat)


def _rose(mesh, a, q, minimum, top, stone, glass):
    """Twelve wedge-shaped panes and stone tracery on a Gothic west front."""
    length = math.hypot(*(q-a))
    radius = min(2.0, length*.11, (top-minimum)*.14)
    if radius < .43:
        return
    unit = (q-a)/length
    outward = np.array((unit[1], -unit[0]))
    centre = (a+q)*.5 + outward*.026
    z = minimum+(top-minimum)*.70
    uv = ((0., 0.), (.2, 0.), (.2, .2), (0., .2))

    def at(angle, scale):
        d = centre + radius*scale*dmath.cos(angle)*unit
        return (*d, z + radius*scale*dmath.sin(angle))

    for k in range(12):
        start, stop = k*math.tau/12, (k+1)*math.tau/12
        mesh.quad(at(start, .84), at(start, 1.), at(stop, 1.), at(stop, .84), *uv, stone)
        mesh.quad(at(stop-.035, .84), at(stop-.035, .19), at(start+.035, .19), at(start+.035, .84), *uv, glass)
        mesh.quad(at(start-.035, .19), at(start-.035, .84), at(start+.035, .84), at(start+.035, .19), *uv, stone)
        mesh.tri((*centre, z), at(start, .20), at(stop, .20), *uv[:3], stone)


def _towers(mesh, towers, axis, across, base, eave, roof_cap, total_top, looks, detail, windows):
    import buildings as b
    from frchurches import GOTHIC_CROWNS, _crown_roof, _cross, _gothic_crown, _hip_roof, _rect, _ring_section, _surface

    stone, trim, shade, cover, metal = looks
    for _, form, p, size in towers:
        top = total_top if form not in ('short', 'short_keep') else roof_cap+.47*(total_top-roof_cap)
        lower = (base if form in GOTHIC_CROWNS or form in ('square', 'short', 'round', 'square_keep', 'short_keep',
                                                          'spire') else eave-.32)
        square = _rect(p, axis, across, size, size)
        if form == 'round':
            cap = min(.75, size*.39)
            circle = np.array([p+size*np.array((dmath.cos(i*math.tau/12), dmath.sin(i*math.tau/12))) for i in range(12)])
            head = top-cap
            if detail and head-lower > 1.5:
                course = min(.22, size*.11)
                _ring_section(mesh, circle, lower, circle, head-course, stone, b.SIDING_UV_M)
                _ring_section(mesh, circle, head-course, circle, head, trim, b.SIDING_UV_M)
            else:
                _ring_section(mesh, circle, lower, circle, head, stone, b.SIDING_UV_M)
            _surface(mesh, circle, lambda _: top-cap, trim, lambda q: (q[0]/6., q[1]/6.))
            _ornamental_cap(mesh, p, axis, across, size, top, trim, circular=True)
            continue
        if form in ('square', 'short', 'square_keep', 'short_keep'):
            cap = min(.75, size*.39)
            head = top-cap
            _ornamental_cap(mesh, p, axis, across, size, top, trim)
            _surface(mesh, square, lambda _: head, trim, lambda q: (q[0]/6., q[1]/6.))
        elif form in GOTHIC_CROWNS:
            cross = min(.75, size*.27)
            head = max(roof_cap+.27, top-cross-(top-eave)*.59)
            rise = top-cross-head
            _gothic_crown(mesh, square, p, axis, across, size, head, rise, cover, trim, form, detail=detail)
            _cross(mesh, p, across, top-cross, cross, metal)
        else:
            cross = min(.61, size*.21) if form in ('spire', 'bell') else 0.
            rise = max(.52, (top-eave)*(.46 if form in ('spire', 'pavilion') else .16))
            head = top-cross-rise
            if form in ('spire', 'pavilion'):
                _crown_roof(mesh, square, p, head, rise, cover, 'needle' if form == 'spire' else 'octagon')
            else:
                _hip_roof(mesh, square, p, axis, size, size, head, rise, cover)
            _cross(mesh, p, across, top-cross, cross, metal)
        for k, q in enumerate(square):
            end = square[(k+1) % 4]
            span = head-eave
            cuts = ()
            if detail and span > 1.6 and form not in ('square_keep', 'short_keep'):
                centres = (.60, 1.40) if size > 2.05 else (1.,)
                cuts = [(size*c, min(size*.56, 1.32), eave+span*.46, eave+span*.73, span*.14) for c in centres]
            wall(mesh, q, end, lower, lambda _: head, stone, trim, shade, square, cuts,
                 detail=windows if detail else None)
        if detail and head-lower > .8:
            b._box_tiled(mesh, p, axis, size+.055, size+.055, head-.51, head-.35, trim)


def draw(mesh, spec, gmin, gmax, looks, ring, faces, *, lite=False, collision=False):
    """Build the same outline and major silhouette in near, far and collision meshes."""
    import buildings as b
    from frchurches import _nave_roof, _surface

    variant, top = spec.fr_landmark
    design = DESIGNS[variant]
    centre, axis, length, half = b.oriented_box(ring)
    across = np.array((-axis[1], axis[0]))
    ground = b.base_z(spec, gmin, gmax)
    base = gmin-(b.FOUNDATION_M if collision else b.SKIRT_LITE_M if lite else b.SKIRT_M)
    eave = ground + spec.height
    total_top = ground + top
    crown = ground + min(top, spec.height + top*(design.ridge-design.eave))
    cathedral = design.family == 'cathedral'
    pointed = cathedral and design.pointed
    end = _west(axis, spec.seed)
    towers = list(_tower_sites(ring, centre, axis, across, length, half, design.towers, design.family, end))
    # A narrow wing can force both towers towards the same centre. Keep just the stronger silhouette there.
    if len(towers) == 2 and not _separate_towers(towers):
        towers.pop()
    if not towers:
        crown = total_top
    stone_name = {'stone': b.STONE, 'rubble': b.STONE_RUBBLE, 'brick': b.BRICK_WALL, 'plaster': b.STUCCO}[design.masonry]
    stone_override, roof_override, tint = spec.fr_church_finish or (None, None, None)
    stone = looks[stone_override or b.custom_look(stone_name, tint or design.tint)]
    trim = looks[b.custom_look(b.STONE, (.94, .88, .77))]
    shade = looks[b.custom_look(b.STONE, (.20, .18, .15))]
    meta = b.ROOF_TILES if design.clay else b.ROOF_SLATE_DARK
    cover = looks[roof_override or f'{meta}|0']
    metal = looks[b.custom_look('bne_fr_house_metal', (.38, .32, .25))]
    planes = ()
    if design.roof == 'gable':
        roof = _nave_roof(mesh, ring, faces, centre, axis, across, half, eave, crown-eave, cover, b.ROOF_UV_M)
    elif design.roof == 'hip':
        roof, planes = _hipped(mesh, ring, faces, centre, axis, across, length, half, eave, crown-eave, cover)
    else:
        roof = lambda _: eave if towers else total_top
        for idx in faces:
            _surface(mesh, ring[idx], roof, looks[f'{b.ROOF_FLAT}|0'], lambda p: (p[0]/6., p[1]/6.))

    detail = not (lite or collision)
    glass = looks[b.custom_look('bne_fr_house_glass', (.33, .41, .50))]
    wood = looks[b.custom_look('bne_fr_house_wood', (.40, .31, .25))]
    windows = Detail('window', ground, glass, trim, stone, dressed=True, pointed=pointed,
                     depth=.30, relief=design.family)
    door = Detail('door', ground, wood, metal, stone, dressed=True, pointed=pointed,
                  depth=.30, relief=design.family)
    bells = Detail('belfry', None, shade, wood, pointed=pointed, depth=.26, relief='tower')
    edges = np.roll(ring, -1, axis=0)-ring
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    # A west front is typical. North-south church footprints use their stable mapped seed.
    forward = end*axis if cathedral else across
    align = dnp.matmul(normals, forward)
    front = int(np.argmax(align))
    wall_height = spec.height
    budget = 24
    for i in (front, *(j for j in range(len(ring)) if j != front)):
        a, edge = ring[i], edges[i]
        size = math.hypot(*edge)
        if size <= .02:
            continue
        # Break exact wall edges under changes in roof plane where the gable crosses them.
        lateral = float(dnp.matmul(edge, across))
        ridge = -float(dnp.matmul(a-centre, across))*size/lateral if design.roof == 'gable' and abs(lateral) > 1e-8 else None
        cuts = []
        if detail and budget and size >= 3.8:
            if i == front:
                cuts.append((size*.5, min(size*.27, 3.05 if cathedral else 2.15), ground+.06,
                             ground+min(wall_height*.38, 4.7), min(wall_height*.16, 1.65), door))
            span = 8.0 if cathedral else 4.5
            count = min(5, budget-len(cuts), max(1, round(size/span)))
            for k in range(count):
                x = size*(k+1)/(count+1)
                if cathedral and i == front and abs(x-size*.5) < size*.14:
                    continue
                sill = ground + wall_height*(.33 if cathedral else .53)
                cuts.append((x, min(2.3 if cathedral else 1.42, size*.20), sill,
                             sill+wall_height*(.29 if cathedral else .22), wall_height*.10, windows))
            budget -= len(cuts)
        joints = _hip_joints(planes, a-centre, edge, size) if planes else ()
        wall(mesh, a, a+edge, base, roof, stone, trim, shade, ring, cuts, ridge,
             detail=windows if detail else None, breaks=joints)
        if detail and pointed and i == front:
            _rose(mesh, a, a+edge, ground, min(roof(a), roof(a+edge)), trim, glass)
    _towers(mesh, towers, axis, across, base, eave, crown, total_top, (stone, trim, shade, cover, metal), detail, bells)
    return True


def measured_walls(mesh, spec, ring, z0, eave, looks):
    """Add dressed reveals to selected mapped parts while keeping their existing walls and roofs in place."""
    import buildings as b

    ground = eave - spec.height
    trim = looks[b.custom_look(b.STONE, (.94, .88, .77))]
    shade = looks[b.custom_look(b.STONE, (.20, .18, .15))]
    glass = looks[b.custom_look('bne_fr_house_glass', (.34, .43, .54))]
    wood = looks[b.custom_look('bne_fr_house_wood', (.42, .31, .25))]
    masonry = looks[spec.wall]
    windows = Detail('window', ground, glass, trim, masonry, dressed=True, pointed=True, depth=.27,
                     relief='cathedral')
    door = Detail('door', ground, wood, trim, masonry, dressed=True, pointed=True, depth=.27,
                  relief='cathedral')
    edges = np.roll(ring, -1, axis=0)-ring
    front = int(np.argmax(-edges[:, 1])) if spec.fr_landmark_part == 'front' else -1
    budget = 16
    for i in (range(len(ring)) if front < 0 else (front, *(j for j in range(len(ring)) if j != front))):
        a, edge = ring[i], edges[i]
        q = a+edge
        size = math.hypot(*edge)
        cuts = []
        if size >= 3.6 and budget:
            if i == front:
                cuts.append((size*.5, min(size*.30, 2.5), ground+.06, ground+min(3.2, spec.height*.37),
                             min(1.3, spec.height*.16), door))
            count = min(4, budget-len(cuts), max(1, round(size/6.2)))
            for k in range(count):
                x = size*(k+1)/(count+1)
                if i == front and abs(x-size*.5) <= size*.13:
                    continue
                sill = ground + spec.height*.30
                cuts.append((x, min(size*.22, 2.0), sill, sill+spec.height*.33,
                             spec.height*.12, windows))
            budget -= len(cuts)
        wall(mesh, a, q, z0, lambda _: eave, masonry, trim, shade, ring, cuts, detail=windows)
        if i == front:
            _rose(mesh, a, q, ground, eave, trim, glass)

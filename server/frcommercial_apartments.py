"""Near-mesh editions of the French apartment design studies.

Only mapped residential blocks are candidates. The editions wrap the existing
building with slabs, loggia frames and trim. They keep mapped masonry, roof,
footprint, height and floor count on the base building and do not add collision.
"""

from collections import namedtuple
import math

import numpy as np

import dnp


APARTMENT_CLASSES = frozenset(('apartments', 'apartment', 'flats', 'apartment_building'))
PROFILE = namedtuple('Profile', 'depth width plan trim rail panel')
PROFILES = {
    'A1': PROFILE(.78, .85, 'stack', (.92, .88, .78), (.36, .40, .40), None),
    'A2': PROFILE(.71, .86, 'tower', (.87, .88, .85), (.26, .40, .43), (.32, .50, .54)),
    'A3': PROFILE(.83, .79, 'infill', (.79, .67, .54), (.47, .32, .25), None),
    'A4': PROFILE(.58, .73, 'ends', (.88, .83, .71), (.30, .30, .29), None),
    'A5': PROFILE(.54, .71, 'sparse', (.89, .87, .78), (.41, .48, .43), None),
    'A6': PROFILE(.75, .89, 'gallery', (.92, .91, .86), (.37, .43, .44), (.53, .60, .57)),
    'A7': PROFILE(.83, .84, 'offset', (.81, .65, .46), (.44, .38, .30), (.59, .48, .34)),
    'A8': PROFILE(.83, .81, 'terrace', (.91, .81, .66), (.34, .49, .48), None),
    'A9': PROFILE(.65, .76, 'corner', (.90, .89, .82), (.43, .39, .45), None),
    'A10': PROFILE(.75, .86, 'loggia', (.85, .80, .69), (.46, .42, .36), (.44, .56, .58)),
    'A11': PROFILE(.73, .81, 'timber', (.80, .76, .69), (.37, .43, .46), (.51, .61, .64)),
}
MAX_BOXES = 68
MAX_VERTS = MAX_BOXES * 24
MAX_TRIS = MAX_BOXES * 12
ROAD_CLEARANCE_M = 4.7


def eligible_use(spec, attrs):
    if spec.cls in APARTMENT_CLASSES:
        return True
    # Some accurately measured estate blocks have no building-use tag. Treat their walls like an
    # apartment block where residential land and the measured shell agree, without rewriting the map class.
    return (spec.cls in ('', 'yes', 'building', 'residential') and attrs.get('_fr_residential') is True
            and not (attrs.get('name') or attrs.get('subtype') or attrs.get('_land')) and spec.roof == 'flat'
            and attrs.get('height_src') in ('ign_bdtopo', 'ign_bdtopo_eave')
            and 3 <= spec.floors <= 12 and 8.5 <= spec.height <= 43.)


def variant_for(spec, attrs, built=None):
    """Choose a design for a France-gated building, preserving prewar Paris blocks."""
    if (not eligible_use(spec, attrs) or spec.windows is False or spec.plain or spec.deck or spec.fr_house
            or spec.fr_church or attrs.get('_fr_part') or attrs.get('building_height') is not None
            or spec.floors < 3 or spec.floor_h < 2.25 or spec.height > 67.):
        return None
    import buildings as b

    _, _, long, wide = b.oriented_box(spec.ring)
    if wide < 3.2 or b._area2(spec.ring) < 145.:
        return None
    if spec.cls not in APARTMENT_CLASSES and (wide < 4.25 or long < 9.):
        return None
    if built is None:
        built = b._year_of(attrs.get('_year') or attrs.get('_osm_year') or attrs.get('start_date'))
    if built is not None and built < 1919:
        return None
    material = str(attrs.get('facade_material') or '').lower()
    if built is None:
        if getattr(spec, 'fr_detail', None) == 'historic':
            return None
        if material in ('wood', 'timber'):
            return 'A11'
        if spec.roof != 'flat':
            return 'A4' if material in ('brick', 'bricks', 'stone') else None
        if long > wide * 2.2:
            return 'A1'
        if spec.floors >= 7:
            return 'A2' if long < wide*1.4 else 'A1'
        return 'A3' if material in ('brick', 'bricks') else 'A10'
    if built <= 1945:
        return 'A4'
    if built < 1960:
        return 'A5'
    if built < 1970:
        return 'A1' if long >= wide*1.85 else 'A6'
    if built < 1980:
        return 'A2' if spec.floors >= 7 and long < wide*1.6 else 'A7'
    if built < 1990:
        return 'A8'
    if built < 2000:
        return 'A9'
    if built < 2010:
        return 'A10'
    return 'A3' if material in ('brick', 'bricks') or spec.seed < .27 and material not in ('wood', 'timber') else 'A11'


def apply_skin(spec, attrs, variant):
    """Use smaller window bays on each measured wall, using the existing batched wall atlas."""
    import buildings as b
    import frurban

    material = str(attrs.get('facade_material') or '').lower()
    if spec.wall or (material and material not in frurban.HISTORIC_MASONRY):
        return
    if material in ('brick', 'bricks') or not material and variant in ('A3', 'A7'):
        sheet = frurban.BRICK
    elif (material and material not in ('plaster', 'stucco')) or (not material and variant in ('A4', 'A5')):
        sheet = frurban.STONE
    else:
        sheet = frurban.RENDER
    colour = b.parse_color(attrs.get('facade_color'))
    tone = b.facade_tone(colour) if colour is not None else PROFILES[variant].trim
    spec.facade = b.custom_look(sheet, tone)
    spec.band = (1 if variant in ('A1', 'A2', 'A6') else 3, 4)


def _front(spec, ring):
    recorded = getattr(spec, 'fr_apartment_front', None) or spec.street or ()
    street = tuple(i for i in recorded if 0 <= i < len(ring))
    if not street:
        return None
    edges = np.roll(ring, -1, axis=0) - ring
    lengths = dnp.hypot(*edges.T)
    idx = max(street, key=lambda i: (lengths[i], -i))
    length = float(lengths[idx])
    if length < 4.6:
        return None
    direction = edges[idx] / length
    return ring[idx], direction, np.array([direction[1], -direction[0]]), length


def _floors(mode, count, base, height, grade):
    safe = [i for i in range(1, count) if base+i*height-.18 >= grade+ROAD_CLEARANCE_M]
    if not safe:
        return ()
    if mode in ('ends', 'sparse', 'corner', 'infill'):
        return (safe[0], safe[-1]) if mode != 'sparse' and len(safe)>1 else (safe[-1],)
    if mode in ('stack', 'tower', 'loggia', 'timber') or len(safe) < 3:
        return tuple(safe[:2])
    return safe[0], safe[len(safe)//2], safe[-1]


def _bays(mode, floor, count):
    if count == 1:
        return (0,)
    if mode in ('gallery', 'terrace'):
        return (count//2,)
    if mode in ('ends', 'stack'):
        return (0, count-1)
    if mode == 'sparse':
        return (max(0, count//2-1),)
    if mode == 'tower':
        return (max(0, count//2-1), min(count-1, count//2+1))
    if mode == 'corner':
        return (count-1,)
    return (floor % count, (floor+count//2) % count)


# Each row is (s, outward, z, width, depth, height, material slot). The native
# tile mesh accepts the faces in one call without one Python/native call per bar.
_CORNER = np.array(((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)))
_FACES = np.array(((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)))[:, ::-1]
_UV = np.array((0., 0., 1., 0., 1., 1., 0., 1.))


def _emit(mesh, rows, origin, direction, outward, materials):
    if not rows:
        return 0
    data = np.asarray(rows, np.float64)
    centers = data[:, :3]
    corners = centers[:, None, :] + data[:, None, 3:6] * _CORNER[None, :, :] * .5
    xy = origin + corners[:, :, 0, None]*direction + corners[:, :, 1, None]*outward
    vertices = np.concatenate((xy, corners[:, :, 2, None]), axis=2)
    slots = np.repeat(data[:, 6].astype(np.uint8), 6)
    faces = vertices[:, _FACES].reshape(-1, 4, 3)
    repeat = dnp.norm(faces[:, (1, 3)]-faces[:, 0, None, :], axis=-1)/2.4
    uv = repeat[:, None, :] * _UV.reshape(1, 4, 2)
    mesh.quads(np.ascontiguousarray(faces.reshape(-1)), uv.reshape(-1), slots, materials)
    return len(rows)


def add_details(mesh, spec, ring, z_eave, looks, variant, *, grade=None):
    """Batch period-specific balcony geometry. Do nothing on unconfirmed frontages."""
    import buildings as b

    profile = PROFILES.get(variant)
    chosen = _front(spec, ring) if profile else None
    if chosen is None or (spec.min_h or 0.) > .5:
        return 0
    a, d, out, length = chosen
    width = min(42., length) - 1.1
    center = length/2.
    base = z_eave-spec.height
    step = spec.floor_h
    terrain = base if grade is None or not math.isfinite(grade) else max(base, grade)
    floors = _floors(profile.plan, spec.floors, base, step, terrain)
    if not floors:
        return 0
    # Reuse the native façade's number of bays over the full wall. Giving the
    # balcony its own grid would move its doors away from their openings when
    # footprint widths change.
    if spec.wall:
        count = max(1, int(length/b.HOUSE_BAY_M))
    else:
        bays = spec.band[1] if spec.band else 4
        count = max(1, round(length/b.TILE_PX_M*bays))
    span = length/count
    left = center-width*.5
    rows = []

    def box(s, t, z, w, dep, h, material):
        if len(rows) < MAX_BOXES:
            rows.append((s, t, z, w, dep, h, material))

    for floor in floors:
        z = base+floor*step
        for i in _bays(profile.plan, floor, count):
            continuous = profile.plan in ('gallery', 'terrace')
            s = center if continuous else span*(i+.5)
            if continuous:
                rail_w = width*(.92 if profile.plan == 'gallery' else max(.44, .98-.07*floor))
            else:
                rail_w = min(span*profile.width, 2*(s-.49), 2*(length-s-.49))
            if rail_w < 1.0:
                continue
            depth = min(profile.depth, max(.40, span*.34))
            if profile.plan in ('offset', 'loggia') and (i+floor) % 2:
                depth = max(.45, depth-.19)
            if len(rows)+11 > MAX_BOXES:
                break
            box(s, depth/2, z-.073, rail_w+.09, depth+.03, .145, 0)
            face = depth-.056
            box(s, face, z+.95, rail_w, .055, .053, 1)
            # Lower rail and upright passes leave true empty regions in the guard.
            box(s, face, z+.13, rail_w, .039, .032, 1)
            for sign in (-1, 1):
                e = s+sign*(rail_w/2-.026)
                box(e, face/2, z+.95, .041, face, .043, 1)
                box(e, face, z+.49, .037, .041, .94, 1)
            for k in (-.28, 0., .28):
                box(s+rail_w*k, face, z+.52, .026, .032, .87, 1)
            if profile.panel and (floor+i) % 3 != 0:
                box(s, face-.014, z+.48, rail_w-.17, .027, .61, 2)
            elif profile.plan in ('terrace', 'infill'):
                box(s-rail_w*.33, face-.16, z+.18, min(.60,rail_w*.23), .24, .34, 2)
        if profile.plan in ('gallery', 'tower', 'loggia'):
            for x in (center-width*.45, center+width*.45):
                box(x, profile.depth*.22, z+step*.45, .16, profile.depth*.43, step*.89, 0)

    # Fitted high accent pieces carry each design's architectural vocabulary.
    # They sit below the existing eaves and leave the base material visible.
    mode = profile.plan
    if mode in ('stack', 'ends', 'sparse', 'gallery', 'offset', 'terrace'):
        for floor in floors:
            z = base+floor*step-.21
            box(center, .036, z, width, .12, .092, 0)
    elif mode in ('corner', 'timber', 'infill'):
        p = left+width*.82 if mode == 'corner' else center
        for s in (-.24, 0., .24):
            low = base+floors[0]*step+.09
            box(p+s, .054, (low+z_eave-.18)/2., .071, .135, z_eave-.18-low, 2)
    roof_band = .13 if mode in ('ends','sparse','terrace') else .08
    box(center, .049, z_eave-.19, width, .13, roof_band, 0)
    metal = 'bne_fr_house_metal'
    accents = 'bne_fr_house_wood' if mode == 'timber' else metal
    materials = [looks[b.custom_look(b.STONE if mode in ('ends','sparse') else b.CONCRETE, profile.trim)],
                 looks[b.custom_look(metal, profile.rail)],
                 looks[b.custom_look(accents, profile.panel or (.58, .46, .33))]]
    return _emit(mesh, rows, a, d, out, materials)

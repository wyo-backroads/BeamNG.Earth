"""Historic French urban façade and roof presets.

Core extents approximate the older contiguous built-up neighbourhoods. The
profiles are selected per footprint, with mapped age and construction taking
precedence over a city's geography.
"""

from collections import namedtuple
import math

import numpy as np

import dnp


STONE, BRICK, RENDER = MATERIALS = ('bne_fr_urban_stone', 'bne_fr_urban_brick', 'bne_fr_urban_render')
GABLES = {STONE: 'bne_fr_house_stone', BRICK: 'bne_fr_house_brick', RENDER: 'bne_fr_house_stucco'}
Profile = namedtuple('Profile', 'name lat lon north east sheet bands tint roof')

# North/east half-axes are in degrees. The palettes are visual presets rather
# than a building survey. Each entry keeps a distinct colour and roof mix.
CORES = tuple(Profile(*row) for row in (
    ('paris', 48.8566, 2.351, .052, .081, STONE, (0, 1, 2, 3), (1., .99, .96), 'paris'),
    ('marseille', 43.299, 5.373, .037, .041, RENDER, (0, 1, 3), (.98, .86, .69), 'clay'),
    ('lyon', 45.763, 4.831, .037, .044, RENDER, (0, 1, 2), (1., .88, .76), 'clay'),
    ('toulouse', 43.605, 1.442, .034, .045, BRICK, (0, 2, 3), (1., .87, .75), 'clay'),
    ('nice', 43.704, 7.268, .027, .045, RENDER, (1, 2, 3), (.99, .81, .62), 'clay'),
    ('nantes', 47.217, -1.555, .030, .039, STONE, (1, 2, 3), (.97, .99, .94), 'slate'),
    ('montpellier', 43.611, 3.874, .022, .030, RENDER, (0, 1, 3), (1., .93, .78), 'clay'),
    ('strasbourg', 48.582, 7.749, .022, .032, RENDER, (0, 2, 3), (1., .91, .84), 'clay'),
    ('bordeaux', 44.842, -.575, .034, .048, STONE, (1, 2, 3), (1., .96, .83), 'clay'),
    ('lille', 50.635, 3.063, .025, .041, BRICK, (0, 1, 2), (.89, .77, .71), 'slate'),
    ('rennes', 48.113, -1.678, .020, .029, STONE, (1, 2, 3), (.88, .89, .84), 'slate'),
    ('reims', 49.255, 4.032, .022, .033, STONE, (0, 1, 2), (.99, .94, .86), 'slate'),
    ('saint_etienne', 45.438, 4.388, .022, .030, STONE, (0, 2, 3), (.87, .87, .85), 'clay'),
    ('toulon', 43.123, 5.931, .015, .037, RENDER, (0, 1, 3), (1., .90, .76), 'clay'),
    ('grenoble', 45.190, 5.727, .025, .029, RENDER, (0, 2, 3), (.97, .93, .83), 'slate'),
    ('dijon', 47.323, 5.040, .019, .027, STONE, (1, 2, 3), (.99, .95, .87), 'clay'),
    ('angers', 47.473, -.551, .021, .029, STONE, (1, 2, 3), (.96, .97, .91), 'slate'),
    ('nimes', 43.837, 4.357, .018, .027, STONE, (1, 2, 3), (1., .93, .79), 'clay'),
    ('clermont_ferrand', 45.779, 3.085, .020, .031, STONE, (1, 2, 3), (.71, .70, .66), 'clay'),
    ('aix_en_provence', 43.528, 5.447, .017, .024, RENDER, (0, 1, 3), (1., .83, .64), 'clay'),
    ('rouen', 49.445, 1.094, .017, .031, STONE, (0, 2, 3), (.97, .92, .83), 'slate'),
    ('metz', 49.121, 6.175, .017, .026, STONE, (1, 2, 3), (1., .91, .70), 'slate'),
    ('nancy', 48.691, 6.182, .018, .026, STONE, (0, 2, 3), (1., .98, .88), 'clay'),
    ('tours', 47.391, .686, .017, .029, STONE, (1, 2, 3), (1., .98, .87), 'slate'),
    ('orleans', 47.902, 1.906, .017, .028, STONE, (1, 2, 3), (.95, .90, .83), 'slate'),
    ('amiens', 49.895, 2.298, .020, .030, BRICK, (0, 1, 3), (.91, .81, .75), 'slate'),
    ('le_havre', 49.504, .130, .016, .029, STONE, (0, 2, 3), (.92, .89, .82), 'slate'),
    ('brest', 48.388, -4.493, .015, .029, STONE, (1, 2, 3), (.86, .87, .84), 'slate'),
    ('caen', 49.184, -.367, .018, .031, STONE, (1, 2, 3), (1., .98, .90), 'slate'),
    ('limoges', 45.831, 1.257, .015, .027, RENDER, (1, 2, 3), (.88, .86, .78), 'clay'),
    ('besancon', 47.236, 6.026, .016, .022, STONE, (0, 2, 3), (.88, .92, .99), 'clay'),
    ('perpignan', 42.698, 2.895, .015, .024, RENDER, (1, 2, 3), (1., .80, .66), 'clay'),
    ('annecy', 45.900, 6.125, .015, .022, RENDER, (0, 2, 3), (.99, .93, .81), 'clay'),
    ('avignon', 43.949, 4.809, .014, .022, STONE, (1, 2, 3), (.99, .96, .75), 'clay'),
    ('versailles', 48.801, 2.131, .016, .027, STONE, (0, 1, 2), (1., .98, .90), 'paris'),
    ('sens', 48.197, 3.282, .008, .011, STONE, (1, 2, 3), (1., .94, .83), 'clay'),
))
CORE_BANDS = {}
for core in CORES:
    for band in range(int((core.lat - core.north) * 4), int((core.lat + core.north) * 4) + 1):
        CORE_BANDS.setdefault(band, []).append(core)

STREET_CLASSES = {'', 'yes', 'building', 'residential', 'apartments', 'apartment', 'terrace', 'row_house',
                  'mixed_use', 'mixed-use', 'commercial', 'retail', 'hotel', 'office', 'house', 'semidetached_house'}
HISTORIC_MASONRY = {'stone', 'sandstone', 'limestone', 'masonry', 'brick', 'bricks', 'granite', 'tuff', 'plaster', 'stucco'}
MODERN_FACADE = {'glass', 'metal', 'steel', 'aluminium', 'aluminum', 'concrete', 'precast', 'cement', 'cement_block',
                 'plastic', 'curtain_wall', 'fibreglass'}
MODERN_ROOF = {'glass', 'concrete', 'bitumen', 'asphalt', 'solar_panels', 'membrane', 'tar', 'gravel', 'green_roof'}


def profile(lat, lon):
    if lat is None or lon is None or not (42.6 <= lat <= 50.7 and -4.6 <= lon <= 7.9):
        return None
    for core in CORE_BANDS.get(int(lat * 4), ()):
        dy, dx = abs(lat - core.lat) / core.north, abs(lon - core.lon) / core.east
        if dy < 1. and dx < 1. and dy * dy + dx * dx <= 1.:
            return core
    return None


def historic(core, attrs, cls, height, floors, area, neighbours, roof_shape, measured_rise, year):
    if core is None or cls not in STREET_CLASSES or not 40 <= area <= 1100:
        return False
    if (height is not None and not 5.5 <= height <= 34.) or (floors is not None and not 2 <= floors <= 8):
        return False
    facade = str(attrs.get('facade_material') or '').lower()
    roof = str(attrs.get('roof_material') or '').lower()
    if (facade in MODERN_FACADE or roof in MODERN_ROOF or attrs.get('_land') == 'industrial'
            or str(attrs.get('subtype') or '').lower() in ('industrial', 'warehouse', 'office_park')):
        return False
    if roof_shape in ('dome', 'onion', 'round', 'skillion', 'cone', 'conical'):
        return False
    if year is not None:
        return year < 1945
    if core.name in ('le_havre', 'brest'):
        # The reconstruction is itself these cities' prevailing local style.
        return False
    # Offices and hotels may occupy prewar buildings. Require an old year or
    # a historic exterior in that case, rather than assuming their current use.
    if cls in ('office', 'commercial', 'hotel') and facade not in HISTORIC_MASONRY:
        return False
    if facade in HISTORIC_MASONRY:
        return True
    if roof_shape == 'flat' or (measured_rise is not None and measured_rise < .9):
        return False
    pitched = roof_shape in ('gabled', 'hipped', 'half-hipped', 'mansard', 'gambrel', 'pyramidal') \
        or (measured_rise is not None and measured_rise >= 1.1)
    if pitched:
        return neighbours > 0 or cls in ('apartments', 'apartment', 'terrace', 'row_house', 'retail', 'mixed_use')
    # An undated and untyped structure needs a shared street wall and the
    # proportions of a period block. Isolated contemporary infill keeps its style.
    return neighbours > 0 and (floors or 0) >= 3 and (height is not None or neighbours >= 2)


def wall_style(core, attrs, seed):
    import buildings as b

    material = core.sheet
    facade = str(attrs.get('facade_material') or '').lower()
    if facade in ('brick', 'bricks'):
        material = BRICK
    elif facade in ('stone', 'sandstone', 'limestone', 'masonry', 'granite', 'tuff'):
        material = STONE
    elif facade in ('plaster', 'stucco'):
        material = RENDER
    varied = b._hash01(seed, 'historic stone hue')
    tint = tuple(min(1., value * (.92 + .10 * varied)) for value in core.tint)
    mapped = b.parse_color(attrs.get('facade_color'))
    if mapped is not None:
        tint = b.facade_tone(mapped)
    variant = core.bands[int(b._hash01(seed, 'urban facade bays') * len(core.bands))]
    return b.custom_look(material, tint), (variant, 4)


def roof_look(core, roof, seed):
    import buildings as b

    if core.roof == 'paris':
        if b._hash01(seed, 'paris slate') < (.62 if roof == 'mansard' else .30):
            return f'{b.ROOF_SLATE_DARK}|1'
        return b.custom_look(b.ROOF_METAL, (.70, .73, .78) if seed < .6 else (.84, .84, .83))
    if core.roof == 'slate':
        return f'{b.ROOF_SLATE_DARK}|{int(b._hash01(seed, "old slate") * 3)}'
    return f'{b.ROOF_TILES}|{int(b._hash01(seed, "old tiles") * 5)}'


def gable_look(wall):
    if not isinstance(wall, str) or not wall.startswith('bne_fr_urban_'):
        return wall
    mat = wall.split('|', 1)[0]
    if mat not in GABLES:
        return wall
    import buildings as b

    return b.custom_look(GABLES[mat], b.LOOKS.get(wall, (mat, (1., 1., 1.)))[1])


def detail_style(spec, attrs, lat, lon, built):
    """Select French façade trim without changing the base model or applied skin."""
    lat, lon = attrs.get('_fr_location', (lat, lon))
    if lat is None or lon is None or not (41.3 < lat < 51.2 and -5.3 < lon < 9.8):
        return None
    if spec.floors < 1 or not 3.1 <= spec.height <= 46. or spec.windows is False:
        return None
    import buildings as b
    import countrybounds

    if countrybounds.bundled().at(lat, lon) != 'FR':
        return None
    facade = str(attrs.get('facade_material') or '').lower()
    roof = str(attrs.get('roof_material') or '').lower()
    if (built is not None and built >= 1945 or facade in MODERN_FACADE or roof in MODERN_ROOF
            or str(spec.facade).startswith((b.OFFICE, b.PANEL))):
        return 'modern'
    return None if spec.plain else 'town'


def _fronts(spec, ring):
    """At most two visible edges per building, preferring real street faces."""
    delta = np.roll(ring, -1, axis=0) - ring
    lengths = dnp.hypot(*delta.T)
    priority = list(spec.street or ())
    if spec.door:
        priority.append(spec.door[0])
    indices = sorted(range(len(ring)), key=lambda i: (-lengths[i], i))
    # If frontage is inferred, favour the longest edge and a neighbouring face.
    front = next((i for i in (*priority, *indices) if i in range(len(ring)) and lengths[i] >= 3.0), None)
    if front is None:
        return ()
    adjacent = ((front - 1) % len(ring), (front + 1) % len(ring))
    other = next((i for i in (*priority, *sorted(adjacent, key=lambda i: (-lengths[i], i)))
                  if i in range(len(ring)) and i != front and lengths[i] >= 3.0), None)
    return tuple((ring[i], delta[i] / lengths[i], float(lengths[i])) for i in (front, other) if i is not None)


def _matching_bays(spec, points, uv, material_ids, a, d, length, base, z_eave):
    """Match the existing wall sheet's pitched or flat building windows in world space."""
    historic = spec.fr_detail == 'historic'
    band, bays = (spec.band or (0, 1))[:2]
    out = np.array([d[1], -d[0]])
    mask = material_ids == (0 if historic else 2)
    points, uv = points[mask], uv[mask]
    ends = points[:, :2, :2] - a
    along, offset = dnp.vecdot(ends, d), dnp.vecdot(ends, out)
    bottom_z, top_z = points[:, 0, 2], points[:, 2, 2]
    minimum_z = base + (.03 if not spec.shop else spec.floor_h - .07)
    eligible = ((along[:, 0] >= -.001) & (along[:, 1] <= length+.001) & (along[:, 1] > along[:, 0])
                & (np.abs(offset) <= .032).all(axis=1) & (bottom_z >= minimum_z) & (top_z <= z_eave+.01))
    for index in np.flatnonzero(eligible):
        start, stop = along[index]
        bottom, top = float(bottom_z[index]), float(top_z[index])
        if not historic:
            yield float((start+stop)/2), float(stop-start), bottom, top-bottom
            continue
        # The native loop shifts some runs by whole cells for nighttime window variation.
        # Trust the emitted UV rather than assuming a width or a fixed bay count.
        tex = uv[index]
        span = (tex[1, 0] - tex[0, 0]) * bays
        count = round(span)
        if abs(span-count) > .001 or abs(tex[0, 0]*bays-round(tex[0, 0]*bays)) > .001 or count < 1:
            continue
        if abs((top - bottom) - spec.floor_h) > .06:
            continue
        spacing = float((stop-start)/count)
        if not .9 <= spacing <= 4.8:
            continue
        sill = bottom + (top-bottom) * (1. - (105 if band == 1 else 101)/128)
        for k in range(count):
            yield float(start + spacing*(k+.5)), spacing*(.445 if band == 1 else .39), sill, top-bottom


def facade_detail(mesh, spec, ring, z_eave, looks, points, uv, material_ids):
    """Draw near-only reveals, stone courses or modern trim on the native facade."""
    import buildings as b
    from francehouse_mesh import box, panel

    mode = spec.fr_detail
    modern, historic = mode == 'modern', mode == 'historic'
    band = spec.band[0] if spec.band else None
    points, uv = points.reshape(-1, 4, 3), uv.reshape(-1, 4, 2)
    base = z_eave - spec.height
    if modern:
        trim = looks[b.custom_look('bne_fr_house_metal', (.54, .58, .61))]
        deep = trim
    elif historic:
        colors = b.LOOKS.get(spec.facade, (None, (1., .97, .92)))[1]
        trim = looks[b.custom_look(b.STONE, tuple(min(1., .97*t+.025) for t in colors))]
        deep = looks[b.custom_look(b.STONE, tuple(.70*t for t in colors))]
    else:
        trim = looks[b.custom_look(b.STONE, (.86, .84, .80))]
        deep = trim
    for a, d, length in _fronts(spec, ring):
        out = np.array([d[1], -d[0]])
        center = a+d*length/2
        # Eave trim below the existing roof and above outdoor storefront furniture.
        if z_eave >= base + (3.9 if spec.shop else 2.85):
            box(mesh, center+out*.027, d, length/2-.028, .053 if modern else .087,
                z_eave-(.19 if modern else .27), z_eave-.09, trim)
            if historic:
                box(mesh, center+out*.038, d, length/2-.034, .087, z_eave-.35, z_eave-.28, deep)
        if modern:
            # Sparse slab-edge profiles repeat with the same measured storey interval.
            shim = 2 if spec.floors > 6 else 1
            for floor in range(1, min(spec.floors, 12), shim):
                z = base + floor*spec.floor_h
                if z < base + (3.62 if spec.shop else 2.55):
                    continue
                box(mesh, center+out*.016, d, length/2-.045, .036, z-.048, z+.048, trim)
            if str(spec.facade).startswith(b.OFFICE):
                bottom = base + (max(3.60, spec.floor_h) if spec.shop else .16)
                if z_eave-bottom > 1.4:
                    for at in (length*.10, length*.90):
                        box(mesh, a+d*at+out*.021, d, .038, .05, bottom, z_eave-.19, trim)
            continue
        if spec.floors > 1 and mode == 'town' and spec.floor_h >= 2.35:
            floor_top = base + spec.floor_h
            if not spec.shop or floor_top > base + 3.6:
                box(mesh, center+out*.026, d, length/2-.06, .056, floor_top-.033, floor_top+.035, trim)
        if historic and band == 0 and spec.floors >= 3 and 4.3 <= length <= 38.:
            # Only the long-balcony atlas gets projecting slab profiles, above shop signs.
            for floor in (1, spec.floors-1):
                slab = base + spec.floor_h*(floor+.15)
                if slab >= base + (3.65 if spec.shop else 2.8):
                    box(mesh, center+out*.085, d, length/2-.10, .181, slab-.082, slab-.008, trim)
        if not (historic or spec.wall):
            continue
        matches = list(_matching_bays(spec, points, uv, material_ids, a, d, length, base, z_eave))
        # Broad feature shapes survive at ordinary driving distance. Limit the fine
        # geometry even when one frontage has dozens of bays or a mapped party wall.
        budget = 6 if historic else 4
        if len(matches) > budget:
            indices = np.linspace(0, len(matches)-1, budget).astype(int)
            matches = [matches[i] for i in indices]
        for s, width, sill, height in matches:
            half = min(width/2 + .1, s - .03, length-s-.03)
            if half < .20:
                continue
            box(mesh, a+d*s+out*.060, d, half, .103, sill-.052, sill-.011, trim)
            if historic:
                # Tiny raised lintel/keystone varies with the chosen ashlar band.
                lintel = min(sill+height*.64, z_eave-.38)
                accent = .030 if band == 2 else .090
                panel(mesh, a, d, out, s-accent, s+accent, lintel-.05, lintel+.04, deep, offset=.074)


def mansard_detail(mesh, spec, ring, centre, axis, half_length, half_width, eave, looks):
    """A row of fitted dormers on the native mansard's steep street-facing slope."""
    import buildings as b
    import dmath
    from francehouse_mesh import box, face, panel

    if spec.across:
        if half_width < half_length:
            return
        axis, half_length, half_width = np.array([-axis[1], axis[0]]), half_width, half_length
    across = np.array([-axis[1], axis[0]])
    inset = min(.30*half_width, b.MANSARD_INSET_M)
    slope = dmath.tan(math.radians(b.MANSARD_PITCHES[0]))
    if half_length < 3.7 or inset*slope < 1.45:
        return
    fronts = _fronts(spec, ring)
    if not fronts:
        return
    _, direction, _ = fronts[0]
    along_side = float(dnp.vecdot(across, (direction[1], -direction[0])))
    outward = across if along_side > .2 else -across
    # The back is past the roof plane, while the front joinery follows its
    # daylight-clear portion. Nothing grows past the mansard's slope break.
    front_t, back_t = half_width-.21*inset, half_width-.93*inset
    base = eave+(half_width-front_t)*slope-.05
    head = min(base+1.16, eave+.75*inset*slope)
    if head-base < .58:
        return
    ridge = min(head+.26, eave+.92*inset*slope)
    wall = looks[b.custom_look(b.STONE, (.85, .84, .80))]
    glass = looks[b.custom_look('bne_fr_house_glass', (.34, .39, .41))]
    roof = looks[spec.roof_mat]
    width = min(.97, half_length*.17)
    edge = half_length-inset-width
    count = max(1, min(3, int(2.*edge/4.1)))
    for s in np.linspace(-edge*.60, edge*.60, count) if count > 1 else (0.,):
        corner = centre+axis*s
        p = corner+outward*((front_t+back_t)/2.)
        box(mesh, p, axis, width/2, (front_t-back_t)/2., base, head, wall)
        panel(mesh, corner+outward*front_t, axis, outward, -width*.32, width*.32,
              base+.10, head-.093, glass, .023)
        panel(mesh, corner+outward*front_t, axis, outward, -.021, .021,
              base+.10, head-.093, wall, .032)
        front = corner+outward*(front_t+.065)
        back = corner+outward*back_t
        cap = width*.5+.035
        face(mesh, [(*front, ridge), (*(front-axis*cap), head), (*(front+axis*cap), head)], wall,
             (*outward, 0.))
        for sign in (-1, 1):
            face(mesh, [(*front, ridge), (*back, ridge), (*(back+axis*sign*cap), head),
                        (*(front+axis*sign*cap), head)], roof, (0., 0., 1.))

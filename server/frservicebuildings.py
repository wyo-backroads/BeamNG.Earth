"""Mapped French motorway facilities. The original footprint still owns the solid and its tile."""
from typing import NamedTuple

import numpy as np

import francehouses
import frcommercial_industrial as facade

# Ordered by frontage priority. Fuel, chargers, picnic furniture and parking have
# their own generators: a pump, by itself, is never evidence for a shop.
USES = ('food', 'coffee', 'shop', 'lodging', 'toilets', 'information')
TYPES = {'restaurant': 'food', 'fast_food': 'food', 'cafe': 'coffee', 'hotel': 'lodging',
         'retail': 'shop', 'shop': 'shop', 'supermarket': 'shop', 'toilets': 'toilets'}
ACCEPT = {'', 'yes', 'building', 'commercial', 'public', 'service', 'kiosk', *TYPES}
TRIM = {'gallery': 'charcoal', 'lobby': 'charcoal', 'food': 'terracotta', 'coffee': 'ochre', 'shop': 'blue', 'lodging': 'olive',
        'toilets': 'blue', 'information': 'ochre'}


class Fit(NamedTuple):
    uses: tuple
    # Local target for a covered entrance on the frontage facing the forecourt.
    forecourt: tuple | None


def sites(frame, box):
    if not (francehouses.ON and 40.8 < frame.lat0 < 51.7 and -5.8 < frame.lon0 < 10.3):
        return ()
    import frservices

    x, y, r, t = box
    return frservices.areas(frame, (x - 100., y - 100., r + 100., t + 100.))


def cache_parts(frame, box):
    if not sites(frame, box):
        return ()
    import frservices

    return ('fr-aire-buildings-v3', frservices.facility_version())


def _facility(ring, kind, areas, origin):
    import buildings as b

    outline = ring + origin
    centre = outline.mean(axis=0)
    for site in areas:
        if not b._inside(site['ring'], centre):
            continue
        # A site may have several buildings. Give each only its own mapped
        # amenities, never copy the full board to all its buildings.
        uses = {k for k, x, y in site['pois'] if k in USES and b._inside(outline, (x, y))}
        typed = TYPES.get(kind)
        if typed and typed in site['icons']:
            uses.add(typed)
        if uses:
            targets = [(x, y) for k, x, y in site['pois'] if k in ('accessible', 'parking', 'fuel', 'charging')]
            target = min(targets, key=lambda p: sum((p - centre)**2)) if targets else None
            return Fit(tuple(k for k in USES if k in uses), tuple(target - origin) if targets else None)


def fit(spec, attrs, areas, origin):
    """Replace the plan in place. The normal road-clearance and collision passes still apply."""
    kind = str(attrs.get('class') or '')
    if (kind not in ACCEPT or spec.ml or spec.portal or spec.fr_church or spec.fr_house or spec.holes
            or spec.deck or spec.cls == 'landmark' or attrs.get('_fr_part') or spec.min_h > .5):
        return
    profile = _facility(spec.ring, kind, areas, origin)
    if profile is None:
        return
    h = attrs.get('height')
    if not h or not np.isfinite(h):
        h = spec.height if profile.uses[0] == 'lodging' else 3.4 if profile.uses[0] == 'toilets' else 4.8
    if h >= 2.6:
        _apply(spec, profile, float(h), attrs)


def _apply(spec, profile, height, attrs):
    import buildings as b

    spec.fr_service = profile
    spec.fr_office = spec.fr_commercial = spec.fr_apartment = spec.skel = spec.hf = None
    spec.fr_detail = spec.plain = True
    spec.cls, spec.roof = 'commercial', 'flat'
    # Keep explicitly mapped roof glazing and photovoltaic finishes from
    # the standard planner, including on elevated galleries.
    if str(attrs.get('roof_material') or '').lower() not in ('glass', 'solar', 'solar_panels'):
        spec.roof_mat = b.ROOF_FLAT
    spec.roof_h = spec.pitch = 0.
    spec.height = height
    spec.floors = max(1, int(height / 3.4))
    spec.floor_h = height / spec.floors
    spec.facade, spec.band = b.PANEL, b.BAND_OFFICE
    spec.stoop = spec.tank = spec.shop = spec.sign = spec.porch = None
    spec.windows = profile.uses[0] != 'toilets'


def _entrance(ring, lengths, target):
    """Prefer a long outward-facing bay, including on concave buildings."""
    def score(i):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        if target is None:
            return lengths[i]
        delta = target - (a + b) / 2
        dx, dy = b - a
        normal = np.array([dy, -dx])
        return (float(delta @ normal) > 0., min(16., lengths[i]) - .4 * np.linalg.norm(delta))

    return max((i for i, length in enumerate(lengths) if length >= 3.2), key=score, default=None)


def draw(mesh, spec, gmin, gmax, looks, lite):
    """A bounded set of bays per wall. The same outline and flat lid at every detail level."""
    import buildings as b

    ring, profile = spec.ring, spec.fr_service
    grade = gmax + spec.min_h
    bottom = grade if spec.min_h > .5 else gmin - (b.SKIRT_LITE_M if lite else b.SKIRT_M)
    top = grade + spec.height
    colors = {}
    for name in sorted({'sand', 'concrete', 'charcoal', 'timber', 'glass', *(TRIM[k] for k in profile.uses)}):
        material, rgb = facade.TONES[name]
        colors[name] = looks[b.custom_look(getattr(b, material, material), rgb)]
    b._underside(mesh, ring, None, bottom, colors['concrete'])
    mesh.poly([(x, y, top) for x, y in ring], [(x / 4, y / 4) for x, y in ring], looks[spec.roof_mat])
    delta = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(delta, axis=1)
    role = profile.uses[0]
    door = None if role == 'gallery' else _entrance(ring, lengths, profile.forecourt)
    skin = colors['timber' if role in ('coffee', 'food') else 'sand']
    trim = colors[TRIM[role]]
    for i, (p, vec, width) in enumerate(zip(ring, delta, lengths)):
        if width < .001:
            continue
        axis = vec / width
        edge = (*p, *axis, width)
        facade._face(mesh, edge, 0., width, bottom, top, skin)
        if width < 1.5:
            continue
        facade._face(mesh, edge, 0., width, top - .48, top, trim, .04)
        if role == 'gallery':
            facade._face(mesh, edge, 0., width, bottom, bottom + .65, trim, .04)
            facade._glazing(mesh, edge, .15, width - .15, bottom + .7, top - .55, colors,
                            0 if lite else min(44, int(width / 1.7)))
            continue
        entry = i == door
        z = b.door_ground(spec, i, width / 2, grade) if entry else grade
        sill = z - .08 if entry else grade + (1.85 if role == 'toilets' else .66)
        lintel = min(top - .56, grade + 3.1)
        if lintel > sill + .28:
            facade._glazing(mesh, edge, .32, width - .32, sill, lintel, colors,
                            0 if lite else min(18, int(width / 2.2)))
        if spec.height > 6.5:
            levels = spec.floors - 1 if role == 'lodging' else 1
            for level in range(min(8, levels)):
                hi = top - .85 - level * spec.floor_h
                facade._glazing(mesh, edge, .32, width - .32, hi - 2., hi, colors,
                                0 if lite else min(16, int(width / 2.6)))
        if entry:
            # Keep the fascia under the letters when a busy tile selects lite walls.
            mid = width * .5
            centre = p + axis * mid + np.array([axis[1], -axis[0]]) * .42
            b._box(mesh, centre, axis, min(width * .45, 3.6), .48, lintel, lintel + .38, trim)
        if entry and not lite:
            facade._face(mesh, edge, mid - .98, mid + .98, z - .09, lintel, colors['charcoal'], .09)
            for d in (-.46, .46):
                facade._face(mesh, edge, mid + d - .42, mid + d + .42, z + .08, lintel - .12,
                             colors['glass'], .10)


LEGEND = {'food': 'Restaurant', 'coffee': 'Café', 'shop': 'Boutique', 'toilets': 'WC', 'information': 'Information',
          'lodging': 'Hôtel', 'lobby': 'Galerie'}


def add_labels(signs, items, origin):
    """Print only the facilities of this entrance on its hood, with the shared sign atlas."""
    import frroadmesh
    import signmesh

    mesh = None
    for spec, _, grade in items:
        if not spec.fr_service or spec.min_h > .5:
            continue
        ring = spec.ring
        delta = np.roll(ring, -1, axis=0) - ring
        lengths = np.linalg.norm(delta, axis=1)
        door = _entrance(ring, lengths, spec.fr_service.forecourt)
        if door is None:
            continue
        if mesh is None:
            mesh, records = signs[0] if signs else (signmesh.Mesh(origin), [])
        width = lengths[door]
        ux, uy = delta[door] / width
        xy = ring[door] + delta[door] * .5 + origin[:2]
        lintel = grade + min(spec.height - .56, 3.1)
        label = signmesh.Mesh(origin)
        label.transform((*xy, lintel), (-uy, ux))
        words = '  -  '.join(LEGEND[role] for role in spec.fr_service.uses)
        frroadmesh.lettering(label, words, .19, .20, min(width * .90, 7.2) - .25, white=True, mixed=True,
                             face_y=-.91)
        if not mesh.append_mesh(label):
            break
    return [(mesh, records)] if mesh and mesh.t else signs

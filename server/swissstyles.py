"""Swiss building styles for the BeamNG.Earth source renderer.

The generator keeps each mapped outline and the upstream height, roof and
collision planning. Styling uses the existing scenery materials.
"""
import math

import numpy as np

from swissnational import ON
VERSION = "swiss-buildings-v2"
PREFIX = "bne_swiss_chalet_"
LARCH = ("larch_honey", "larch_smoked", "larch_weathered")
RENDER = ("limewash_cream", "limewash_white")
JOINERY = ("shutter_oxblood", "shutter_forest", "shutter_blue")
MATERIALS = tuple(PREFIX + style for style in LARCH + RENDER + JOINERY + ("stone_rubble", "stained_trim", "roof_slate", "roof_clay"))


WAREHOUSE_PANEL = "bne_swiss_crans_logistics_light_panel"
WAREHOUSE_DOOR = "bne_swiss_crans_logistics_dock_shutter"
MATERIALS += (WAREHOUSE_PANEL, WAREHOUSE_DOOR)

def finish(styles, seed):
    return PREFIX + styles[min(int(seed * len(styles)), len(styles) - 1)]

HOMES = {"house", "detached", "dwelling_house", "semidetached_house", "semi", "bungalow", "terrace", "farmhouse",
         "chalet", "residential"}
LODGING = {"apartments", "apartment", "condominium", "hotel", "dormitory", "residential"}
TWO_MATERIALS = {"", "plaster", "render", "stucco", "wood", "timber", "stone", "masonry"}
NONRESIDENTIAL = (
    "école", "ecole", "school", "garage", "chapelle", "église", "hospital", "hôpital",
    "entrepôt", "warehouse", "supermarché", "restaurant", "office", "bureaux",
)
DEFAULT_TIMBER = ((.72, .51, .35), (.59, .42, .31), (.66, .51, .39))
DEFAULT_STUCCO = ((.96, .94, .87), (.94, .89, .80), (.90, .87, .82))
SHUTTERS = ((.45, .21, .19), (.31, .41, .30), (.39, .32, .26))


def in_box(lat, lon):
    # A quick rejection before the bundled national boundary lookup. Padding is
    # enough to include a cell whose center is outside Switzerland.
    return 45.75 <= lat <= 48.0 and 5.70 <= lon <= 10.75


def adapt(buildings, spec, attrs, neighbours):
    site = attrs.get("_ch_site")
    cls = str(attrs.get("class") or "").lower()
    warehouse = cls == "warehouse" or str(attrs.get("subtype") or "").lower() == "warehouse"
    if not ON or not site or not (warehouse or cls in HOMES | LODGING):
        return spec
    lat, lon, altitude = site
    import countrybounds
    if countrybounds.bundled().at(lat, lon) != "CH":
        return spec

    floors = int(spec.floors or 0)
    if not warehouse:
        if not 1 <= floors <= 8 or spec.height is None or spec.height > 28:
            return spec
        if (attrs.get("building_height") is not None or attrs.get("_holes") or attrs.get("portal")
                or spec.deck or (spec.shop and cls != "hotel") or spec.steeple or (attrs.get("min_height") or 0) > .5):
            return spec
        if (str(attrs.get("facade_material") or "").lower() not in TWO_MATERIALS
                or any(word in str(attrs.get("name") or "").lower() for word in NONRESIDENTIAL)):
            return spec
        area = abs(buildings._area2(spec.ring)) / 2
        _, _, half_x, half_y = buildings.oriented_box(spec.ring)
        if not (area >= 32 and half_y >= 2.1 and area >= 0.72 * 4 * half_x * half_y):
            return spec
        if floors >= 3 and cls in LODGING and altitude >= 800 and area >= 125:
            family = "resort" if floors >= 5 else "lodge"
        elif floors <= 3 and cls in HOMES and area <= 420:
            original = str(attrs.get("facade_material") or "").lower()
            timber = original in {"wood", "timber"} or not original and (altitude >= 1000 or spec.seed < .42)
            family = "timber" if timber and floors >= 2 else "plaster"
        else:
            return spec
    else:
        family = "warehouse"

    wood = DEFAULT_TIMBER[min(int(spec.seed * len(DEFAULT_TIMBER)), len(DEFAULT_TIMBER) - 1)]
    render = DEFAULT_STUCCO[min(int(spec.seed * len(DEFAULT_STUCCO)), len(DEFAULT_STUCCO) - 1)]
    shutters = SHUTTERS[min(int(spec.seed * len(SHUTTERS)), len(SHUTTERS) - 1)]
    base_name = WAREHOUSE_PANEL if warehouse else finish(RENDER if family == "plaster" else LARCH, spec.seed)
    fallback = (1., 1., 1.)
    color = buildings.parse_color(attrs.get("facade_color")) or fallback

    if not warehouse and spec.roof in {"gabled", "hipped", "half-hipped"} and not any(
        attrs.get(key) for key in ("roof_material", "roof_color", "_roof_photo")
    ):
        spec.roof_mat = buildings.custom_look(
            PREFIX + ("roof_slate" if altitude >= 850 or spec.seed < .5 else "roof_clay"), (1., 1., 1.)
        )
    spec.swiss_style = (family, wood, render, shutters, bool(neighbours))
    spec.facade = buildings.custom_look(base_name, color)
    # The native shell gets the regional cladding and keeps mapped geometry.
    # Windows and dock panels are added below at their own scale.
    spec.wall, spec.band, spec.plain, spec.windows = None, None, True, False
    spec.shop, spec.porch, spec.stoop, spec.fr_house = False, False, None, None
    return spec


def rectangle(mesh, anchor, axis, outward, offset, width, depth, bottom, top, mat, tile=1.0):
    left = anchor + axis * offset + outward * depth
    right = left + axis * width
    mesh.quad(
        (*left, bottom), (*right, bottom), (*right, top), (*left, top),
        (0, 0), (width / tile, 0), (width / tile, (top - bottom) / tile), (0, (top - bottom) / tile), mat,
    )


def front_side(spec, ring):
    if spec.front is not None and 0 <= spec.front < len(ring):
        return spec.front
    return max(range(len(ring)), key=lambda i: float(np.linalg.norm(ring[(i + 1) % len(ring)] - ring[i])))


def _residential(b, mesh, spec, ring, ground, eave, looks, lite):
    family, wood, render, shutter, attached = spec.swiss_style
    materials = {
        "foundation": looks[b.custom_look(PREFIX + "stone_rubble", (1., 1., 1.))],
        "frame": looks[b.custom_look(PREFIX + "stained_trim", (1., 1., 1.))],
        "timber": looks[b.custom_look(finish(LARCH, spec.seed), (1., 1., 1.))],
        "render": looks[b.custom_look(finish(RENDER, spec.seed), (1., 1., 1.))],
        "glass": looks[b.custom_look("bne_fr_house_glass", (.39, .49, .53))],
        "shutter": looks[b.custom_look(finish(JOINERY, spec.seed), (1., 1., 1.))],
    }
    floors = max(int(spec.floors or 1), 1)
    storey = (eave - ground) / floors
    front = front_side(spec, ring)
    is_resort = family in ("resort", "lodge")
    balcony_edges = {front} if not attached or spec.front is not None else set()
    if family == "resort" and not attached and len(ring) == 4:
        balcony_edges.add((front + 2) % len(ring))

    for i, a in enumerate(ring):
        delta = ring[(i + 1) % len(ring)] - a
        length = float(np.linalg.norm(delta))
        if length < 2.2:
            continue
        axis = delta / length
        out = np.array([axis[1], -axis[0]])
        rectangle(mesh, a, axis, out, 0, length, .025, ground, ground + .52, materials["foundation"], 2.0)
        bays = max(1, min(14, round(length / (3.35 if is_resort else 2.55))))
        pitch = length / bays
        center_bay = bays // 2
        if is_resort and i in balcony_edges:
            strip = pitch * .84
            middle = (center_bay + .5) * pitch
            rectangle(mesh, a, axis, out, middle - strip / 2, strip, .032, ground + .52, eave - .08,
                      materials["render"], 2.0)
        if family == "timber":
            rectangle(mesh, a, axis, out, 0, length, .037, ground + .52, ground + min(storey * .9, 2.4),
                      materials["render"], 2.0)
        if family == "plaster":
            for edge in (.08, length - .36):
                rectangle(mesh, a, axis, out, edge, .28, .04, ground + .53, eave - .12,
                          materials["foundation"], .65)

        for floor in range(floors):
            floor_z = ground + floor * storey
            z1 = floor_z + storey * (.29 if floor == 0 else .24)
            z2 = floor_z + storey * .81
            w = min(pitch * (.55 if is_resort else .47), 2.0)
            for bay in range(bays):
                center = (bay + .5) * pitch
                left = center - w / 2
                if floor == 0 and i == front and bay == center_bay and storey >= 2.2:
                    entrance_w = min(w, 1.55 if is_resort else 1.05)
                    jamb = center - entrance_w / 2
                    top = ground + min(storey * .93, 2.26)
                    rectangle(mesh, a, axis, out, jamb - .09, entrance_w + .18, .060, ground, top,
                              materials["frame"])
                    rectangle(mesh, a, axis, out, jamb, entrance_w, .080, ground + .07, top - .09,
                              materials["glass" if is_resort else "timber"])
                    continue
                rectangle(mesh, a, axis, out, left - .08, w + .16, .055, z1 - .07, z2 + .07, materials["frame"])
                rectangle(mesh, a, axis, out, left, w, .071, z1, z2, materials["glass"])
                if not lite:
                    rectangle(mesh, a, axis, out, center - .022, .044, .077, z1, z2, materials["frame"])
                    if not is_resort and bay % 2 == 0:
                        size = min(.37, .25 * pitch)
                        for x in (left - size - .12, left + w + .12):
                            rectangle(mesh, a, axis, out, x, size, .082, z1, z2, materials["shutter"])
            if floor == 0 or not is_resort or i not in balcony_edges or length < 4.0:
                continue
            deck_length = length * .84
            middle = a + axis * length / 2
            extension = .7 if lite else 1.22
            deck_z = floor_z + .15
            b._box(mesh, middle + out * extension / 2, axis, deck_length / 2, extension / 2,
                   deck_z - .18, deck_z, materials["timber"])
            lip = out * (extension - .06)
            b._box(mesh, middle + lip, axis, deck_length / 2, .055,
                   deck_z + .88, deck_z + .98, materials["frame"])
            if not lite:
                rail_count = min(47, max(3, round(deck_length / .28)))
                for pick in range(rail_count + 1):
                    p = middle + lip + axis * (deck_length * (pick / rail_count - .5))
                    b._box(mesh, p, axis, .035, .045, deck_z, deck_z + .89, materials["timber"])


def _warehouse(b, mesh, spec, ring, ground, eave, looks, lite):
    if (spec.min_h or 0) > .5:
        return
    office = looks[b.custom_look("bne_fr_house_glass", (.35, .45, .52))]
    dark = looks[b.custom_look(b.METALWALL, (.23, .26, .29))]
    door = looks[b.custom_look(WAREHOUSE_DOOR, (1., 1., 1.))]
    trim = looks[b.custom_look(b.PANEL, (.91, .93, .92))]
    base = looks["bne_precast"]
    front = front_side(spec, ring)
    for i, a in enumerate(ring):
        d = ring[(i + 1) % len(ring)] - a
        length = float(np.linalg.norm(d))
        if length < 1.3:
            continue
        axis = d / length
        out = np.array([axis[1], -axis[0]])
        rectangle(mesh, a, axis, out, 0, length, .042, ground, min(eave, ground + .76), base, 2.0)
        if eave - ground > 3:
            rectangle(mesh, a, axis, out, 0, length, .044, eave - .32, eave - .02, trim, 4.0)
        if i != front or length < 5.4 or eave - ground < 3.1:
            continue
        office_w = min(length * .25, 13) if length >= 15 else 0
        usable = length - office_w
        dock_count = min(24 if not lite else 12, max(1, int(usable / 5.3)))
        bay_pitch = usable / dock_count
        upper = min(ground + 4.6, eave - .4)
        for bay in range(dock_count):
            center = (bay + .5) * bay_pitch
            wide = min(3.45, bay_pitch * .70)
            x = center - wide / 2
            rectangle(mesh, a, axis, out, x - .19, wide + .38, .133, ground + .08, upper + .07, dark, 2.3)
            rectangle(mesh, a, axis, out, x, wide, .144, ground + .23, upper - .18, door, .95)
            if not lite:
                # Short dock shelter roof and side bumpers, kept close to the shell.
                p = a + axis * center + out * .40
                b._box(mesh, p, axis, wide / 2 + .16, .39, upper, upper + .18, dark)
                for side in (-1, 1):
                    q = p + axis * side * (wide / 2 + .10)
                    b._box(mesh, q, axis, .07, .26, ground + .22, upper, dark)
        if office_w:
            x = usable + min(1.0, office_w * .15)
            ww = length - x - .6
            step = min(2.5, (eave - ground) / 2.2)
            for i_floor in range(2):
                h = ground + .9 + i_floor * step
                hh = min(h + 1.4, eave - .42)
                if hh <= h:
                    continue
                rectangle(mesh, a, axis, out, x - .12, ww + .24, .06, h - .10, hh + .10, trim, 2)
                rectangle(mesh, a, axis, out, x, ww, .08, h, hh, office, 3)
                for col in range(1, max(2, round(ww / 1.55))):
                    n = max(2, round(ww / 1.55))
                    rectangle(mesh, a, axis, out, x + ww * col / n, .05, .096, h, hh, dark)


def details(buildings, mesh, spec, ring, ground, eave, looks, lite):
    if not spec.swiss_style or eave - ground < 2.2:
        return
    if spec.swiss_style[0] == "warehouse":
        _warehouse(buildings, mesh, spec, ring, ground, eave, looks, lite)
    else:
        _residential(buildings, mesh, spec, ring, ground, eave, looks, lite)

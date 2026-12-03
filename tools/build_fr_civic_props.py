"""Original low-poly French stone fountain basins. Build from the repository root."""

import json
import math
from pathlib import Path
import uuid

from build_rail_crossing_props import Mesh, write_dae
from build_fr_town_props import beam, loft, polar


OUT = Path(__file__).resolve().parents[1] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_civic_props'
STONE, TRIM, BASE, METAL, WATER, RIPPLE, JET = ('bne_fr_fountain_' + m for m in (
    'stone', 'trim', 'base', 'bronze', 'water', 'ripple', 'jet',
))
PALETTE = {
    STONE: ((.51, .48, .42), 0., .89),
    TRIM: ((.67, .63, .55), 0., .80),
    BASE: ((.35, .34, .31), 0., .88),
    METAL: ((.12, .22, .18), .62, .46),
    WATER: ((.039, .19, .21), .11, .22),
    RIPPLE: ((.10, .30, .31), .09, .24),
    JET: ((.37, .60, .63), .04, .30),
}


def ring(radius, z, circle):
    return [(radius * x, radius * y, z) for x, y in circle]


def profile(mesh, circle, runs):
    """Loft outer stepped mouldings upward and basin walls inward."""
    start_r, start_z, _ = runs[0]
    lower = ring(start_r, start_z, circle)
    for r, z, material in runs[1:]:
        upper = ring(r, z, circle)
        loft(mesh, material, lower, upper)
        lower = upper


def water_plane(mesh, circle, radius, z, detail):
    inner = .22
    for fraction in ((.26, .52, .79) if detail else (.52,)):
        edge = radius * fraction
        profile(mesh, circle, [(edge + .024, z, RIPPLE), (edge, z, RIPPLE), (inner, z, WATER)])
        inner = edge + .024
    profile(mesh, circle, [(radius, z, WATER), (inner, z, WATER)])
    mesh.face(WATER, ring(.22, z, circle))


def arc(mesh, angle, start, end, rise, detail):
    """Two narrow crossed strips make a readable water jet from either side."""
    dx, dy = math.cos(angle), math.sin(angle)
    segments = 7 if detail else 3
    for blade in (0, 1):
        last = None
        for i in range(segments + 1):
            t = i / segments
            r = start[0] + (end[0] - start[0]) * t
            z = start[1] + (end[1] - start[1]) * t + 4 * rise * t * (1 - t)
            a = .025 - .013 * t
            d = (-dy * a, dx * a, 0.) if blade == 0 else (0., 0., a)
            edge = ((dx * r - d[0], dy * r - d[1], z - d[2]), (dx * r + d[0], dy * r + d[1], z + d[2]))
            if last is not None:
                mesh.face(JET, [last[0], last[1], edge[1], edge[0]])
            last = edge


def fountain(octagon, detail):
    mesh = Mesh(12 if detail else 8)
    sides = 8 if octagon else 28 if detail else 12
    circle = polar(sides)
    rim_top = .66 if octagon else .55
    profile(mesh, circle, [(2.32, -.10, BASE), (2.40, .10, BASE), (2.40, .17, TRIM), (2.20, .23, BASE),
                           (2.23, rim_top - .095, STONE), (2.35, rim_top - .045, TRIM),
                           (2.33, rim_top, TRIM), (2.06, rim_top, TRIM), (2.02, .22, BASE)])
    water_plane(mesh, circle, 2.055, rim_top - .09, detail)
    column = polar(mesh.segs)
    profile(mesh, column, [(.50, .24, BASE), (.50, .56, BASE), (.33, .67, TRIM), (.24, .89, STONE),
                           (.24, 1.20, STONE), (.30, 1.27, TRIM), (.45, 1.44, TRIM), (.63, 1.47, TRIM),
                           (.65, 1.54, TRIM), (.48, 1.57, TRIM), (.20, 1.51, STONE)])
    mesh.cylinder(METAL, 0., 0., 1.50, 1.73, .14)
    mesh.cylinder(METAL, 0., 0., 1.72, 1.82 if octagon else 1.75, .075)
    if detail:
        for z in (.84, 1.16, 1.375):
            radius = .277 if z < 1.2 else .405
            profile(mesh, column, [(radius-.014, z-.024, STONE), (radius, z-.01, TRIM),
                                   (radius, z+.01, TRIM), (radius-.014, z+.024, STONE)])
        for u, v in polar(8 if octagon else 14):
            # A narrow recess between coping stones.
            beam(mesh, BASE, (2.107*u, 2.107*v, rim_top+.001),
                 (2.30*u, 2.30*v, rim_top+.001), .008)
    for x, y in polar((6 if octagon else 4) if detail else 2):
        arc(mesh, math.atan2(y, x), (.17, 1.67), (1.63, rim_top - .065), .22 if octagon else .15, detail)
    arc(mesh, .45, (.045, 1.80), (.60, 1.51), .88 if octagon else .63, detail)
    return mesh


def mirror(detail):
    mesh = Mesh()
    outer = [(-4.8, -2.30), (-4.7, -2.4), (4.7, -2.4), (4.8, -2.30),
             (4.8, 2.30), (4.7, 2.4), (-4.7, 2.4), (-4.8, 2.30)]
    profile(mesh, outer, [(1., -.12, BASE), (1., .08, BASE), (.995, .101, TRIM), (.958, .101, TRIM),
                          (.955, .071, BASE)])
    mesh.face(WATER, ring(.955, .078, outer))
    if detail:
        for x in (-2.6, -.85, .85, 2.6):
            profile(mesh, [(x + .64 * u, .38 * v) for u, v in polar(16)],
                    [(1., .079, WATER), (.965, .079, RIPPLE)])
        for x in (-3.45, -2.30, -1.15, 0., 1.15, 2.30, 3.45):
            for side in (-1., 1.):
                # The coping remains inside the basin's surveyed extents.
                beam(mesh, BASE, (x, side*2.306, .102), (x, side*2.384, .102), .006)
        for side in (-1., 1.):
            mesh.box(METAL, (side*4.63, 0., .085), (.019, .129, .013))
            for y in (-.088, -.044, 0., .044, .088):
                mesh.box(BASE, (side*4.627, y, .100), (.014, .006, .003))
    return mesh


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    for model, octagon in (('round', False), ('octagonal', True)):
        name = 'bne_fr_fountain_' + model
        col = Mesh(8 if octagon else 12)
        col.cylinder(BASE, 0., 0., -.10, .56 if octagon else .48, 2.25)
        write_dae(out / f'{name}.dae', name, [(48, fountain(octagon, True)), (6, fountain(octagon, False))], col)
    name = 'bne_fr_fountain_mirror'
    write_dae(out / f'{name}.dae', name, [(38, mirror(True)), (5, mirror(False))], Mesh())
    materials = {name: {'name': name, 'class': 'Material', 'mapTo': name, 'version': 1.5,
                        'persistentId': str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth:' + name)),
                        'doubleSided': name == JET,
                        'Stages': [{'baseColorFactor': [*color, 1.], 'metallicFactor': metal, 'roughnessFactor': rough}]}
                 for name, (color, metal, rough) in PALETTE.items()}
    (out / 'main.materials.json').write_text(json.dumps(materials, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()

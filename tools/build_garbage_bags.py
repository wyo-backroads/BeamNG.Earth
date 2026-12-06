"""Build an original compact curbside pile of tied garbage bags."""

import json
import math
from pathlib import Path
import uuid

import npyfirst  # noqa: F401
import numpy as np

from build_rail_crossing_props import Mesh, write_dae


OUT = Path(__file__).resolve().parents[1] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/street_furniture'
NAME = 'bne_garbage_bags'
BLACK = 'bne_bag_black'
CHARCOAL = 'bne_bag_charcoal'
GREEN = 'bne_bag_green'
TIE = 'bne_bag_tie'
PALETTE = {
    BLACK: ((.018, .020, .023), .33),
    CHARCOAL: ((.042, .045, .051), .37),
    GREEN: ((.026, .049, .040), .41),
    TIE: ((.17, .175, .16), .61),
}


def bag(mesh, material, center, radii, height, angle, folds, detail):
    """Loft a wrinkled bag up to a gathered neck and two asymmetric folded tabs."""
    x, y = center
    width, depth = radii
    count = mesh.segs
    profile = (
        (0., .55), (.09, .85), (.29, 1.), (.52, .93), (.71, .80),
        (.84, .57), (.93, .30), (.96, .13),
    ) if detail else ((0., .53), (.23, .97), (.59, .89), (.81, .58), (.96, .14))
    rings = []
    for z, radius in profile:
        ring = []
        for i in range(count):
            u = i * math.tau / count
            r = radius * (1. + .073 * math.sin(folds * u + z * 4. + angle)
                           + .038 * math.cos(2 * u - z * 5. + angle))
            ring.append((x + width * r * math.cos(u) + width * .22 * z * math.cos(angle),
                         y + depth * r * math.sin(u) + depth * .22 * z * math.sin(angle),
                         height * z))
        rings.append(ring)
    mesh.face(material, rings[0][::-1])
    first_side = len(mesh.p)
    for low, high in zip(rings, rings[1:]):
        for i in range(count):
            j = (i + 1) % count
            mesh.face(material, (low[i], low[j], high[j]))
            mesh.face(material, (low[i], high[j], high[i]))
    if detail:
        normals = {}
        for point, normal in zip(mesh.p[first_side:], mesh.n[first_side:]):
            key = tuple(point)
            normals[key] = normals.get(key, np.zeros(3)) + normal
        for i in range(first_side, len(mesh.p)):
            normal = normals[tuple(mesh.p[i])]
            mesh.n[i] = normal / np.linalg.norm(normal)
    mesh.face(material, rings[-1])

    cx, cy, _ = tuple(sum(p[i] for p in rings[-1]) / count for i in range(3))
    nx, ny = math.cos(angle), math.sin(angle)
    for sign, width_factor in ((-1, .30), (1, .39)):
        tip = (cx + nx * sign * width * width_factor, cy + ny * sign * depth * width_factor,
               height * (1.07 if sign == 1 else 1.035))
        base = (cx - ny * width * .13, cy + nx * width * .13, height * .94)
        other = (cx + ny * width * .13, cy - nx * width * .13, height * .95)
        ridge = (cx + nx * sign * width * .10, cy + ny * sign * depth * .10, height * 1.045)
        for a, b, c in ((base, other, tip), (base, ridge, other), (other, ridge, tip), (tip, ridge, base)):
            mesh.face(material, (a, b, c) if sign == 1 else (a, c, b))
    if detail:
        mesh.cylinder(TIE, cx, cy, height * .958, height * .985, width * .15)


def pile(detail):
    mesh = Mesh(14 if detail else 6)
    bag(mesh, CHARCOAL, (.016, .082), (.119, .140), .475, .75, 5, detail)
    bag(mesh, BLACK, (-.112, -.072), (.125, .123), .322, 2.6, 4, detail)
    bag(mesh, GREEN, (.121, -.099), (.114, .120), .274, 5.4, 6, detail)
    return mesh


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    collision = Mesh(4)
    collision.box(BLACK, (0., -.04, .112), (.227, .163, .112))
    collision.box(BLACK, (.021, .075, .284), (.095, .097, .135))
    write_dae(OUT / f'{NAME}.dae', NAME, [(24, pile(True)), (2, pile(False))], collision)
    materials = {
        name: {
            'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
            'persistentId': str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth:garbage-bags:' + name)),
            'Stages': [{'baseColorFactor': [*color, 1.], 'roughnessFactor': roughness, 'metallicFactor': 0.}],
        }
        for name, (color, roughness) in PALETTE.items()
    }
    (OUT / 'main.materials.json').write_text(json.dumps(materials, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()

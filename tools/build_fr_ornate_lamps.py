"""Build the historic French city lantern from original cast-iron profiles."""

try:
    import npyfirst  # noqa: F401  (apply the server's numerical guard before NumPy)
except ModuleNotFoundError as exc:
    if exc.name != "npyfirst":
        raise
    if __package__:
        from . import npyfirst  # noqa: F401
    elif __name__ == "__main__":
        raise

import argparse
import json
import math
from pathlib import Path
import uuid

from build_rail_crossing_props import Mesh, write_dae


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_ornate_lamps'
NAME = 'bne_fr_ornate_lantern'
IRON = 'bne_fr_ornate_iron'
TRIM = 'bne_fr_ornate_trim'
GLASS = 'bne_fr_ornate_glass'


def _lathe(mesh, material, profile, sides, phase=0.):
    rings = [[(r * math.cos(phase + i * math.tau / sides),
               r * math.sin(phase + i * math.tau / sides), z) for i in range(sides)] for r, z in profile]
    for lower, upper in zip(rings, rings[1:]):
        for i in range(sides):
            j = (i + 1) % sides
            mesh.face(material, [lower[i], lower[j], upper[j], upper[i]])
    mesh.face(material, rings[0][::-1])
    mesh.face(material, rings[-1])


def _rib(mesh, material, bottom, top, half):
    import numpy as np

    a, b = np.array(bottom), np.array(top)
    direction = b - a
    length = float(np.linalg.norm(direction))
    along = direction / length
    side = np.cross(along, [0., 1., 0.])
    side /= np.linalg.norm(side)
    mesh.box(material, (a + b) * .5, (half, half, length * .5), (side, np.cross(along, side), along))


def model(detail=0):
    mesh = Mesh()
    sides = (12, 8, 6)[detail]
    plinth = [(.24, -.025), (.24, .055), (.205, .15), (.166, .19), (.166, .25),
              (.135, .33), (.135, .72), (.16, .75), (.16, .82), (.099, .88)]
    if detail == 2:
        plinth = [plinth[i] for i in (0, 1, 3, 6, 8, 9)]
    _lathe(mesh, IRON, plinth, sides, math.pi / sides)
    shaft = [(.098, .87), (.092, 1.02), (.072, 1.19), (.066, 2.22), (.052, 3.74),
             (.074, 3.83), (.104, 3.89), (.104, 3.949), (.08, 3.98), (.12, 4.055), (.11, 4.19)]
    if detail == 2:
        shaft = [shaft[i] for i in (0, 2, 4, 6, 10)]
    _lathe(mesh, IRON, shaft, sides)
    if detail < 2:
        _lathe(mesh, TRIM, [(.106, .954), (.106, .986), (.092, 1.018)], sides)
        _lathe(mesh, TRIM, [(.078, 1.21), (.078, 1.25)], sides)
        _lathe(mesh, TRIM, [(.070, 2.255), (.075, 2.28), (.070, 2.305)], sides)
        _lathe(mesh, TRIM, [(.110, 3.90), (.110, 3.931), (.106, 3.95)], sides)
    if detail == 0:
        for i in range(8):
            a = i * math.tau / 8
            x, y = math.cos(a), math.sin(a)
            _rib(mesh, TRIM, (.135*x, .135*y, .32), (.136*x, .136*y, .72), .011)
            _rib(mesh, TRIM, (.092*x, .092*y, 1.012), (.066*x, .066*y, 1.64), .009)
        for sign in (-1, 1):
            for a, b in zip(((0., 0., 3.98), (.13, 0., 4.10), (.185, 0., 4.12)),
                            ((.13, 0., 4.10), (.185, 0., 4.12), (.165, 0., 4.19))):
                _rib(mesh, IRON, (sign*a[0], 0., a[2]), (sign*b[0], 0., b[2]), .018)
                _rib(mesh, IRON, (0., sign*a[0], a[2]), (0., sign*b[0], b[2]), .018)

    # The hinged square lantern narrows toward the post, under a hipped crown.
    angle = math.pi * .25
    _lathe(mesh, IRON, [(.13, 4.15), (.202, 4.19), (.211, 4.24), (.208, 4.265)], 4, angle)
    _lathe(mesh, GLASS, [(.195, 4.255), (.327, 4.805)], 4, angle)
    for i in range(4):
        a = angle + i * math.pi * .5
        x, y = math.cos(a), math.sin(a)
        _rib(mesh, IRON, (.199*x, .199*y, 4.239), (.333*x, .333*y, 4.822), .016)
    _lathe(mesh, IRON, [(.339, 4.78), (.36, 4.808), (.36, 4.85),
                        (.282, 4.895), (.12, 4.993), (.089, 5.039)], 4, angle)
    _lathe(mesh, IRON, [(.082, 5.023), (.068, 5.08), (.056, 5.148), (.027, 5.177), (.012, 5.2)], sides)
    if detail < 2:
        _lathe(mesh, TRIM, [(.076, 5.061), (.076, 5.084)], sides)
    return mesh


def collision():
    mesh = Mesh()
    mesh.box(IRON, (0., 0., .4375), (.24, .24, .4625))
    mesh.box(IRON, (0., 0., 2.536), (.115, .115, 1.636))
    return mesh


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    path = out / (NAME + '.dae')
    write_dae(path, NAME, [(96, model(0)), (24, model(1)), (2, model(2))], collision())
    path.write_text(path.read_text().replace('tools/build_rail_crossing_props.py', 'tools/build_fr_ornate_lamps.py'))
    stages = {
        IRON: {'baseColorFactor': [.044, .082, .102, 1.], 'metallicFactor': .57, 'roughnessFactor': .45},
        TRIM: {'baseColorFactor': [.085, .125, .142, 1.], 'metallicFactor': .58, 'roughnessFactor': .38},
        GLASS: {'baseColorFactor': [.74, .77, .72, 1.], 'metallicFactor': 0., 'roughnessFactor': .28,
                'emissiveFactor': [0., 0., 0.], 'emissiveIntensityNits': -1},
    }
    materials = {name: {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
                        'persistentId': str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth:fr-ornate-lamps:' + name)),
                        'Stages': [stage]} for name, stage in stages.items()}
    (out / 'main.materials.json').write_text(json.dumps(materials, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    build(parser.parse_args().out)

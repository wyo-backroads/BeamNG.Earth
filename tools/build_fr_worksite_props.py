"""Build parked equipment and materials for the French worksite scenery pass."""

try:
    import npyfirst  # noqa: F401  (apply the server's numerical guard before NumPy)
except ModuleNotFoundError as exc:
    if exc.name != "npyfirst":
        raise
    if __package__:
        from . import npyfirst  # noqa: F401
    elif __name__ == "__main__":
        raise

import json
import math
from pathlib import Path
import uuid

from build_rail_crossing_props import Mesh, write_dae
import numpy as np


OUT = (Path(__file__).resolve().parents[1] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/'
       'beamngEarth/fr_worksite_props')
PALETTE = {
    'yellow': ((.91, .49, .067), .20, .52),
    'dark_yellow': ((.61, .284, .047), .16, .66),
    'rubber': ((.046, .051, .055), 0., .92),
    'track': ((.098, .101, .100), .10, .83),
    'iron': ((.193, .203, .197), .42, .63),
    'zinc': ((.57, .59, .56), .70, .50),
    'glass': ((.098, .190, .233), .23, .26),
    'ivory': ((.78, .78, .72), .11, .68),
    'blue': ((.116, .269, .382), .18, .57),
    'timber': ((.42, .292, .155), 0., .90),
    'concrete': ((.56, .55, .51), 0., .94),
    'red': ((.67, .107, .069), .12, .73),
    'orange': ((.77, .238, .075), .13, .78),
}


def mat(key):
    return 'bne_fr_worksite_' + key


def block(mesh, key, center, half):
    mesh.box(mat(key), center, half)


def beam(mesh, key, a, b, width, depth=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    delta = b - a
    length = float(np.linalg.norm(delta))
    axis = delta / length
    other = np.cross((0., 1., 0.), axis)
    other /= np.linalg.norm(other)
    mesh.box(mat(key), (a + b) * .5, (length * .5, width, width if depth is None else depth),
             (axis, other, np.cross(axis, other)))


def cylinder(mesh, key, axis, start, end, inner=0.):
    """Three-member ring or solid cylinder, with signed ends from start to end."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    forward = b - a
    forward /= np.linalg.norm(forward)
    span = np.cross(forward, (0., 0., 1.) if abs(forward[2]) < .9 else (0., 1., 0.))
    span /= np.linalg.norm(span)
    cross = np.cross(forward, span)
    unit = [span*math.cos(i*math.tau/mesh.segs) + cross*math.sin(i*math.tau/mesh.segs) for i in range(mesh.segs)]
    rings = [np.asarray([at + v*radius for v in unit]) for at, radius in ((a, axis), (b, axis), (a, inner), (b, inner))]
    for i in range(mesh.segs):
        j = (i + 1) % mesh.segs
        front, back, front_lip, back_lip = rings
        mesh.face(mat(key), (front[i], front[j], back[j], back[i]))
        if inner:
            mesh.face(mat(key), (front_lip[j], front_lip[i], back_lip[i], back_lip[j]))
            mesh.face(mat(key), (front[j], front[i], front_lip[i], front_lip[j]))
            mesh.face(mat(key), (back[i], back[j], back_lip[j], back_lip[i]))
    if not inner:
        mesh.face(mat(key), rings[0][::-1])
        mesh.face(mat(key), rings[1])


def prism_y(mesh, key, outline, y0, y1):
    """Extrude a counterclockwise convex XZ outline along the model's Y axis."""
    near = [(x, y0, z) for x, z in outline]
    far = [(x, y1, z) for x, z in outline]
    mesh.face(mat(key), near)
    mesh.face(mat(key), far[::-1])
    for i in range(len(near)):
        j = (i + 1) % len(near)
        mesh.face(mat(key), (near[j], near[i], far[i], far[j]))


def excavator(detail):
    mesh = Mesh(14 if detail else 8)
    track = ((-1.44, .12), (-1.31, .035), (.62, .035), (.76, .17),
             (.76, .34), (.59, .46), (-1.30, .46), (-1.44, .34))
    for side in (-1., 1.):
        y = side * .62
        prism_y(mesh, 'rubber', track, y-.19, y+.19)
        block(mesh, 'track', (-.34, y, .248), (.96, .116, .137))
        if detail:
            for x in (-1.19, -.85, -.51, -.17, .17, .51):
                face = y + side*.202
                cylinder(mesh, 'iron', .125, (x, face-.032, .245), (x, face+.032, .245))
                cylinder(mesh, 'zinc', .032, (x, face-.039, .245), (x, face+.039, .245))
            for i in range(15):
                x = -1.29 + i*.134
                for z in (.043, .451):
                    block(mesh, 'track', (x, y, z), (.024, .198, .016))
    cylinder(mesh, 'iron', .40, (-.36, 0., .35), (-.36, 0., .68))
    block(mesh, 'dark_yellow', (-.43, 0., .76), (.96, .71, .17))
    engine = ((-1.43, .77), (-1.34, .97), (-.68, 1.20), (.32, 1.18), (.37, .79))
    prism_y(mesh, 'yellow', engine[::-1], -.68, .68)
    block(mesh, 'yellow', (-.43, -.27, 1.72), (.57, .39, .54))
    block(mesh, 'rubber', (-.43, -.27, 2.29), (.59, .41, .066))
    block(mesh, 'glass', (-.40, -.669, 1.81), (.465, .013, .335))
    block(mesh, 'glass', (.151, -.27, 1.82), (.013, .31, .342))
    block(mesh, 'glass', (-.38, .131, 1.83), (.475, .013, .345))
    if detail:
        for y in (-.669, .132):
            block(mesh, 'iron', (-.41, y, 1.79), (.026, .013, .379))
        block(mesh, 'zinc', (.171, -.27, 1.83), (.014, .013, .318))
        block(mesh, 'zinc', (-.28, -.692, 1.39), (.08, .01, .018))
        block(mesh, 'zinc', (-.54, -.692, .911), (.28, .09, .045))
        for x in np.arange(-1.31, -.75, .073):
            block(mesh, 'rubber', (x, .687, 1.021), (.018, .006, .068))
        for y in (-.62, .10):
            block(mesh, 'ivory', (-.423, y, 2.31), (.095, .045, .027))
    a, b, c, d = (.16, .37, 1.02), (.70, .37, 2.12), (1.37, .37, 2.02), (1.68, .37, .66)
    beam(mesh, 'yellow', a, b, .119, .133)
    beam(mesh, 'yellow', b, c, .114, .112)
    beam(mesh, 'dark_yellow', c, d, .084, .092)
    bucket = ((1.53, .52), (1.61, .18), (1.75, .09), (2.09, .115), (2.19, .31),
              (1.99, .30), (1.81, .48), (1.76, .58))
    prism_y(mesh, 'iron', bucket, .075, .665)
    if detail:
        beam(mesh, 'iron', (.14, .37, .88), (.50, .37, 1.54), .059)
        beam(mesh, 'zinc', (.50, .37, 1.54), (.74, .37, 1.98), .027)
        beam(mesh, 'iron', (.78, .37, 2.16), (1.26, .37, 2.13), .037)
        beam(mesh, 'zinc', (1.26, .37, 2.13), (1.51, .37, 1.74), .021)
        for x, _, z in (a, b, c, d):
            cylinder(mesh, 'iron', .081, (x, .211, z), (x, .529, z))
        for y in (.14, .37, .60):
            block(mesh, 'zinc', (2.10, y, .168), (.108, .045, .035))
    return mesh


def pipes(detail):
    mesh = Mesh(18 if detail else 10)
    for x in (-1.04, 1.04):
        block(mesh, 'timber', (x, 0., .08), (.18, .81, .08))
        for y in (-.70, .70):
            block(mesh, 'timber', (x, y, .44), (.12, .09, .38))
    for y, z in ((-.47, .395), (0., .395), (.47, .395), (-.235, .802), (.235, .802)):
        cylinder(mesh, 'concrete', .233, (-1.28, y, z), (1.28, y, z), .177)
        if detail:
            for x in (-1.13, .97):
                cylinder(mesh, 'zinc', .237, (x, y, z), (x+.035, y, z), .233)
    return mesh


def cabin(detail):
    mesh = Mesh(10)
    for x in (-1.49, 1.49):
        for y in (-.85, .85):
            block(mesh, 'concrete', (x, y, .10), (.17, .15, .10))
    block(mesh, 'iron', (0., 0., .27), (1.78, 1.00, .09))
    block(mesh, 'ivory', (0., 0., 1.35), (1.76, .93, 1.00))
    block(mesh, 'blue', (0., 0., 2.38), (1.83, 1.04, .10))
    block(mesh, 'blue', (-1.00, -.941, 1.30), (.33, .027, .91))
    for x in (.13, .97):
        block(mesh, 'iron', (x, -.951, 1.55), (.29, .030, .32))
        block(mesh, 'glass', (x, -.982, 1.55), (.244, .009, .277))
    block(mesh, 'zinc', (-1.02, -1.12, .105), (.42, .19, .105))
    block(mesh, 'glass', (-1.774, .08, 1.52), (.014, .32, .32))
    if detail:
        for x in np.arange(-.62, 1.70, .096):
            block(mesh, 'ivory', (x, .934, 1.38), (.017, .017, .91))
        for y in np.arange(-.82, .90, .12):
            block(mesh, 'ivory', (1.767, y, 1.37), (.024, .021, .93))
        for x in (.13, .97):
            block(mesh, 'ivory', (x, -.995, 1.55), (.013, .016, .285))
            block(mesh, 'ivory', (x, -.997, 1.26), (.295, .055, .026))
        block(mesh, 'zinc', (-.762, -.976, 1.25), (.048, .036, .028))
        for x in (-1.71, 1.71):
            for y in (-.924, .924):
                block(mesh, 'blue', (x, y, 1.36), (.063, .055, 1.00))
    return mesh


def barrier_stack(detail):
    mesh = Mesh()
    for y in (-.54, .54):
        block(mesh, 'timber', (0., y, .075), (1.24, .105, .075))
    for x in (-1.01, -.51, 0., .51, 1.01):
        block(mesh, 'timber', (x, 0., .173), (.145, .665, .026))
    for y in (-.43, 0., .43):
        for k, z in enumerate((.20, .63)):
            key = 'ivory' if k % 2 else 'orange'
            profile = ((-1.14, z), (1.14, z), (1.10, z+.22), (.99, z+.38),
                       (-.99, z+.38), (-1.10, z+.22))
            prism_y(mesh, key, profile, y-.17, y+.17)
            if detail:
                for x in (-.57, .57):
                    block(mesh, 'red' if k else 'ivory', (x, y-.171, z+.21), (.135, .008, .102))
    if detail:
        for x in (-.85, .85):
            for y in (-.608, .608):
                block(mesh, 'iron', (x, y, .586), (.029, .008, .437))
            block(mesh, 'iron', (x, 0., 1.016), (.029, .609, .006))
    return mesh


MODELS = {'excavator': (excavator, (-1.45, -.87, 0., 2.22, .87, 2.39)),
          'pipes': (pipes, (-1.29, -.81, 0., 1.29, .81, 1.04)),
          'cabin': (cabin, (-1.84, -1.31, 0., 1.84, 1.05, 2.48)),
          'barriers': (barrier_stack, (-1.25, -.67, 0., 1.25, .67, 1.03))}


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    materials = {}
    for key, (colour, metal, roughness) in PALETTE.items():
        name = mat(key)
        materials[name] = {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
                           'persistentId': str(uuid.uuid5(uuid.NAMESPACE_OID, 'BeamNGEarth/' + name)),
                           'Stages': [{'baseColorFactor': [*colour, 1.0], 'roughnessFactor': roughness,
                                       'metallicFactor': metal}]}
    for suffix, (shape, bounds) in MODELS.items():
        lo, hi = np.asarray(bounds[:3]), np.asarray(bounds[3:])
        collision = Mesh()
        block(collision, 'iron', (lo + hi)*.5, (hi - lo)*.5)
        name = 'bne_fr_site_' + suffix
        write_dae(OUT / f'{name}.dae', name, [(30, shape(True)), (10, shape(False))], collision)
    (OUT / 'main.materials.json').write_text(json.dumps(materials, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()

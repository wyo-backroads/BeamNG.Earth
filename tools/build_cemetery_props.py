"""Build four low-poly cemetery props with local +Y at the head of each grave."""

import json
import math
from pathlib import Path
import uuid

from build_fr_town_props import loft
from build_rail_crossing_props import Mesh, write_dae


OUT = (Path(__file__).resolve().parents[1]
       / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/cemetery_props')
BASE, GRANITE, LIMESTONE, POLISHED = ('bne_cemetery_' + suffix for suffix in (
    'foundation', 'granite', 'limestone', 'polished',
))
PALETTE = {
    BASE: ((.29, .27, .24), .92),
    GRANITE: ((.41, .43, .46), .67),
    LIMESTONE: ((.65, .60, .51), .86),
    POLISHED: ((.20, .22, .24), .39),
}
FOUNDATION = -.22


def _ring(x, y, z, bevel):
    if not bevel:
        return [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    return [(-x + bevel, -y, z), (x - bevel, -y, z), (x, -y + bevel, z), (x, y - bevel, z),
            (x - bevel, y, z), (-x + bevel, y, z), (-x, y - bevel, z), (-x, -y + bevel, z)]


def _stone(mesh, layers, bevel=0.):
    """Close stepped horizontal profiles with the bottom and top stone faces."""
    first = layers[0]
    lower = _ring(*first[:3], bevel)
    mesh.face(first[3], lower[::-1])
    for x, y, z, material in layers[1:]:
        upper = _ring(x, y, z, bevel)
        loft(mesh, material, lower, upper)
        lower = upper
    mesh.face(layers[-1][3], lower)


def _extrude(mesh, material, profile, y0, y1):
    """Extrude a counterclockwise profile in the X-Z plane along +Y."""
    front = [(x, y0, z) for x, z in profile]
    back = [(x, y1, z) for x, z in profile]
    mesh.face(material, front)
    mesh.face(material, back[::-1])
    loft(mesh, material, back, front)


def _upright_outline(detail):
    half, spring, rise = .35, .72, .24
    crown = [(half * math.cos(math.pi * i / detail), spring + rise * math.sin(math.pi * i / detail))
             for i in range(detail + 1)]
    return [(-half, .22), (half, .22), *crown]


def slab(detail):
    mesh = Mesh()
    if detail:
        _stone(mesh, [(.545, 1.08, FOUNDATION, BASE), (.545, 1.08, .052, BASE),
                      (.515, 1.045, .095, GRANITE), (.49, 1.01, .20, GRANITE),
                      (.465, .985, .265, LIMESTONE), (.438, .958, .278, LIMESTONE)], .058)
        mesh.face(GRANITE, [(-.255, .43, .28), (.255, .43, .28),
                            (.255, .765, .28), (-.255, .765, .28)])
    else:
        _stone(mesh, [(.545, 1.08, FOUNDATION, BASE), (.545, 1.08, .07, BASE),
                      (.438, .958, .28, LIMESTONE)])
    return mesh


def upright(detail):
    mesh = Mesh()
    if detail:
        _stone(mesh, [(.59, 1.085, FOUNDATION, BASE), (.59, 1.085, .036, BASE),
                      (.555, 1.045, .075, LIMESTONE), (.52, 1.01, .19, GRANITE),
                      (.491, .98, .22, GRANITE)], .045)
    else:
        _stone(mesh, [(.59, 1.085, FOUNDATION, BASE), (.59, 1.085, .072, BASE),
                      (.491, .98, .22, GRANITE)])
    _extrude(mesh, GRANITE, _upright_outline(8 if detail else 4), .591, .748)
    if detail:
        arch = [(-.29, .29), (.29, .29), (.29, .71), (.205, .834),
                (0., .898), (-.205, .834), (-.29, .71)]
        mesh.face(POLISHED, [(x, .5895, z) for x, z in arch])
    return mesh


def vault(detail):
    mesh = Mesh()
    if detail:
        _stone(mesh, [(.66, 1.125, FOUNDATION, BASE), (.66, 1.125, .064, BASE),
                      (.625, 1.085, .105, GRANITE), (.583, 1.05, .153, GRANITE),
                      (.58, 1.014, .40, LIMESTONE), (.615, 1.06, .442, GRANITE)], .048)
    else:
        _stone(mesh, [(.66, 1.125, FOUNDATION, BASE), (.66, 1.125, .105, BASE),
                      (.583, 1.05, .153, GRANITE), (.615, 1.06, .442, LIMESTONE)])
    cover = [(-.615, .442), (.615, .442), (.592, .505), (0., .62), (-.592, .505)]
    _extrude(mesh, GRANITE, cover, -1.06, 1.06)
    if detail:
        plaque = [(-.25, .23), (.25, .23), (.25, .362), (-.25, .362)]
        mesh.face(POLISHED, [(x, -1.052 + .036 * (z - .153) / (.40 - .153), z) for x, z in plaque])
    return mesh


def memorial(detail):
    mesh = Mesh()
    layers = [(.93, .93, FOUNDATION, BASE), (.93, .93, .08, BASE),
              (.84, .84, .155, LIMESTONE), (.76, .76, .19, GRANITE),
              (.61, .61, .30, LIMESTONE), (.61, .57, .49, LIMESTONE),
              (.53, .49, .60, GRANITE), (.43, .30, .75, LIMESTONE),
              (.34, .23, 2.18, LIMESTONE), (.30, .20, 2.32, GRANITE),
              (.21, .15, 2.40, LIMESTONE)]
    _stone(mesh, layers if detail else [layers[i] for i in (0, 1, 4, 6, 7, 8, 10)], .057 if detail else 0.)
    if detail:
        plaque = [(-.277, .93), (.277, .93), (.253, 1.55), (-.253, 1.55)]
        mesh.face(POLISHED, [(x, -.301 + .07 * (z - .75) / (2.18 - .75), z) for x, z in plaque])
    return mesh


def collision(kind):
    mesh = Mesh()
    half_x, half_y, top = {
        'grave_slab': (.525, 1.05, .26),
        'grave_upright': (.565, 1.065, .22),
        'grave_vault': (.60, 1.03, .51),
        'memorial': (.81, .81, .19),
    }[kind]
    mesh.box(BASE, (0., 0., (FOUNDATION + top) / 2), (half_x, half_y, (top - FOUNDATION) / 2))
    if kind == 'grave_upright':
        _extrude(mesh, BASE, _upright_outline(4), .595, .745)
    if kind == 'memorial':
        _stone(mesh, [(.49, .46, .19, BASE), (.46, .43, .59, BASE), (.405, .30, .76, BASE),
                      (.30, .211, 2.17, BASE), (.20, .145, 2.39, BASE)])
    return mesh


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    shapes = {'grave_slab': slab, 'grave_upright': upright, 'grave_vault': vault, 'memorial': memorial}
    for kind, model in shapes.items():
        name = f'bne_cemetery_{kind}'
        write_dae(out / f'{name}.dae', name, [(34, model(True)), (2, model(False))], collision(kind))
    materials = {
        name: {'name': name, 'class': 'Material', 'mapTo': name, 'version': 1.5,
               'persistentId': str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth:' + name)),
               'Stages': [{'baseColorFactor': [*colour, 1.], 'metallicFactor': 0., 'roughnessFactor': roughness}]}
        for name, (colour, roughness) in PALETTE.items()
    }
    (out / 'main.materials.json').write_text(json.dumps(materials, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()

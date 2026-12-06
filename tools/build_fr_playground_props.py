"""Build the original French playground ForestItem meshes. Units are metres, Z up."""

import json
from pathlib import Path
import uuid

from build_fr_town_props import beam, loft
from build_rail_crossing_props import Mesh, write_dae


OUT = Path(__file__).resolve().parents[1] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_playgrounds'
WOOD, RUBBER, RED, TEAL, YELLOW, STEEL = ('bne_fr_play_' + suffix for suffix in (
    'wood', 'rubber', 'red', 'teal', 'yellow', 'steel',
))
PALETTE = {
    WOOD: ((.46, .29, .16), 0., .84),
    RUBBER: ((.046, .052, .051), 0., .84),
    RED: ((.64, .045, .028), 0., .49),
    TEAL: ((.026, .30, .29), 0., .53),
    YELLOW: ((.87, .51, .035), 0., .55),
    STEEL: ((.59, .64, .65), .67, .42),
}


def slide(detail=False, collision=False):
    mesh = Mesh(12 if detail else 6)
    for x in (-.51, .51):
        for y in (-.49, .49):
            beam(mesh, WOOD, (x, y, -.26), (x, y, 2.13 if y < 0 or not collision else 1.87), .069)
    mesh.box(WOOD, (0., 0., 1.045), (.52, .52, .065))
    for x in (-.52, .52):
        mesh.box(TEAL, (x, .01, 1.48), (.046, .46, .29))
        beam(mesh, RED, (x, -1.38, -.25), (x, -.52, 1.72), .027)
    # The ladder and chute leave the play tower in opposite directions.
    for z, y in ((.22, -1.18), (.45, -1.08), (.68, -.98), (.91, -.88)):
        beam(mesh, STEEL, (-.48, y, z), (.48, y, z), .025)
    chute = [( .51, 1.11), (.77, 1.06), (1.01, .92), (1.71, .39), (2.02, .22), (2.30, .20)]
    if not detail:
        chute = [chute[i] for i in (0, 2, 4, 5)]
    # A shallow closed cross section of folded stainless steel with raised coloured edges.
    strips = [[(-.43, y, z + .085), (-.40, y, z + .035), (-.34, y, z),
               (.34, y, z), (.40, y, z + .035), (.43, y, z + .085),
               (.43, y, z + .038), (.35, y, z - .028), (-.35, y, z - .028),
               (-.43, y, z + .038)] for y, z in chute]
    mesh.face(STEEL, strips[0][::-1])
    mesh.face(STEEL, strips[-1])
    for back, front in zip(strips, strips[1:]):
        for i in range(len(back)):
            material = RED if i in (0, 4, 5, 9) else STEEL
            j = (i + 1) % len(back)
            mesh.face(material, (back[i], back[j], front[j], front[i]))
    for x in (-.33, .33):
        beam(mesh, STEEL, (x, 1.94, -.26), (x, 1.94, .27), .032)
    if not collision:
        for x in (-1., 1.):
            beam(mesh, WOOD, (x * .60, -.65, 2.115), (0., -.65, 2.53), .026)
            roof = ((0., -.68, 2.54), (0., .68, 2.54), (x * .74, .68, 2.08), (x * .74, -.68, 2.08))
            if x > 0:
                roof = roof[::-1]
            loft(mesh, TEAL, [(u, v, w - .052) for u, v, w in roof], roof)
            mesh.face(TEAL, roof)
            mesh.face(TEAL, [(u, v, w - .052) for u, v, w in roof[::-1]])
            if detail:
                for y in (-.44, -.22, .0, .22, .44):
                    beam(mesh, RED, (x * .75, y, 2.09), (0., y, 2.55), .013)
        beam(mesh, RED, (0., -.71, 2.57), (0., .71, 2.57), .03)
    return mesh


def swings(detail=False, collision=False):
    mesh = Mesh(12 if detail else 6)
    for x in (-1.56, 1.56):
        for side in (-1., 1.):
            foot = (x, side * 1.04, -.26)
            beam(mesh, RED, foot, (x, side * .05, 2.32), .052)
            if not collision:
                mesh.cylinder(STEEL, x, foot[1], -.26, .11, .077)
        beam(mesh, TEAL, (x, -.68, .92), (x, .68, .92), .033)
    beam(mesh, RED, (-1.68, 0., 2.40), (1.68, 0., 2.40), .070)
    for x in (-.71, .71):
        mesh.box(RUBBER, (x, 0., .51), (.30, .154, .038))
        if not collision:
            for side in (-1., 1.):
                beam(mesh, STEEL, (x + side * .23, 0., .542), (x + side * .20, 0., 2.34), .013)
                if detail:
                    mesh.cylinder(YELLOW, x + side * .20, 0., 2.26, 2.36, .055)
    return mesh


def seesaw(detail=False, collision=False):
    mesh = Mesh(12 if detail else 6)
    mesh.cylinder(TEAL, 0., 0., -.26, .46, .12)
    beam(mesh, RUBBER, (0., -.20, .45), (0., .20, .45), .084)
    beam(mesh, RED, (-1.35, 0., .45), (1.35, 0., .45), .060)
    for side in (-1., 1.):
        mesh.box(TEAL, (side * 1.15, 0., .535), (.253, .155, .029))
        beam(mesh, STEEL, (side * .88, 0., .49), (side * .81, 0., .88), .025)
        beam(mesh, YELLOW, (side * .81, -.142, .88), (side * .81, .142, .88), .029)
        if not collision:
            mesh.cylinder(RUBBER, side * 1.16, 0., .34, .40, .116)
            if detail:
                for y in (-.09, -.03, .03, .09):
                    mesh.box(RUBBER, (side * 1.15, y, .567), (.18, .011, .006))
    return mesh


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    for shape in (slide, swings, seesaw):
        name = 'bne_fr_play_' + shape.__name__
        write_dae(out / f'{name}.dae', name, [(40, shape(True)), (7, shape())], shape(collision=True))
    materials = {name: {'name': name, 'class': 'Material', 'mapTo': name, 'version': 1.5,
                        'persistentId': str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth:' + name)),
                        'doubleSided': False,
                        'Stages': [{'baseColorFactor': [*color, 1.], 'metallicFactor': metal, 'roughnessFactor': rough}]}
                 for name, (color, metal, rough) in PALETTE.items()}
    (out / 'main.materials.json').write_text(json.dumps(materials, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()

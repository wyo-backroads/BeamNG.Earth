"""Generate a compact street-side horodateur from original geometry."""

import json
import math
from pathlib import Path
import uuid

from build_rail_crossing_props import Mesh, write_dae


OUT = (Path(__file__).resolve().parents[1]
       / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_urban_furniture')
NAME = 'bne_fr_parking_meter'
GREEN, BLUE, GRAPHITE, SCREEN, WHITE, YELLOW, TEAL = (
    f'{NAME}_{part}' for part in ('green', 'blue', 'graphite', 'display', 'white', 'yellow', 'teal'))
BADGE = f'{NAME}_badge'


def parking_badge(mesh, centre, right, height, steps):
    """An original block P with an open counter, viewed upright on each face."""
    x, y, z = centre
    dx, dy = right

    def face(outline):
        mesh.face(BADGE, [(x + dx*u*height, y + dy*u*height, z + v*height) for u, v in outline])

    def bar(l, r, bottom, top):
        face(((l, bottom), (r, bottom), (r, top), (l, top)))

    bar(-.36, -.15, -.50, .50)
    bar(-.15, .03, -.06, .115)
    bar(-.15, .03, .325, .50)
    outer, inner = [], []
    for i in range(steps + 1):
        a = -math.pi / 2 + math.pi * i / steps
        c, s = math.cos(a), math.sin(a)
        outer.append((.03 + .30*c, .22 + .28*s))
        inner.append((.03 + .12*c, .22 + .105*s))
    for i in range(steps):
        face((outer[i], outer[i+1], inner[i+1], inner[i]))


def header(mesh):
    profile = [(-.15, 1.08), (.15, 1.08), (.15, 1.31), (.065, 1.45), (-.15, 1.45)]
    front = [(x, -.112, z) for x, z in profile]
    back = [(x, .105, z) for x, z in profile]
    mesh.face(BLUE, front)
    mesh.face(BLUE, back[::-1])
    for i, start in enumerate(front):
        j = (i + 1) % len(front)
        mesh.face(BLUE, (start, back[i], back[j], front[j]))
    parking_badge(mesh, (-.014, -.113, 1.258), (1., 0.), .267, 8)
    parking_badge(mesh, (-.014, .106, 1.258), (-1., 0.), .267, 8)
    parking_badge(mesh, (-.151, -.003, 1.196), (0., -1.), .155, 5)
    parking_badge(mesh, (.151, -.003, 1.196), (0., 1.), .155, 5)


def meter(detail):
    mesh = Mesh(10 if detail else 6)
    mesh.box(GREEN, (0., 0., .52), (.146, .105, .555))
    mesh.box(GRAPHITE, (0., 0., 1.069), (.151, .108, .015))
    header(mesh)
    mesh.box(GRAPHITE, (-.026, -.114, .753), (.095, .022, .277))
    mesh.box(SCREEN, (-.020, -.140, .918), (.071, .008, .062))
    mesh.box(TEAL, (-.020, -.149, .923), (.050, .001, .019))
    mesh.box(GREEN, (.100, -.115, .770), (.030, .012, .245))
    if detail:
        mesh.box(GRAPHITE, (-.020, -.143, .870), (.086, .024, .011))
        mesh.box(GRAPHITE, (-.038, -.142, .560), (.039, .013, .064))
        mesh.box(GRAPHITE, (-.035, -.156, .552), (.029, .005, .026), front_mat=SCREEN)
        for x, colour in ((-.082, YELLOW), (-.023, TEAL), (.036, WHITE)):
            mesh.disc_y(colour, x, -.145, .782, .012)
        for z in (.624, .649, .674, .699):
            for x in (.004, .026, .048):
                mesh.box(WHITE, (x, -.140, z), (.008, .004, .006))
        mesh.box(WHITE, (.100, -.129, .904), (.026, .002, .106))
        for z in (.850, .900, .919, .942, .970):
            mesh.box(TEAL, (.100, -.131, z), (.019, .001, .003))
        mesh.box(GRAPHITE, (0., 0., .020), (.163, .125, .044))
    return mesh


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    collision = Mesh(4)
    collision.box(GREEN, (0., 0., .70), (.150, .117, .735))
    write_dae(OUT / f'{NAME}.dae', NAME, [(20, meter(True)), (3, meter(False))], collision)
    colours = {GREEN: ([.036, .118, .090, 1.], .23, .54), BLUE: ([.019, .105, .310, 1.], .12, .54),
               GRAPHITE: ([.030, .037, .041, 1.], .06, .58), SCREEN: ([.047, .084, .092, 1.], .12, .26),
               WHITE: ([.84, .89, .91, 1.], .04, .51), YELLOW: ([.92, .702, .048, 1.], .02, .52),
               TEAL: ([.107, .545, .600, 1.], .08, .49), BADGE: ([.93, .95, .96, 1.], .0, .48)}
    materials = {name: {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
                        'Stages': [{'baseColorFactor': color, 'metallicFactor': metal, 'roughnessFactor': rough}],
                        'persistentId': str(uuid.uuid5(uuid.NAMESPACE_OID, 'BeamNGEarth/' + name))}
                 for name, (color, metal, rough) in colours.items()}
    (OUT / 'parking_meter.materials.json').write_text(json.dumps(materials, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

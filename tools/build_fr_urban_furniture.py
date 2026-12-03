"""Generate the French cast-metal sidewalk posts and cross-braced corner rails."""

import json
from pathlib import Path
import uuid

from build_fr_town_props import beam, loft, polar
from build_rail_crossing_props import Mesh, write_dae


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_urban_furniture'
BLACK = 'bne_fr_urban_cast_iron'
EDGE = 'bne_fr_urban_cast_iron_edge'
YELLOW = 'bne_fr_urban_ochre'


def bollard(detail):
    mesh = Mesh(12 if detail else 8)
    circle = polar(mesh.segs)
    profile = [(-.04, .076), (.035, .076), (.058, .064), (.09, .055), (.78, .045),
               (.810, .056), (.835, .058), (.87, .064), (.911, .063), (.94, .033)]
    if not detail:
        profile = [profile[i] for i in (0, 2, 4, 6, 8, 9)]
    else:
        # Two small turned rings and curved transitions on the cap.
        profile[3:5] = [(.076, .057), (.091, .057), (.106, .055), (.133, .054),
                        (.145, .051), (.765, .045), (.78, .045), (.793, .051)]
        profile[-2:-1] = [(.891, .064), (.905, .064), (.923, .056)]
    rings = [[(u * r, v * r, z) for u, v in circle] for z, r in profile]
    for i, (low, high) in enumerate(zip(rings, rings[1:])):
        loft(mesh, EDGE if detail and i in (1, 3, 6, 12, 15) else BLACK, low, high)
    mesh.face(BLACK, rings[-1])
    return mesh


def rail(color, detail):
    mesh = Mesh(12 if detail else 6)
    for x in (-.692, .692):
        mesh.box(color, (x, 0., .445), (.027, .031, .495))
        if detail:
            mesh.box(color, (x, 0., .943), (.036, .037, .007))
    for z in (.18, .68, .89):
        mesh.box(color, (0., 0., z), (.675, .022, .023))
    for sign in (-1, 1):
        beam(mesh, color, (-.67, 0., .43 - .248 * sign), (.67, 0., .43 + .248 * sign), .015)
    if detail:
        # The cast boss and its raised pin read from either sidewalk.
        centre = [(u*.040, 0., .43+v*.040) for u, v in polar(12)]
        for side in (-1., 1.):
            face = [(u*.028, side*.035, .43+v*.028) for u, v in polar(12)]
            if side < 0:
                loft(mesh, color, centre, face)
                mesh.face(color, face)
            else:
                loft(mesh, color, centre[::-1], face[::-1])
                mesh.face(color, face[::-1])
            mesh.disc_y(EDGE if color == BLACK else color, 0., side*.037, .43, .012, front=side < 0)
        for x in (-.695, .695):
            mesh.box(color, (x, 0., .024), (.037, .048, .026))
            for y in (-.036, .036):
                mesh.cylinder(EDGE if color == BLACK else color, x, y, .045, .055, .009)
    return mesh


def collision(color, rail_panel):
    mesh = Mesh(6)
    if rail_panel:
        mesh.box(color, (0., 0., .47), (.729, .042, .51))
    else:
        mesh.cylinder(color, 0., 0., -.04, .94, .067)
    return mesh


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assets = (
        ('bne_fr_urban_bollard', bollard(True), bollard(False), collision(BLACK, False)),
        ('bne_fr_corner_rail', rail(BLACK, True), rail(BLACK, False), collision(BLACK, True)),
        ('bne_fr_corner_rail_yellow', rail(YELLOW, True), rail(YELLOW, False), collision(YELLOW, True)),
    )
    for name, high, low, col in assets:
        write_dae(OUT / (name + '.dae'), name, [(24, high), (3, low)], col)
    styles = {BLACK: ([.025, .035, .032, 1], .28, .49), EDGE: ([.054, .065, .060, 1], .30, .42),
              YELLOW: ([.72, .47, .054, 1], .14, .56)}
    mats = {name: {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
                   'Stages': [{'baseColorFactor': color, 'metallicFactor': metal, 'roughnessFactor': rough}],
                   'persistentId': str(uuid.uuid5(uuid.NAMESPACE_OID, 'BeamNGEarth/' + name))}
            for name, (color, metal, rough) in styles.items()}
    (OUT / 'main.materials.json').write_text(json.dumps(mats, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

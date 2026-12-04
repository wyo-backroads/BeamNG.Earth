"""Original French bottle bank, café set, cycle rack and bus-stop C6 in metres, Z up."""
import json
import math
from pathlib import Path
import uuid

import npyfirst  # noqa: F401
import numpy as np

from build_rail_crossing_props import Mesh, write_dae

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_town_assets'
PREFIX = 'bne_fr_town_'
TEAL, DARK, STEEL, CREAM, OCHRE, RED, WOOD, WHITE, BLUE = (PREFIX + name for name in (
    'teal', 'dark', 'steel', 'cream', 'ochre', 'red', 'wood', 'white', 'blue',
))
BUS_WHITE = PREFIX + 'bus_white'
PALETTE = {
    TEAL: ((.026, .23, .148), 0., .44),
    DARK: ((.025, .031, .031), 0., .70),
    STEEL: ((.48, .51, .51), .66, .45),
    CREAM: ((.78, .69, .48), 0., .91),
    OCHRE: ((.64, .51, .31), 0., .87),
    RED: ((.36, .032, .037), 0., .63),
    WOOD: ((.43, .267, .125), 0., .73),
    WHITE: ((.90, .91, .91), 0., .56),
    BLUE: ((.016, .13, .49), 0., .59),
}
PALETTE[BUS_WHITE] = PALETTE[WHITE]


def polar(n):
    return [(math.cos(math.tau*i/n), math.sin(math.tau*i/n)) for i in range(n)]


def loft(mesh, material, lower, upper):
    for i, a in enumerate(lower):
        j = (i + 1) % len(lower)
        mesh.face(material, [a, lower[j], upper[j], upper[i]])


def beam(mesh, material, first, last, radius):
    """A small square-profile rail with its length between two points."""
    a, b = np.asarray(first), np.asarray(last)
    d = b - a
    length = float(np.linalg.norm(d))
    forward = d / length
    ref = (0., 1., 0.) if abs(forward[1]) < .9 else (1., 0., 0.)
    right = np.cross(ref, forward)
    right /= np.linalg.norm(right)
    mesh.box(material, (a+b)/2, (radius, radius, length/2), (right, np.cross(forward, right), forward))


def bottle_bank(detail):
    mesh = Mesh(16 if detail else 8)
    # The alternating moulded flutes continue up into the rounded shoulder.
    ellipse = polar(32 if detail else 12)
    profile = [(0., .70, .62), (.09, .853, .765), (.82, .841, .746),
               (1.10, .784, .706), (1.30, .686, .602), (1.48, .50, .446),
               (1.62, .26, .23), (1.66, .085, .078)]
    rings = [[(x*width, y*depth, z) if not detail or i % 4 < 2 else (x*width*.968, y*depth*.968, z)
              for i, (x, y) in enumerate(ellipse)] for z, width, depth in profile]
    mesh.face(TEAL, rings[0][::-1])
    for lower, upper in zip(rings, rings[1:]):
        loft(mesh, TEAL, lower, upper)
    mesh.face(TEAL, rings[-1])
    mesh.cylinder(STEEL, 0., 0., 1.652, 1.72, .052)

    # A bevel, dark recessed backing and inner jamb make the two bottle slots.
    for x in (-.245, .245):
        def lip(radius, y):
            return [(x+u*radius, y, 1.15+v*radius) for u, v in polar(mesh.segs)]

        shell, edge, rim, inside = (lip(radius, y) for radius, y in (
            (.146, -.674), (.136, -.792), (.101, -.792), (.101, -.704),
        ))
        loft(mesh, TEAL, shell, edge)
        loft(mesh, STEEL, edge, rim)
        loft(mesh, DARK, rim, inside)
        mesh.face(DARK, inside)
    if detail:
        # A small unbranded collection plaque and a pair of bottle silhouettes.
        mesh.box(CREAM, (0., -.752, .82), (.104, .013, .073))
        for x in (-.094, .094):
            for z in (.762, .876):
                mesh.disc_y(STEEL, x, -.767, z, .007)
        for x in (-.038, .038):
            mesh.box(TEAL, (x, -.766, .81), (.016, .001, .031))
            mesh.box(TEAL, (x, -.767, .850), (.008, .001, .012))
        mesh.cylinder(STEEL, 0., 0., 1.633, 1.663, .077)
    return mesh


def chair(mesh, side, detail):
    # The two chairs face inward, leaving the service side clear.
    def point(x, y, z):
        return (side*(.74-y), side*x, z)

    axes = ((0., side, 0.), (-side, 0., 0.), (0., 0., 1.))
    if detail:
        for y in (-.126, -.042, .042, .126):
            mesh.box(WOOD, point(0., y, .455), (.188, .037, .014), axes)
    else:
        mesh.box(WOOD, point(0., 0., .455), (.188, .166, .018), axes)
    for x in (-.153, .153):
        beam(mesh, DARK, point(x*1.15, .179, 0.), point(x, .12, .445), .015)
        beam(mesh, DARK, point(x*1.15, -.178, 0.), point(x, -.158, .846), .015)
    for z in ((.71, .804) if detail else (.77,)):
        mesh.box(WOOD, point(0., -.151, z), (.18, .019, .028 if detail else .071), axes)
    if detail:
        for z in (.71, .804):
            for x in (-.138, .138):
                mesh.box(STEEL, point(x, -.172, z), (.007, .004, .007), axes)


def cafe_set(detail):
    mesh = Mesh(16 if detail else 8)
    mesh.cylinder(DARK, 0., 0., 0., .059, .18)
    mesh.cylinder(STEEL, 0., 0., .059, 2.46, .025)
    mesh.cylinder(WOOD, 0., 0., .727, .765, .42)
    for side in (-1, 1):
        chair(mesh, side, detail)
    if detail:
        mesh.cylinder(DARK, 0., 0., .707, .735, .404)
        for x, y in ((-.22, -.12), (.20, .11)):
            mesh.cylinder(CREAM, x, y, .765, .775, .052)
            mesh.cylinder(WHITE, x, y, .774, .828, .031)
            mesh.cylinder(DARK, x, y, .828, .830, .023)
            mesh.box(WHITE, (x, y+.034, .805), (.013, .010, .010))

    # Visible fabric facets over the ribs, with a low contrasting valance.
    canopy = polar(8)
    rings = [[(r*x, r*y, z) for x, y in canopy] for r, z in ((.52, 2.39), (1.14, 2.214), (1.14, 2.13))]
    for i, point in enumerate(canopy):
        j = (i + 1) % len(canopy)
        top, seam, hem = rings
        material = OCHRE if i % 2 else CREAM
        mesh.face(material, [(0., 0., 2.48), top[i], top[j]])
        mesh.face(material, [top[i], seam[i], seam[j], top[j]])
        mesh.face(RED, [hem[i], hem[j], seam[j], seam[i]])
        if detail:
            beam(mesh, DARK, (.20*point[0], .20*point[1], 2.40),
                 (1.10*point[0], 1.10*point[1], 2.21), .008)
    return mesh


def bicycle_wheel(mesh, x, y, detail):
    tyre = polar(20 if detail else 10)
    z = .327
    for material, inner, outer, depth in ((DARK, .287, .327, .021), (STEEL, .273, .288, .013)):
        outer_front, inner_front, outer_back, inner_back = (
            [(x+r*u, y+d, z+r*v) for u, v in tyre]
            for r, d in ((outer, -depth), (inner, -depth), (outer, depth), (inner, depth))
        )
        loft(mesh, material, outer_front, inner_front)
        loft(mesh, material, inner_back, outer_back)
        loft(mesh, material, outer_back, outer_front)
    for u, v in polar(7 if detail else 3):
        beam(mesh, STEEL, (x, y, z), (x+.278*u, y, z+.278*v), .003 if detail else .007)


def cycle_rack(detail):
    mesh = Mesh(8 if detail else 6)
    # A single Sheffield hoop, anchored separately from the bicycle.
    hoop = [(-.43, .18, 0.), (-.43, .18, .62), (-.39, .18, .75), (-.30, .18, .80),
            (.30, .18, .80), (.39, .18, .75), (.43, .18, .62), (.43, .18, 0.)]
    for start, end in zip(hoop, hoop[1:]):
        beam(mesh, STEEL, start, end, .024)
    for x in (-.43, .43):
        mesh.cylinder(STEEL, x, .18, 0., .018, .062)

    y = -.08
    rear, front = (-.57, y, .327), (.55, y, .327)
    crank, seat, head = (-.104, y, .361), (-.292, y, .788), (.348, y, .827)
    for x, _, _ in (rear, front):
        bicycle_wheel(mesh, x, y, detail)
    for a, b, radius in ((rear, crank, .013), (rear, seat, .013), (crank, seat, .020),
                         (seat, head, .014), (crank, head, .018), (head, front, .014)):
        beam(mesh, RED, a, b, radius)
    beam(mesh, STEEL, seat, (-.325, y, .969), .010)
    mesh.box(DARK, (-.344, y, .971), (.093, .057, .022))
    beam(mesh, STEEL, head, (.40, y, 1.116), .012)
    mesh.box(STEEL, (.396, y, 1.124), (.012, .229, .012))
    for side in (-1, 1):
        mesh.box(DARK, (.414, y+side*.216, 1.145), (.022, .041, .017))
    if detail:
        for side in (-1, 1):
            beam(mesh, DARK, crank, (-.116, y+side*.108, .269+side*.052), .009)
            mesh.box(DARK, (-.12, y+side*.108, .269+side*.052), (.043, .03, .010))
        mesh.box(CREAM, (.445, y, .96), (.021, .029, .027))
        mesh.box(RED, (-.651, y, .63), (.021, .027, .019))
        for x in (-.43, .43):
            for offset in (-.035, .035):
                mesh.cylinder(DARK, x, .18 + offset, .017, .026, .009)
        cable = ((.395, y+.070, 1.107), (.29, y+.042, .994), (.196, y+.028, .835),
                 (-.265, y+.022, .780), (-.478, y+.021, .500))
        for a, b in zip(cable, cable[1:]):
            beam(mesh, DARK, a, b, .0035)
    return mesh


def bus_c6(detail):
    mesh = Mesh(12 if detail else 6)
    centre = 2.33
    mesh.cylinder(STEEL, 0., .023, 0., 2.60, .036)

    def panel(half, corner, y):
        inset = half-corner
        return [(x, y, centre+z) for x, z in ((-inset, -half), (inset, -half), (half, -inset), (half, inset),
                                               (inset, half), (-inset, half), (-half, inset), (-half, -inset))]

    outer, inner, rear = panel(.32, .034, -.041), panel(.296, .023, -.041), panel(.32, .034, .010)
    loft(mesh, BUS_WHITE, outer, inner)
    loft(mesh, STEEL, rear, outer)
    mesh.face(BLUE, inner)
    mesh.face(STEEL, rear[::-1])

    def paint(material, points, depth=-.047):
        mesh.face(material, [(x, depth, centre+z) for x, z in points])

    def stripe(material, x0, x1, z0, z1):
        paint(material, [(x0, z0), (x1, z0), (x1, z1), (x0, z1)])

    # Bus front, using the same head-on silhouette as the shared bus-stop atlas.
    paint(BUS_WHITE, [(-.175, .125), (.175, .125), (.175, .157), (.151, .188), (-.151, .188), (-.175, .157)])
    stripe(BUS_WHITE, -.175, -.146, .01, .125)
    stripe(BUS_WHITE, .146, .175, .01, .125)
    stripe(BUS_WHITE, -.175, .175, -.097, .01)
    for x in (-.121, .121):
        stripe(BUS_WHITE, x-.032, x+.032, -.158, -.097)
        mesh.disc_y(BLUE, x, -.053, centre-.044, .018)
    if detail:
        for z in (centre-.17, centre+.17):
            mesh.box(DARK, (0., .023, z), (.124, .014, .026))
            for x in (-.086, .086):
                mesh.box(STEEL, (x, .039, z), (.012, .009, .012))
    return mesh


def materials():
    return {name: {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
                   'persistentId': str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth:' + name)),
                   'doubleSided': name in (CREAM, OCHRE, RED),
                   'Stages': [{'baseColorFactor': [*colour, 1.], 'metallicFactor': metal, 'roughnessFactor': rough,
                               **({'retroreflectivity': .8} if name in (BLUE, BUS_WHITE) else {})}]}
            for name, (colour, metal, rough) in PALETTE.items()}


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    for model in (bottle_bank, cafe_set, cycle_rack, bus_c6):
        name = f'bne_fr_{model.__name__}'
        col = Mesh(8)
        if model is bottle_bank:
            col.box(TEAL, (0., 0., .70), (.67, .61, .70))
        write_dae(out / f'{name}.dae', name, [(48, model(True)), (8, model(False))], col)
    (out / 'main.materials.json').write_text(json.dumps(materials(), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()

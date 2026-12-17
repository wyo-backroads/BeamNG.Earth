"""Build Paris Métro sidewalk stair mouths and two original Art Nouveau entrances."""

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

import numpy as np

from build_fr_town_props import beam, loft, polar
from build_rail_crossing_props import Mesh, write_dae


OUT = Path(__file__).resolve().parents[1] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_metro'
IRON = 'bne_fr_metro_iron'
TRIM = 'bne_fr_metro_trim'
STONE = 'bne_fr_metro_limestone'
TREAD = 'bne_fr_metro_tread'
SHADOW = 'bne_fr_metro_shadow'
GOLD = 'bne_fr_metro_enamel'
LAMP = 'bne_fr_metro_amber'
GLASS = 'bne_fr_metro_glass'
BLUE = 'bne_fr_metro_blue'
WHITE = 'bne_fr_metro_white'

# Original hand-lettered strokes in a unit box, for both sides of the enamel panel.
GLYPHS = {
    'M': [[(0, 0), (0, 1), (.50, .42), (1, 1), (1, 0)]],
    'É': [[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, .51), (.83, .51)], [(.39, 1.20), (.74, 1.37)]],
    'T': [[(0, 1), (1, 1)], [(.5, 1), (.5, 0)]],
    'R': [[(0, 0), (0, 1), (.73, 1), (1, .84), (.94, .61), (.69, .52), (0, .52)],
          [(.52, .52), (1, 0)]],
    'O': [[(.26, 0), (.02, .18), (0, .73), (.24, 1), (.76, 1), (1, .74), (1, .23), (.76, 0), (.26, 0)]],
    'P': [[(0, 0), (0, 1), (.72, 1), (1, .82), (.93, .59), (.73, .50), (0, .50)]],
    'L': [[(0, 1), (0, 0), (1, 0)]],
    'I': [[(.5, 1), (.5, 0)]],
    'A': [[(0, 0), (.50, 1), (1, 0)], [(.25, .42), (.75, .42)]],
    'N': [[(0, 0), (0, 1), (1, 0), (1, 1)]],
}


def tube(mesh, mat, points, radius):
    rings = []
    points = np.asarray(points, dtype=float)
    for i, point in enumerate(points):
        axis = points[min(i+1, len(points)-1)] - points[max(0, i-1)]
        axis /= np.linalg.norm(axis)
        ref = (0., 1., 0.) if abs(axis[1]) < .93 else (1., 0., 0.)
        u = np.cross(ref, axis)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        rings.append([point + radius * (a*u + b*v) for a, b in polar(mesh.segs)])
    for first, second in zip(rings, rings[1:]):
        loft(mesh, mat, first, second)
    mesh.face(mat, rings[0][::-1])
    mesh.face(mat, rings[-1])


def plaque(mesh, text, width, height, y, z, historical=True):
    shell, ink = (GOLD, IRON) if historical else (BLUE, WHITE)
    rim = [(width*.54*x, y, z+(abs(y0)**.69)*math.copysign(height*.83, y0))
           for x, y0 in polar(32)]
    board = [(x, y-.033, zz) for x, _, zz in rim]
    loft(mesh, TRIM, rim, board)
    mesh.face(TRIM, rim[::-1])
    mesh.face(shell, [(x*.92, y-.043, z+(zz-z)*.82) for x, _, zz in board])
    step = width*.87/len(text)
    for i, letter in enumerate(text):
        offset = -step*len(text)/2. + (i+.11)*step
        for stroke in GLYPHS[letter]:
            pts = [(offset+(a+.09*b)*step*.77, y-.054, z-height*.39+b*height*.72) for a, b in stroke]
            for first, second in zip(pts, pts[1:]):
                beam(mesh, ink, first, second, height*.026)


def stairs(mesh, half, historical, detail):
    for side in (-1, 1):
        x = side*(half-.15)
        mesh.box(STONE, (x, 1.91, .115), (.145, 1.98, .18))
        mesh.box(TREAD, (x, 1.97, .301), (.172, 1.90, .035))
    mesh.box(STONE, (0., 3.78, .124), (half, .15, .205))
    mesh.box(TREAD, (0., 3.78, .333), (half, .18, .028))
    # The textured dark sides and descending treads form a compact visual recess.
    # The last tread is at surface level, so the asset needs no terrain hole.
    clear = half-.316
    n = 10 if detail else 5
    stride = 2.1/n
    for i in range(n):
        y = .24 + stride*(.5+i)
        z = .229 - i*.205/(n-1)
        mesh.box(TREAD if i < .66*n else SHADOW, (0., y, z-.018), (clear, stride/2, .018))
        if detail and i < 6:
            mesh.box(STONE, (0., y-stride/2+.012, z+.003), (clear, .012, .006))
    mesh.box(SHADOW, (0., 2.95, .045), (clear, .70, .047))
    mesh.box(SHADOW, (0., 3.53, .389), (clear, .053, .389 if historical else .30))
    low, high, front, back = .338, 1.173, .23, 3.75
    for side in (-1., 1.):
        x = side*(half-.14)
        for edge, material in ((low, IRON), (high, TRIM)):
            beam(mesh, material, (x, front, edge), (x, back, edge), .026)
        for i in range(10 if detail else 6):
            spacing = (back-front) / (9 if detail else 5)
            y = front + spacing*i
            beam(mesh, IRON, (x, y, low), (x, y, high), .018 if i % 3 else .023)
        if historical:
            for y in (.61, 1.38, 2.15, 2.92, 3.50) if detail else (1.04, 2.43, 3.31):
                points = [(x, y+.143*math.sin(a), .746+.283*math.cos(a))
                          for a in np.linspace(0., 2*math.pi, 17 if detail else 9)]
                tube(mesh, TRIM, points, .025)
                beam(mesh, TRIM, (x, y, .47), (x, y, 1.03), .023)
    beam(mesh, TRIM, (-half+.14, back, high), (half-.14, back, high), .031)
    for x in np.linspace(-half+.22, half-.22, 9 if detail else 5):
        beam(mesh, IRON, (x, back, .367), (x, back, high), .021)


def open_arch(mesh, width, detail):
    for side in (-1, 1):
        x = side*(width-.10)
        points = [(x+.10*side, .18, .06), (x, .19, .40), (x-.055*side, .18, 1.37),
                  (x-.048*side, .17, 2.16), (x+.011*side, .13, 2.65), (x+.12*side, .10, 2.78)]
        tube(mesh, IRON, points, .073)
        for level, radius in ((.049, .129), (.131, .105), (.260, .082)):
            mesh.cylinder(TRIM, x + .069*side, .18, level-.018, level+.014, radius)
        mesh.cylinder(TRIM, x + .12*side, .10, 2.70, 2.777, .133)
        mesh.cylinder(LAMP, x + .12*side, .10, 2.756, 2.89, .102)
        mesh.cylinder(IRON, x + .12*side, .10, 2.879, 2.944, .123)
        if detail:
            tube(mesh, TRIM, [(x, .17, 2.30), (x+.15*side, .15, 2.50), (x+.17*side, .10, 2.68)], .033)
    ar = [(-width+.153+.11*i, .175, 1.92+.73*math.sin(math.pi*i/19)**.59) for i in range(20)]
    tube(mesh, TRIM, ar, .053)
    plaque(mesh, 'MÉTROPOLITAIN', 1.46, .274, .116, 2.311)


def canopy(mesh, width, detail):
    levels = 10 if detail else 6
    sections = []
    for i in range(levels+1):
        t = i/levels
        yy = -.36 + (2.*abs(t-.5))**1.6*.42
        x = (-1.+2.*t)*(width-.02)
        z = 2.77 + .36*math.sin(math.pi*t)**.73
        sections.append([(x, yy, z), (x*.94, 1.58, z-.26), (x*.81, 3.78, z-.48)])
    for first, second in zip(sections, sections[1:]):
        for i in range(2):
            mesh.face(GLASS, [first[i], second[i], second[i+1], first[i+1]])
    for spine in sections:
        tube(mesh, IRON, spine, .036 if detail else .044)
    for i in range(3):
        tube(mesh, TRIM, [spine[i] for spine in sections], .046)
    for side in (-1., 1.):
        x = side*(width-.14)
        front = [(x, .18, .08), (x-.12*side, .20, .52), (x-.159*side, .22, 1.54),
                 (x-.109*side, .16, 2.46), (x+.070*side, .03, 2.73)]
        tube(mesh, IRON, front, .064)
        tube(mesh, IRON, [(x*.93, 3.55, .26), (x*.91, 3.55, 1.69), (x*.85, 3.63, 2.31)], .057)
        tube(mesh, TRIM, [(x-.163*side, .11, 2.16), (x-.10*side, -.101, 2.49),
                          (x-.081*side, -.28, 2.73)], .032)
        mesh.cylinder(STONE, x, .19, -.012, .231, .129)
    beam(mesh, IRON, (-.77, -.23, 2.62), (.77, -.23, 2.62), .031)
    plaque(mesh, 'MÉTROPOLITAIN', 1.61, .265, -.235, 2.532)


def metro(style, detail):
    mesh = Mesh(7 if detail else 4)
    half = (1.035, 1.157, 1.278)[style]
    stairs(mesh, half, style > 0, detail)
    if style == 0:
        mesh.cylinder(IRON, -half+.15, .36, .24, 2.47, .043)
        plaque(mesh, 'MÉTRO', .64, .238, .351, 2.283, False)
    elif style == 1:
        open_arch(mesh, half, detail)
    else:
        canopy(mesh, half, detail)
    return mesh


def collision(style):
    mesh = Mesh(4)
    half = (1.035, 1.157, 1.278)[style]
    for sign in (-1., 1.):
        x = sign*(half-.15)
        mesh.box(STONE, (x, 1.91, .147), (.15, 1.98, .212))
        mesh.box(IRON, (x, 1.95, .737), (.038, 1.79, .42))
        if style:
            mesh.box(IRON, (x, .19, 1.33), (.09, .10, 1.09))
    mesh.box(STONE, (0., 3.73, .416), (half, .105, .416))
    return mesh


def materials():
    palette = {
        IRON: ([.038, .105, .082, 1.], .39, .50), TRIM: ([.071, .159, .117, 1.], .37, .44),
        STONE: ([.48, .420, .342, 1.], 0., .83), TREAD: ([.239, .231, .221, 1.], 0., .83),
        SHADOW: ([.022, .028, .025, 1.], 0., .96), GOLD: ([.77, .609, .304, 1.], .19, .44),
        LAMP: ([.82, .21, .043, 1.], .0, .28), GLASS: ([.58, .76, .72, 1.], .0, .22),
        BLUE: ([.033, .117, .443, 1.], .08, .50), WHITE: ([.89, .90, .84, 1.], 0., .73),
    }
    result = {}
    for name, (color, metal, rough) in palette.items():
        stage = {'baseColorFactor': color, 'metallicFactor': metal, 'roughnessFactor': rough}
        if name == LAMP:
            stage['emissiveFactor'] = [.145, .032, .004]
        mat = {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5, 'Stages': [stage],
               'persistentId': str(uuid.uuid5(uuid.NAMESPACE_OID, 'BeamNGEarth/' + name))}
        if name == GLASS:
            stage['opacityFactor'] = .48
            mat.update(doubleSided=True, translucent=True, translucentBlendOp='LerpAlpha',
                       translucentZWrite=False, castShadows=False, alphaTest=False)
        result[name] = mat
    return result


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    for style, suffix in enumerate(('stair', 'guimard', 'canopy')):
        name = f'bne_fr_metro_{suffix}'
        write_dae(OUT / f'{name}.dae', name, [(54, metro(style, True)), (3, metro(style, False))], collision(style))
    (OUT / 'main.materials.json').write_text(json.dumps(materials(), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()

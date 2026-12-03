"""Build original French market displays, municipal bins and open skips.

The native Forest pivots are at grade, with the shop frontage along local X
and the display face toward -Y. This writes the game-ready Collada models,
materials and small pre-cooked DDS surface tiles.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import uuid

import npyfirst  # noqa: F401
import numpy as np

from build_fr_town_props import beam, loft, polar
from build_rail_crossing_props import Mesh, write_dae
from fr_prop_texture import write_normal


ROOT = Path(__file__).resolve().parents[1]
VFS = '/levels/beamng_earth/art/shapes/beamngEarth/fr_shop_props'
OUT = ROOT/'mod/beamng_earth'/VFS.lstrip('/')
PREFIX = 'bne_fr_shop_'
BODY, RUBBER, STEEL, GREEN, BLUE, YELLOW, SKIP, INSIDE, WHITE, RED, WOOD, WICKER,     CRUST, BREAD, SCORE, LEAF, APPLE, CITRUS, PINK, VIOLET, PETAL = (PREFIX+name for name in (
        'body', 'rubber', 'steel', 'green', 'blue', 'yellow', 'skip', 'inside', 'white', 'red', 'wood',
        'wicker', 'crust', 'bread', 'score', 'leaf', 'apple', 'citrus', 'pink', 'violet', 'petal',
    ))
# Linear reflectance, metalness, roughness, optional original tile.
PALETTE = {
    BODY: ((.069, .082, .077), 0., .78, 'wear'),
    RUBBER: ((.020, .023, .022), 0., .89, None),
    STEEL: ((.42, .44, .45), .66, .58, 'wear'),
    GREEN: ((.033, .34, .102), 0., .60, 'wear'),
    BLUE: ((.023, .211, .61), 0., .59, 'wear'),
    YELLOW: ((.81, .52, .027), 0., .60, 'wear'),
    SKIP: ((.62, .242, .042), .22, .75, 'wear'),
    INSIDE: ((.18, .080, .034), .26, .83, 'wear'),
    WHITE: ((.77, .77, .67), .02, .61, None),
    RED: ((.64, .043, .027), 0., .65, 'wear'),
    WOOD: ((.70, .465, .251), 0., .84, 'wood'),
    WICKER: ((.58, .355, .152), 0., .90, 'weave'),
    CRUST: ((.41, .162, .043), 0., .85, 'wear'),
    BREAD: ((.82, .435, .143), 0., .88, 'wear'),
    SCORE: ((.91, .70, .38), 0., .96, 'wear'),
    LEAF: ((.036, .185, .043), 0., .84, None),
    APPLE: ((.58, .036, .022), 0., .54, 'wear'),
    CITRUS: ((.92, .288, .018), 0., .64, 'wear'),
    PINK: ((.80, .12, .25), 0., .78, None),
    VIOLET: ((.32, .075, .57), 0., .78, None),
    PETAL: ((.94, .667, .048), 0., .78, None),
}


class ShopMesh(Mesh):
    """The shared exporter with planar repeat UVs for solid prop faces."""

    def face(self, mat, pts, uvs=None):
        if uvs is None and PALETTE[mat][3] is not None:
            p = np.asarray(pts)
            normal = np.cross(p[1]-p[0], p[2]-p[0])
            axis = int(np.argmax(abs(normal)))
            across, up = ((1, 2), (0, 2), (0, 1))[axis]
            repeat = .46 if mat == WOOD else .65
            uvs = [(float(a)/repeat, float(b)/repeat) for a, b in p[:, (across, up)]]
        super().face(mat, pts, uvs)


def rectangle(w, d, z, cut, x=0., y=0.):
    """A chamfered section, counter-clockwise in XY."""
    return [(x+a, y+b, z) for a, b in (
        (-w+cut, -d), (w-cut, -d), (w, -d+cut), (w, d-cut),
        (w-cut, d), (-w+cut, d), (-w, d-cut), (-w, -d+cut),
    )]


def solid(mesh, mat, profiles):
    mesh.face(mat, profiles[0][::-1])
    for low, high in zip(profiles, profiles[1:]):
        loft(mesh, mat, low, high)
    mesh.face(mat, profiles[-1])


def bin_model(lid, near):
    mesh = ShopMesh(12 if near else 8)
    body = [rectangle(w, d, z, cut) for w, d, z, cut in (
        (.493, .306, .158, .07), (.532, .336, .217, .052), (.623, .385, .962, .058),
        (.639, .390, 1.033, .068),
    )]
    solid(mesh, BODY, body)
    top = [rectangle(w, d, z, cut) for w, d, z, cut in (
        (.653, .408, 1.035, .079), (.681, .421, 1.065, .075), (.648, .394, 1.112, .072),
        (.568, .343, 1.166, .084),
    )]
    solid(mesh, lid, top)
    # Four swivel casters with hard rubber tyres and galvanized yokes.
    for x in (-.493, .493):
        for y in (-.267, .267):
            mesh.box(STEEL, (x, y, .155), (.046, .053, .050))
            wheel = [(y+.103*u, .103+.103*v) for u, v in polar(mesh.segs)]
            sides = [[(x+dx, u, v) for u, v in wheel] for dx in (-.031, .031)]
            solid(mesh, RUBBER, sides)
            if near:
                mesh.box(STEEL, (x, y, .104), (.037, .026, .027))
    # Sound handles, protected lid axles and replaceable front grip.
    for x in (-.661, .661):
        mesh.box(BODY, (x, .132, .924), (.022, .125, .022))
        mesh.box(BODY, (x, .021, .919), (.022, .021, .039))
        mesh.box(BODY, (x, .241, .919), (.022, .021, .039))
    mesh.box(BODY, (0., -.429, 1.052), (.192, .018, .024))
    if near:
        for x in (-.408, .408):
            mesh.box(BODY, (x, .404, 1.045), (.074, .038, .037))
        for x in (-.453, -.291, -.128, .128, .291, .453):
            beam(mesh, lid, (x, -.280, 1.165), (x, .252, 1.170), .010)
        for x in (-.437, -.295, .295, .437):
            beam(mesh, BODY, (x, -.320, .28), (x, -.381, .88), .014)
        # Unbranded inventory plate and simple high-contrast print.
        mesh.box(WHITE, (0., -.378, .744), (.100, .007, .059))
        for z, width in ((.765, .054), (.744, .043), (.722, .053)):
            mesh.box(BODY, (0., -.386, z), (width, .0015, .004))
    return mesh


def skip_model(near):
    mesh = ShopMesh(12 if near else 8)
    outside = [rectangle(w, d, z, cut) for w, d, z, cut in (
        (1.31, .723, .137, .08), (1.37, .760, .202, .08), (1.83, .881, 1.251, .075),
        (1.877, .893, 1.283, .073),
    )]
    inside = [rectangle(w, d, z, cut) for w, d, z, cut in (
        (1.31, .691, .238, .094), (1.826, .841, 1.278, .070),
    )]
    mesh.face(INSIDE, outside[0][::-1])
    for lo, hi in zip(outside, outside[1:]):
        loft(mesh, SKIP, lo, hi)
    loft(mesh, SKIP, outside[-1], inside[-1])
    loft(mesh, INSIDE, inside[-1], inside[0])
    mesh.face(INSIDE, inside[0])
    for y in (-.51, .51):
        mesh.box(INSIDE, (.016, y, .144), (1.38, .073, .069))
        for x in (-1.048, .962):
            mesh.box(STEEL, (x, y, .074), (.14, .089, .074))
    for y in (-.248, .248):
        beam(mesh, SKIP, (-1.76, y, 1.093), (-1.897, y, .989), .025)
    mesh.box(STEEL, (-1.878, 0., 1.013), (.032, .261, .031))
    if near:
        for side in (-1., 1.):
            for x in (-1.10, -.55, 0., .55, 1.10):
                beam(mesh, SKIP, (x, side*.765, .235), (x, side*.882, 1.229), .028)
            for x in (-1.65, 1.65):
                beam(mesh, STEEL, (x*.80, side*.772, .326), (x, side*.881, 1.196), .025)
            for x in (-1.515, 1.515):
                mesh.box(WHITE, (x, side*.854, 1.035), (.091, .006, .032))
                mesh.box(RED, (x, side*.860, 1.036), (.039, .002, .029))
    return mesh


def market_crate(mesh, x, y, bottom, width, depth, height, near):
    """Open pine transport crate with a slatted floor and carrying rails."""
    w, d = width/2, depth/2
    mesh.box(WOOD, (x, y, bottom+.026), (w-.018, d-.015, .026))
    rails = (bottom+.081, bottom+height-.045) if near else (bottom+height/2,)
    thick = .031 if near else height*.45
    for z in rails:
        for side in (-1., 1.):
            # Let each post extend 6 mm past the attached face of the slats.
            mesh.box(WOOD, (x, y+side*(d-.023), z), (w-.027, .017, thick))
            mesh.box(WOOD, (x+side*(w-.024), y, z), (.018, d-.028, thick))
    for dx in (-1., 1.):
        for dy in (-1., 1.):
            mesh.box(WOOD, (x+dx*(w-.033), y+dy*(d-.033), bottom+height/2),
                     (.033, .033, height/2))


def round_open(mesh, outside, inner, rim, cx, cy, bottom, top, low_r, hi_r, n, aspect=1., woven=False):
    angles = polar(n)

    def ring(radius, z):
        return [(cx+radius*x, cy+radius*y*aspect, z) for x, y in angles]

    foot, mouth = ring(low_r, bottom), ring(hi_r, top)
    mesh.face(outside, foot[::-1])
    for i, p in enumerate(foot):
        j = (i+1) % n
        a, b = i*6./n, (i+1)*6./n
        uv = ((a, 0.), (b, 0.), (b, 3.), (a, 3.)) if woven else None
        mesh.face(outside, (p, foot[j], mouth[j], mouth[i]), uv)
    lip, bowl = ring(hi_r-.018, top), ring(low_r-.015, bottom+.035)
    loft(mesh, rim, mouth, lip)
    loft(mesh, inner, lip, bowl)
    mesh.face(inner, bowl)


def baguette(mesh, base, end, radius, near):
    start, finish = np.asarray(base), np.asarray(end)
    axis = (finish-start)/np.linalg.norm(finish-start)
    front = np.array([0., -1., 0.])
    front -= axis*np.dot(front, axis)
    front /= np.linalg.norm(front)
    side = np.cross(axis, front)
    radial = [u*front+v*side for u, v in polar(8 if near else 6)]

    def rings(frac, width):
        c = start+frac*(finish-start)
        return [c+width*radius*d for d in radial]

    profiles = [rings(f, r) for f, r in ((0., .44), (.08, .87), (.33, 1.), (.66, .97), (.91, .81), (1., .39))]
    if not near:
        profiles = profiles[::2]+profiles[-1:]
    mesh.face(CRUST, profiles[0][::-1])
    for low, high in zip(profiles, profiles[1:]):
        for i, a in enumerate(low):
            j = (i+1) % len(low)
            mesh.face(BREAD if i in (0, len(low)-1, 1) else CRUST, [a, low[j], high[j], high[i]])
    mesh.face(BREAD, profiles[-1])
    # Diagonal scoring lies on the two forward facets, blending into the
    # darker crust at either end. Each polygon follows a real shell surface.
    for k in ((1, 2, 3) if near else (1,)):
        lo, hi = profiles[k:k+2]
        for j, lo_frac, hi_frac in ((0, .54, .77), (-1, .33, .54)):
            i = (j+1) % len(lo)
            span = lambda seg, p: lo[seg]+(hi[seg]-lo[seg])*p
            a, b = span(j, lo_frac), span(i, hi_frac)
            c, d = span(i, hi_frac+.16), span(j, lo_frac+.16)
            mesh.face(SCORE, [v+front*.0016 for v in (a, b, c, d)])


def bakery_model(near):
    mesh = ShopMesh(10 if near else 8)
    market_crate(mesh, 0., .018, 0., .752, .548, .28, near)
    mesh.box(WOOD, (0., .018, .302), (.359, .253, .029))
    round_open(mesh, WICKER, WICKER, WOOD, 0., .015, .327, .624, .225, .362,
               16 if near else 10, aspect=.77, woven=True)
    for i, (x, y, dx, dy, z) in enumerate((
        (-.21, .035, -.109, .075, 1.042), (-.12, .1, -.087, .078, 1.158),
        (-.062, -.094, -.034, -.055, .993), (.018, .134, .005, .080, 1.163),
        (.088, -.090, .052, -.074, 1.023), (.146, .096, .075, .081, 1.120),
        (.215, -.023, .089, -.038, 1.025),
    )):
        if near or i in (0, 2, 3, 6):
            baguette(mesh, (x*.65, y*.67, .388), (x+dx, y+dy, z), .043 if i % 3 else .047, near)
    return mesh


def fruit(mesh, mat, cx, cy, z, r, n):
    circ = polar(n)
    profil = ((.018, .51), (.37, .92), (.71, 1.), (.98, .54))
    rings = [[(cx+r*p*x, cy+r*p*y, z+2.*r*v) for x, y in circ] for v, p in profil]
    solid(mesh, mat, rings)
    if n > 5:
        mesh.box(LEAF, (cx-.002, cy, z+1.99*r), (.010, .007, .009))


def produce_model(near):
    mesh = ShopMesh(10 if near else 8)
    for z in (0., .218):
        market_crate(mesh, 0., .013, z, .945, .579, .218, near)
    for x in (-.251, .253):
        market_crate(mesh, x, -.015, .436, .488, .564, .165, near)
        for j in range(3 if near else 2):
            for i in range(3):
                offset = (i-1)*.130 + (.016 if j % 2 else -.010)
                y = (j-1)*.154 + (.021 if i % 2 else -.010)
                radius = .059 if (i+j) % 3 else .066
                fruit(mesh, APPLE if x < 0. else CITRUS, x+offset, y, .527, radius,
                      7 if near else 5)
    return mesh


def bloom(mesh, base, end, tone, flower_r, near):
    beam(mesh, LEAF, base, end, .006 if near else .010)
    x, y, z = end
    flowers = polar(6 if near else 4)
    outer = [(x+u*flower_r, y-.004+v*flower_r*.73, z-.018+v*flower_r*.66) for u, v in flowers]
    inside = [(x+u*flower_r*.29, y-.019+v*flower_r*.19, z+v*flower_r*.19) for u, v in flowers]
    for i, p in enumerate(outer):
        following = (i+1) % len(outer)
        mesh.face(tone, [inside[i], p, outer[following], inside[following]])
    mesh.face(SCORE if tone == PETAL else PETAL, inside)
    if near:
        start = (base[0]*.45+x*.55, base[1]*.45+y*.55, base[2]*.45+z*.55)
        q = (start[0]-.053, start[1]-.021, start[2]+.060)
        leaf = [start, q, (start[0]-.027, start[1]+.008, start[2]+.035)]
        mesh.face(LEAF, leaf)
        mesh.face(LEAF, leaf[::-1])


def flowers_model(near):
    mesh = ShopMesh(10 if near else 8)
    market_crate(mesh, 0., .012, 0., .985, .578, .233, near)
    mesh.box(WOOD, (0., .012, .261), (.484, .284, .028))
    flower_grid = ((-.103, .01, .937), (-.012, -.085, .893), (.108, -.064, .967),
                   (-.044, .107, 1.039), (.056, .083, 1.089))
    for group, (x, y, tone) in enumerate(((-.319, .010, PETAL), (0., -.103, PINK), (.319, .024, VIOLET))):
        round_open(mesh, STEEL if group == 1 else BODY, INSIDE, STEEL, x, y,
                   .29, .669, .093, .145, 12 if near else 8)
        for i, (dx, dy, top) in enumerate(flower_grid):
            if near or i % 2 == 0:
                bloom(mesh, (x+.27*dx, y+.27*dy, .380), (x+dx, y+dy, top-(group%2)*.045),
                      tone, .041+(i%2)*.007, near)
    return mesh


def materials():
    result = {}
    for name, (color, metal, rough, tile) in PALETTE.items():
        stage = {'baseColorFactor': [*color, 1.], 'metallicFactor': metal, 'roughnessFactor': rough}
        if tile:
            stage['baseColorMap'] = f'{VFS}/{tile}.color.dds'
            stage['normalMap'] = f'{VFS}/{tile}.normal.dds'
        result[name] = {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
                        'persistentId': str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth:'+name)),
                        'doubleSided': name in (PINK, VIOLET, PETAL), 'Stages': [stage]}
    return result


def textures(out):
    # Original, repeatable neutral surface tiles are tinted by the materials.
    sys.path.insert(0, str(ROOT/'server'))
    import bc7

    n = 128
    row, col = np.indices((n, n), dtype=np.int64)
    grit = ((17*row+53*col+19*row*col+row*row*3+col*col*7) % 31)-15
    mottled = ((13*(row//4)+7*(col//4)+5*(row//4)*(col//4)) % 25)-12
    glint = ((22*row+3*col+(col*row)**2) % 107 == 0)
    wear = 220+grit//2+mottled+glint*8
    warp = (row//12 % 2)*2
    strand = (row + ((col*col+col*5)//26) % 6) % 16
    wood = 211 + np.where(strand < 2, -19, (strand-2)//2) + warp + grit//2
    over = (row//16+col//16) % 2 == 0
    reed = np.where(over, row % 16, col % 16)
    thread = np.minimum(reed, 15-reed)
    weave = np.where(thread < 2, 144+10*thread, 181+thread*9) + grit//3
    for name, gray in (('wear', wear), ('wood', wood), ('weave', weave)):
        image = np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
        chain = bc7.mips(image)
        body = b''.join(bc7.encode(level) for level in chain)
        (out/(name+'.color.dds')).write_bytes(bc7.header(n, n, len(chain))+body)
        write_normal(out / f'{name}.normal.dds', image, {'wear': .45, 'wood': .85, 'weave': 1.1}[name])


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    cases = {
        'wheelie_dumpster_green': (bin_model(GREEN, True), bin_model(GREEN, False), (.576, .318, .956)),
        'wheelie_dumpster_blue': (bin_model(BLUE, True), bin_model(BLUE, False), (.576, .318, .956)),
        'wheelie_dumpster_yellow': (bin_model(YELLOW, True), bin_model(YELLOW, False), (.576, .318, .956)),
        'rolloff_skip': (skip_model(True), skip_model(False), (1.54, .749, 1.144)),
        'baguette_display': (bakery_model(True), bakery_model(False), None),
        'produce_crates': (produce_model(True), produce_model(False), None),
        'flower_buckets': (flowers_model(True), flowers_model(False), None),
    }
    for key, (near, far, hull) in cases.items():
        name = f'bne_fr_{key}'
        collision = Mesh()
        if hull:
            w, d, h = hull
            collision.box(BODY, (0., 0., h/2), (w, d, h/2))
        write_dae(out/f'{name}.dae', name, [(48, near), (8, far)], collision)
    (out/'main.materials.json').write_text(json.dumps(materials(), indent=2)+'\n', encoding='utf-8')
    textures(out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=OUT)
    build(cli.parse_args().output)

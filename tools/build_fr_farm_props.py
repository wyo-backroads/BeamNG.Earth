"""Build ground-origin French farmyard props. Tractor and trailer face +Y."""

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
import random
import sys
import uuid

from build_rail_crossing_props import Mesh, write_dae
from fr_prop_texture import write_normal
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
VFS = '/levels/beamng_earth/art/shapes/beamngEarth/fr_farm_props'
OUT = ROOT / 'mod/beamng_earth' / VFS.lstrip('/')

# Colour, metallic, roughness, and optional original repeating texture.
MATERIALS = {
    'paint_orange': ((.68, .21, .072), .12, .62, None),
    'paint_dark': ((.45, .112, .042), .12, .72, None),
    'cream': ((.83, .76, .57), .12, .61, None),
    'rubber': ((.055, .051, .044), 0., .90, None),
    'tread': ((.082, .076, .065), 0., .94, None),
    'iron': ((.16, .15, .13), .42, .75, None),
    'zinc': ((.57, .59, .56), .71, .47, None),
    'shine': ((.74, .75, .68), .50, .35, None),
    'lens': ((.83, .80, .65), .16, .23, None),
    'red': ((.54, .065, .031), .04, .37, None),
    'green': ((.235, .30, .14), .16, .75, None),
    'green_light': ((.31, .36, .18), .14, .75, None),
    'strap': ((.37, .28, .145), 0., .88, None),
    'straw': ((1., .97, .86), 0., .91, 'straw'),
    'straw_light': ((1.05, 1.02, .94), 0., .92, 'straw'),
    'straw_old': ((.82, .77, .61), 0., .94, 'straw'),
    'timber': ((.37, .25, .16), 0., .91, None),
    'bark': ((.27, .19, .115), 0., .94, None),
    'bark_light': ((.34, .24, .145), 0., .94, None),
    'wood_cut': ((1., .97, .88), 0., .91, 'end_grain'),
    'wood_cut_light': ((1.12, 1.04, .90), 0., .93, 'end_grain'),
}


def material(key):
    return 'bne_fr_farm_mat_' + key


def block(mesh, key, centre, half, yaw=0.):
    c, s = math.cos(yaw), math.sin(yaw)
    axes = ((c, s, 0.), (-s, c, 0.), (0., 0., 1.))
    mesh.box(material(key), centre, half, axes)


def beam(mesh, key, a, b, half_width, half_depth=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    advance = b - a
    length = float(np.linalg.norm(advance))
    advance /= length
    reference = (0., 0., 1.) if abs(advance[2]) < .94 else (0., 1., 0.)
    tangent = np.cross(reference, advance)
    tangent /= np.linalg.norm(tangent)
    axes = (advance, tangent, np.cross(advance, tangent))
    mesh.box(material(key), (a + b) / 2., (length / 2., half_width, half_depth or half_width), axes)


def lathe(mesh, centre, profile, key, *, axle=False, caps=True):
    radial = [(math.cos(a), math.sin(a)) for a in
              (2 * math.pi * i / mesh.segs for i in range(mesh.segs))]
    x, y, z = centre
    rings = [[(x + level, y + r * u, z + r * v) if axle else (x + r * u, y + r * v, z + level)
              for u, v in radial] for level, r in profile]
    for lower, upper in zip(rings, rings[1:]):
        for i in range(mesh.segs):
            j = (i + 1) % mesh.segs
            mesh.face(material(key), (lower[i], lower[j], upper[j], upper[i]))
    if caps:
        mesh.face(material(key), rings[0][::-1])
        mesh.face(material(key), rings[-1])


def tyre(mesh, x, y, z, radius, width, rim, detail=False):
    half = width / 2.
    tyre_profile = [(-half, radius * .78), (-half * .87, radius * .94),
                    (-half * .65, radius), (half * .65, radius),
                    (half * .87, radius * .94), (half, radius * .78)]
    lathe(mesh, (x, y, z), tyre_profile, 'rubber', axle=True)
    out = math.copysign(1., x)
    plate = x + out * (half + .010)
    lathe(mesh, (plate, y, z), ((-.015, radius*.57), (.015, radius*.57)), rim, axle=True)
    lathe(mesh, (plate + out * .011, y, z), ((-.013, radius*.235), (.013, radius*.235)), 'iron', axle=True)
    if not detail:
        return
    if radius > .50:
        tread_count = 15
        for i in range(tread_count):
            for side in (-1., 1.):
                angle = math.tau * i / tread_count + .095 * side
                radial = np.array((0., math.cos(angle), math.sin(angle)))
                plane = np.array((0., -math.sin(angle), math.cos(angle)))
                first = np.array((1., 0., 0.)) * side
                axis = first * .92 + plane * .39
                axis /= np.linalg.norm(axis)
                across = np.cross(radial, axis)
                centre = np.array((x + half * .42 * side, y, z)) + radial * (radius - .008)
                mesh.box(material('tread'), centre, (half*.43, .021, .020), (axis, across, radial))
    for i in range(5):
        angle = math.tau * i / 5
        yy, zz = y + radius * .30 * math.cos(angle), z + radius * .30 * math.sin(angle)
        block(mesh, 'iron', (plate + out*.014, yy, zz), (.015, .017, .017))


def fender(mesh, x, y, z, near):
    def point(a, width, radius):
        return (x + width, y + radius * math.cos(a), z + radius * math.sin(a))

    shell = [math.radians(23 + 139 * i / (9 if near else 4)) for i in range(10 if near else 5)]
    for a, b in zip(shell, shell[1:]):
        mesh.face(material('cream'), [point(a, -.206, .75), point(b, -.206, .75),
                                      point(b, .206, .75), point(a, .206, .75)])
        for side in (-1., 1.):
            width = side * .206
            points = [point(a, width, .75), point(b, width, .75),
                      point(b, width, .70), point(a, width, .70)]
            mesh.face(material('cream'), points if side > 0. else points[::-1])


def tractor(near):
    mesh = Mesh(16 if near else 8)
    block(mesh, 'paint_dark', (0., -.13, .63), (.28, 1.32, .16))
    block(mesh, 'paint_orange', (0., .67, 1.04), (.31, .785, .27))
    block(mesh, 'paint_orange', (0., .69, 1.319), (.266, .73, .075))
    block(mesh, 'cream', (0., 1.47, 1.068), (.266, .057, .24))
    block(mesh, 'iron', (0., 1.532, 1.06), (.214, .022, .185))
    block(mesh, 'iron', (0., 1.583, .60), (.28, .127, .063))
    block(mesh, 'paint_dark', (0., -.91, .72), (.50, .106, .105))
    block(mesh, 'iron', (0., 1.13, .344), (.64, .068, .052))
    block(mesh, 'paint_dark', (0., -.70, .904), (.39, .34, .083))
    block(mesh, 'iron', (0., -.92, 1.17), (.212, .17, .049))
    beam(mesh, 'iron', (0., -1.08, 1.18), (0., -1.17, 1.43), .206, .038)
    beam(mesh, 'iron', (0., -.32, 1.09), (0., -.497, 1.50), .026)
    lathe(mesh, (-.204, .68, 0.), ((1.26, .046), (1.93, .041), (2.065, .035)), 'iron')
    block(mesh, 'iron', (-.205, .693, 2.079), (.060, .058, .019))
    for side in (-1., 1.):
        x = .728 * side
        tyre(mesh, x, -.92, .698, .679, .423, 'cream', near)
        tyre(mesh, .648 * side, 1.122, .371, .370, .174, 'cream', near)
        fender(mesh, x, -.92, .698, near)
        block(mesh, 'cream', (side*.312, .71, 1.205), (.015, .69, .027))
        block(mesh, 'paint_dark', (side*.369, -.36, .647), (.12, .19, .023))
    if near:
        for dz in range(7):
            block(mesh, 'zinc', (0., 1.557, .895 + .054*dz), (.195, .007, .009))
        for side in (-1., 1.):
            x = .289 * side
            mesh.disc_y(material('lens'), x, 1.517, 1.37, .078, front=False)
            mesh.disc_y(material('cream'), x, 1.514, 1.37, .094, front=False)
            block(mesh, 'iron', (side*.302, 1.435, 1.344), (.088, .072, .078))
            for y in (.02, .13, .24, .35):
                block(mesh, 'paint_dark', (side*.312, y, 1.05), (.008, .018, .076))
            block(mesh, 'red', (side*.657, -1.407, 1.109), (.049, .018, .035))
        beam(mesh, 'iron', (0., -.79, 1.), (.125, -.70, 1.201), .017)
        lathe(mesh, (.125, -.70, 0.), ((1.197, .032), (1.234, .035)), 'iron')
        wheel = [(math.cos(i*math.tau/12)*.206, -.497+math.sin(i*math.tau/12)*.206, 1.50)
                 for i in range(12)]
        for a, b in zip(wheel, wheel[1:]+wheel[:1]):
            beam(mesh, 'iron', a, b, .014)
        for spoke in wheel[::4]:
            beam(mesh, 'iron', (0., -.497, 1.50), spoke, .010)
    else:
        lathe(mesh, (0., -.497, 0.), ((1.47, .181), (1.50, .184)), 'iron')
    return mesh


def bale(mesh, centre, half, key, near, yaw=0.):
    if not near:
        block(mesh, key, centre, half, yaw)
        return
    x, y, z = centre
    w, d, h = half
    bevel = .055
    outline = ((-w+bevel, -d), (w-bevel, -d), (w, -d+bevel), (w, d-bevel),
               (w-bevel, d), (-w+bevel, d), (-w, d-bevel), (-w, -d+bevel))
    c, s = math.cos(yaw), math.sin(yaw)

    def at(px, py, pz):
        return (x+px*c-py*s, y+px*s+py*c, z+pz)

    def face(k, points, uv):
        mesh.face(material(k), [at(*p) for p in points], uv)

    for i, (a, b) in enumerate(outline):
        u, v = outline[(i+1) % len(outline)]
        run = 1.75 * math.hypot(a-u, b-v)
        face(key, ((a,b,-h), (u,v,-h), (u,v,h), (a,b,h)),
             ((i*.21,0.), (i*.21+run,0.), (i*.21+run,3.5*h), (i*.21,3.5*h)))
    for pz, ring in ((-h, outline[::-1]), (h, outline)):
        face(key, [(a,b,pz) for a,b in ring], [(1.75*a, 1.75*b) for a,b in ring])
    for line in (-d*.42, d*.37):
        first, second = line-.009, line+.009
        face('strap', ((-w, first, h+.002), (w, first, h+.002),
                       (w, second, h+.002), (-w, second, h+.002)), None)
        for end in (-1., 1.):
            edge = end*(w+.002)
            points = [(edge, first, -h), (edge, second, -h), (edge, second, h), (edge, first, h)]
            face('strap', points if end > 0. else points[::-1], None)


def hay_trailer(near):
    mesh = Mesh(12 if near else 8)
    block(mesh, 'iron', (0., -.42, .532), (.77, 1.43, .084))
    block(mesh, 'timber', (0., -.335, .683), (1.00, 1.635, .085))
    block(mesh, 'iron', (0., -.43, .389), (.91, .051, .056))
    for side in (-1., 1.):
        tyre(mesh, side*.873, -.43, .392, .388, .236, 'green_light', near)
        beam(mesh, 'green', (side*.61, 1.14, .555), (0., 2.21, .345), .055)
        for y in (-1.92, .95):
            block(mesh, 'green', (side*1.017, y, .948), (.045,.038,.30))
        for z in (.872, 1.064):
            block(mesh, 'green_light' if near and z > 1. else 'green',
                  (side*1.019, -.323, z), (.044, 1.615, .092))
    for y in (-1.982, 1.28):
        block(mesh, 'green', (0., y, .972), (1.01, .045, .175))
    lathe(mesh, (0., 2.214, 0.), ((.306, .070), (.376, .070)), 'iron')
    block(mesh, 'iron', (0., 1.83, .149), (.041, .048, .149))
    block(mesh, 'zinc', (0., 1.83, .018), (.113, .076, .018))
    if near:
        for x in (-.86, .86):
            block(mesh, 'red', (x, -2.029, .771), (.078, .016, .046))
        for x in (-1., 1.):
            for y in (-1.13, -.29, .55):
                block(mesh, 'iron', (x*1.06, y, .987), (.013, .018, .18))
    for i, y in enumerate((-1.39, -.40, .59)):
        for layer in range(3 if i != 2 else 2):
            for x in (-.46, .46):
                bale(mesh, (x + .015 * layer, y + layer * .023, .919 + layer * .350),
                     (.443, .455, .168), ('straw', 'straw_light', 'straw_old')[(layer+i+(x>0))%3], near,
                     .028 * (1 if x > 0 else -1) * layer)
    return mesh


def square_bales(near):
    mesh = Mesh(8)
    for rise in range(4):
        for i, x in enumerate((-.527, .527) if rise < 3 else (-.16,)):
            for j, y in enumerate((-.695, -.231, .231, .695) if rise < 3 else (-.34, .20)):
                across = (rise % 2 and rise < 3)
                point = (y*1.06, x*.91) if across else (x, y)
                bale(mesh, (*point, .175+rise*.348), (.51,.223,.175),
                     ('straw', 'straw_light', 'straw_old')[(i+j+rise)%3], near,
                     (math.pi/2 if across else 0.) + (.025*(i-j) if near else 0.))
    return mesh


def log(mesh, centre, depth, radii, cut, phase, near):
    x,y,z = centre
    segments = 5 if near else 4
    radial = [(math.cos(phase+math.tau*i/segments), math.sin(phase+math.tau*i/segments))
              for i in range(segments)]
    a = [(x+r*u, y+depth, z+r*v) for (u,v),r in zip(radial, radii)]
    b = [(x+r*u*.89, y-depth, z+r*v*.95) for (u,v),r in zip(radial, radii)]
    bark = 'bark_light' if cut == 'wood_cut_light' else 'bark'
    for i in range(segments):
        j = (i+1)%segments
        mesh.face(material(bark), (a[i], a[j], b[j], b[i]))
    for ring, basis in ((b, radial), (a[::-1], radial[::-1])):
        mesh.face(material(cut), ring, [(.5+.48*u, .5+.48*v) for u,v in basis])


def covered_firewood(near):
    mesh = Mesh(8)
    for x in (-1.045, 0., 1.045):
        block(mesh, 'timber', (x, 0., .065), (.057, .568, .065))
    for y in (-.48, .48):
        block(mesh, 'timber', (0., y, .149), (1.082, .056, .045))
        top = 1.315+.235*y
        for x in (-1.041, 1.041):
            block(mesh, 'timber', (x, y, (.105+top)/2.), (.047, .048, (top-.105)/2.))
    beam(mesh, 'timber', (-1.03,-.52,.275), (1.03,-.52,1.04), .036)
    beam(mesh, 'timber', (1.03,-.534,.275), (-1.03,-.534,1.04), .036)
    pitch = math.atan(.235)
    axes = ((1.,0.,0.), (0.,math.cos(pitch),math.sin(pitch)), (0.,-math.sin(pitch),math.cos(pitch)))
    mesh.box(material('iron'), (0.,0.,1.342), (1.157,.670,.035), axes)
    if near:
        for x in np.linspace(-1.11,1.11,16):
            mesh.box(material('zinc'), (float(x),-.004,1.367), (.019,.657,.012), axes)
    rng = random.Random(1753)
    for row in range(6):
        for col in range(8 if near else 5):
            width = 1.84/(8 if near else 5)
            x = -.92 + (col+.5)*width + rng.uniform(-.039,.039)
            z = .273+.151*row+rng.uniform(-.039,.038)
            depth = rng.uniform(.30,.44)
            radii = tuple(rng.uniform(.70,.98)*width*.50 for _ in range(5))
            colour = 'wood_cut_light' if rng.random() > .48 else 'wood_cut'
            log(mesh, (x,rng.uniform(-.048,.049),z), depth, radii, colour, rng.random()*math.tau, near)
    return mesh


def milk_churns(near):
    mesh = Mesh(12 if near else 7)
    for x, y, scale in ((-.382,.064, .94), (.0,-.119,1.), (.342,.112,.79)):
        def profile(rows):
            return [(z*scale, r*scale) for z, r in rows]

        lathe(mesh, (x,y,0.), profile(((0.,.141), (.045,.153), (.355,.155), (.409,.149),
                                       (.505,.103), (.580,.103))), 'zinc')
        lathe(mesh, (x,y,0.), profile(((.578,.120), (.607,.116), (.629,.084), (.632,.045))), 'shine')
        if near:
            lathe(mesh, (x,y,0.), profile(((.039,.153), (.057,.154))), 'shine', caps=False)
            block(mesh, 'iron', (x, y, .648*scale), (.026*scale,.017,.020))
            for side in (-1., 1.):
                a = x + side * .120*scale
                b = x + side * .195*scale
                loop = ((a,y,.421*scale), (b,y,.444*scale), (b,y,.521*scale), (a,y,.540*scale))
                for i, (start, end) in enumerate(zip(loop, loop[1:])):
                    beam(mesh, 'iron', start, end, .012, .009 if i == 1 else None)
    return mesh


def collision(name):
    mesh = Mesh(6)
    if name == 'tractor':
        block(mesh, 'iron', (0., .14, .805), (.32, 1.40, .50))
        for side in (-1.,1.):
            block(mesh, 'rubber', (side*.732, -.92, .67), (.211, .55, .65))
            block(mesh, 'rubber', (side*.648, 1.122, .35), (.091, .29, .34))
    elif name == 'hay_trailer':
        block(mesh, 'iron', (0., -.385, 1.092), (.997, 1.60, .447))
        for side in (-1.,1.):
            block(mesh, 'rubber', (side*.874, -.43, .36), (.12, .31, .35))
    elif name == 'square_bales':
        block(mesh, 'straw', (0.,0.,.526), (1.02,.904,.526))
    elif name == 'covered_firewood':
        block(mesh, 'timber', (0.,0.,.60), (1.087,.49,.60))
    return mesh


def textures(out=OUT):
    sys.path.insert(0, str(ROOT / 'server'))
    import bc7

    def store(texture, image):
        levels = bc7.mips(np.asarray(image))
        data = b''.join(bc7.encode(level) for level in levels)
        (out / f'{texture}.color.dds').write_bytes(bc7.header(*image.size, len(levels)) + data)
        normal = np.asarray(image.resize((128, 128), Image.Resampling.LANCZOS))
        write_normal(out / f'{texture}.normal.dds', normal, 1.4 if texture == 'straw' else .9)

    rng = random.Random(1277)
    size = 256
    straw = Image.new('RGB', (size, size), (184, 151, 86))
    draw = ImageDraw.Draw(straw)
    for i in range(5200):
        x, y = rng.randrange(size), rng.randrange(size)
        length, lean = rng.randrange(4, 53), rng.randint(-8, 8)
        value = rng.randint(-29, 30) if i % 5 else rng.randint(-42, 44)
        colour = (188+value, 154+value, 88+value)
        for dx in (0, -size):
            for dy in (0, -size if lean >= 0 else size):
                draw.line((x+dx, y+dy, x+dx+length, y+dy+lean), fill=colour, width=1+(i % 7 == 0))
    store('straw', straw)

    size = 128
    grain = Image.new('RGB', (size,size))
    data = []
    for y in range(size):
        for x in range(size):
            dx, dy = x-63.0, y-65.0
            rad = math.hypot(dx*.99,dy*1.03)
            rings = math.sin(1.04*rad+.8*math.sin(dx*.044)+.45*math.sin(dy*.11))
            value = -int(17*max(0.,rings)**3) + rng.randint(-9,9)
            data.append((181+value, 143+value, 93+value))
    grain.putdata(data)
    store('end_grain', grain)


def materials():
    materials = {}
    for key, (color, metallic, roughness, texture) in MATERIALS.items():
        name = material(key)
        stage = dict(baseColorFactor=[*color, 1.], roughnessFactor=roughness, metallicFactor=metallic)
        if texture:
            stage['baseColorMap'] = f'{VFS}/{texture}.color.dds'
            stage['normalMap'] = f'{VFS}/{texture}.normal.dds'
        materials[name] = dict(name=name, mapTo=name, **{'class':'Material'}, version=1.5, Stages=[stage],
                               persistentId=str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth:'+name)))
    return materials


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'main.materials.json').write_text(json.dumps(materials(), indent=2)+'\n', encoding='utf-8')
    textures()
    for model in (tractor, hay_trailer, square_bales, covered_firewood, milk_churns):
        name = 'bne_fr_farm_' + model.__name__
        write_dae(OUT / f'{name}.dae', name, [(125, model(True)), (2, model(False))], collision(model.__name__))


if __name__ == '__main__':
    build()

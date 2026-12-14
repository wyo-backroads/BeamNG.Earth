"""Author French crop stands. Convert their maps with tools/mod_textures_dds.py."""
import json
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageEnhance

from build_rail_crossing_props import Mesh, write_dae


VFS = '/levels/beamng_earth/art/shapes/beamngEarth/fr_crops'
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'mod/beamng_earth' / VFS.lstrip('/')
SOURCES = ROOT / 'mod/texture_sources' / VFS.lstrip('/')
HEIGHTS = {'cereal': .9, 'maize': 1.7, 'sunflower': 1.3}
UNDERTONE = {'cereal': (160, 133, 78), 'maize': (83, 117, 37), 'sunflower': (86, 110, 44)}
FOOTPRINTS = (('', 1.), ('_half', .5), ('_quarter', .25))


def _wheat(draw, x, top, lean, rand):
    gold = rand.choice(((172, 145, 86), (193, 162, 97), (160, 130, 73), (203, 173, 107)))
    draw.line((x, 126, x+lean, top+13), fill=gold, width=2)
    for y in (top+27, top+40, top+54):
        if y < 121:
            draw.line((x, y+12, x+rand.randrange(-9, 10), y), fill=gold, width=1)
    mid = x+lean
    for row in range(7):
        y = top+2*row
        side = (-1)**row
        draw.polygon(((mid, y+4), (mid+side*3, y+2), (mid+side*3, y-1), (mid, y)), fill=gold)
        draw.line((mid+side*2, y, mid+side*5, y-5), fill=gold)


def _maize(draw, x, top, lean, rand):
    stem = rand.choice(((74, 113, 30), (83, 126, 39), (101, 145, 52)))
    draw.line((x, 128, x+lean, top+13), fill=stem, width=3)
    for i, y in enumerate((top+26, top+38, top+49, top+62, top+75)):
        if y > 109:
            continue
        side = (-1)**i
        stretch = rand.randrange(12, 24)*side
        draw.polygon(((x, y+12), (x+.38*stretch, y-3), (x+stretch, y-5),
                      (x+.69*stretch, y+1), (x+.33*stretch, y+7)), fill=stem)
        draw.line((x, y+9, x+.68*stretch, y), fill=(137, 158, 66))
    for j in (-6, -3, 0, 3, 6):
        draw.line((x+lean, top+16, x+lean+j, top+abs(j)//2), fill=(172, 150, 69), width=1)


def _sunflower(draw, x, top, lean, rand):
    green = rand.choice(((65, 103, 34), (80, 119, 35), (95, 125, 51)))
    draw.line((x, 128, x+lean, top+11), fill=green, width=2)
    for i, y in enumerate((top+24, top+39, top+53, top+66)):
        if y > 109:
            continue
        s = (-1)**i
        draw.polygon(((x, y+8), (x+8*s, y-3), (x+17*s, y-4), (x+13*s, y+6), (x+5*s, y+9)), fill=green)
    x += lean
    for a, b in ((7, 4), (6, 7), (3, 8)):
        draw.ellipse((x-a, top+7-b, x+a, top+7+b), fill=(216, 154, 29))
    draw.ellipse((x-3, top+4, x+3, top+10), fill=(83, 57, 26))


def texture(kind):
    paints = {'cereal': (_wheat, 5), 'maize': (_maize, 18), 'sunflower': (_sunflower, 20)}
    fn, spacing = paints[kind]
    img = Image.new('RGBA', (512, 128), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    seed = Random(77)
    for x in range(3, 512, spacing):
        fn(draw, x+seed.randrange(-2, 3), seed.randrange(5, 38), seed.randrange(-4, 5), seed)
    return img


def _ribbon(mesh, material, points, phase):
    for (x, y, top), (xx, yy, tt) in zip(points[:-1], points[1:]):
        u0, u1 = phase + x*.233, phase + xx*.233
        pts = ((x, y, -.75), (xx, yy, -.75), (xx, yy, tt), (x, y, top))
        uvs = ((u0, 0.), (u1, 0.), (u1, 1.), (u0, 1.))
        mesh.face(material, pts, uvs)


def module(material, height, near, footprint=1.):
    m = Mesh()
    seeds = Random(104)
    row_count = round((21 if material.endswith('cereal') else 19) * footprint)
    for i in range(row_count):
        # Mature rows nearly meet the next stand. Keep small bends and crown
        # height changes so the join does not look like a solid block.
        # There are no transverse walls across an entire crop stand.
        across = (i+.5)/row_count-.5
        y = 19.4 * footprint * across + seeds.uniform(-.16, .16)
        shoulder = (2.*across)**2
        taper = .25*shoulder
        xa = footprint * (-17.38 + taper + seeds.uniform(0., .28))
        xb = footprint * (17.38 - taper - seeds.uniform(0., .28))
        phase = seeds.random()
        top = height * seeds.uniform(.94, 1.01)
        margin = 9.8 * footprint - abs(y)
        sway = min(.49, margin) * seeds.uniform(-1., 1.)
        points = [(xa, y, top*(seeds.uniform(.97, 1.) - .025*shoulder)),
                  (footprint*(-6.+seeds.uniform(-1.4, 1.4)), y+sway, top*seeds.uniform(.97, 1.03)),
                  (footprint*(6.+seeds.uniform(-1.4, 1.4)), y-sway, top*seeds.uniform(.97, 1.03)),
                  (xb, y, top*(seeds.uniform(.97, 1.) - .025*shoulder))]
        offset = seeds.uniform(-12., 12.) * footprint
        wing = min(margin, seeds.uniform(.26, .39))
        if near:
            _ribbon(m, material, points, phase)
            # One short diagonal leaf cluster lends the furrow depth when
            # viewed end-on, without filling the bare space between rows.
            _ribbon(m, material, [(offset-.48, y-wing, top*.96), (offset+.52, y+wing, top*.92)], phase+.41)
        else:
            # Simplify the bends at a distance, keeping the rows and their light consistent.
            _ribbon(m, material, (points[0], points[-1]), phase)
    # Each ribbon depicts many stalks. One canopy normal keeps their sunlight
    # consistent across row bends, both sides of the cards and both detail levels.
    # Forest tilts this local up vector with the field grade.
    m.n[:] = [(0., 0., 1.)] * len(m.p)
    return m


def main(*, textures=True):
    shapes = OUT / 'v2'  # distinct from compiled shapes with horizontal normals
    shapes.mkdir(parents=True, exist_ok=True)
    SOURCES.mkdir(parents=True, exist_ok=True)
    materials = {}
    for kind, height in HEIGHTS.items():
        name = f'bne_fr_crop_{kind}'
        if textures:
            image = texture(kind)
            opacity = image.getchannel('A')
            colour = Image.new('RGB', image.size, UNDERTONE[kind])
            colour.paste(image, mask=opacity)
            # The canopy normals already receive full overhead light. Keep
            # hue variation in the leaves without amplifying the green of a
            # full field again through the material's transmission.
            colour = ImageEnhance.Color(colour).enhance(.72)
            colour = ImageEnhance.Brightness(colour).enhance(.95 if kind == 'cereal' else .90)
            colour.save(SOURCES / f'{name}_b.color.webp', lossless=True)
            opacity.save(SOURCES / f'{name}_o.data.webp', lossless=True)
        for suffix, footprint in FOOTPRINTS:
            shape = name + suffix
            lods = [(round(125 * footprint), module(name, height, True, footprint)),
                    (2, module(name, height, False, footprint))]
            write_dae(shapes / f'{shape}.dae', shape, lods, Mesh())
        materials[name] = {'name': name, 'mapTo': name, 'class': 'Material', 'doubleSided': True,
                           'invertBackFaceNormals': False, 'subSurface': True, 'subSurfaceIntensity': .18,
                           'alphaTest': True, 'alphaRef': 66, 'translucent': False, 'castShadows': False,
                           'version': 1.5, 'Stages': [{'baseColorMap': f'{VFS}/{name}_b.color.dds',
                                                      'opacityMap': f'{VFS}/{name}_o.data.dds',
                                                      'roughnessFactor': .91}, {}, {}, {}]}
    (OUT / 'fr_crops.materials.json').write_text(json.dumps(materials, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

"""Author French crop stands. Convert their maps with tools/mod_textures_dds.py."""
import json
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

from build_rail_crossing_props import Mesh, write_dae


VFS = '/levels/beamng_earth/art/shapes/beamngEarth/fr_crops'
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'mod/beamng_earth' / VFS.lstrip('/')
SOURCES = ROOT / 'mod/texture_sources' / VFS.lstrip('/')
HEIGHTS = {'cereal': .9, 'maize': 1.7, 'sunflower': 1.3}
UNDERTONE = {'cereal': (172, 135, 62), 'maize': (83, 117, 37), 'sunflower': (86, 110, 44)}


def _wheat(draw, x, top, lean, rand):
    gold = rand.choice(((187, 148, 66), (212, 170, 77), (174, 132, 54), (222, 180, 85)))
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


def module(material, height, near):
    m = Mesh()
    y_rows = (-9.30, -7.75, -6.20, -4.65, -3.10, -1.55, 0., 1.55, 3.10, 4.65, 6.20, 7.75, 9.30)
    if not near:
        y_rows = y_rows[::2]
    # Sink the ends on uneven ground while keeping the authored crop height.
    low = -.75
    # Texture repeats keep stalk spacing without subdividing the full-length cards.
    for i, y in enumerate(y_rows):
        drift = .30 if i % 2 else -.30
        phase = i * .173
        uv = ((phase, 0.), (8.+phase, 0.), (8.+phase, 1.), (phase, 1.))
        m.face(material, ((-17.2, y, low), (17.2, y+drift, low),
                          (17.2, y+drift, height), (-17.2, y, height)), uv)
    crosses = (-15.5, -11.1, -6.7, -2.3, 2.1, 6.5, 10.9, 15.3)
    if not near:
        crosses = crosses[::2]
    for i, x in enumerate(crosses):
        phase = i * .233
        uv = ((phase, 0.), (4.+phase, 0.), (4.+phase, 1.), (phase, 1.))
        m.face(material, ((x, -9.7, low), (x-.64, 9.7, low),
                          (x-.64, 9.7, height), (x, -9.7, height)), uv)
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCES.mkdir(parents=True, exist_ok=True)
    materials = {}
    for kind, height in HEIGHTS.items():
        name = f'bne_fr_crop_{kind}'
        image = texture(kind)
        opacity = image.getchannel('A')
        colour = Image.new('RGB', image.size, UNDERTONE[kind])
        colour.paste(image, mask=opacity)
        colour.save(SOURCES / f'{name}_b.color.webp', lossless=True)
        opacity.save(SOURCES / f'{name}_o.data.webp', lossless=True)
        write_dae(OUT / f'{name}.dae', name, [(125, module(name, height, True)),
                                              (2, module(name, height, False))], Mesh())
        materials[name] = {'name': name, 'mapTo': name, 'class': 'Material', 'doubleSided': True,
                           'alphaTest': True, 'alphaRef': 66, 'translucent': False, 'castShadows': False,
                           'version': 1.5, 'Stages': [{'baseColorMap': f'{VFS}/{name}_b.color.dds',
                                                      'opacityMap': f'{VFS}/{name}_o.data.dds',
                                                      'roughnessFactor': .91}, {}, {}, {}]}
    (OUT / 'fr_crops.materials.json').write_text(json.dumps(materials, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

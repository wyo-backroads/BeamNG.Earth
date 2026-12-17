"""Build original French street façade sheets for the native floor-band renderer."""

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
from pathlib import Path
import sys
import uuid

from PIL import Image, ImageDraw, ImageFilter
import numpy as np
from window_palette import natural_glow


ROOT = Path(__file__).resolve().parents[1]
VFS = '/levels/beamng_earth/art/shapes/beamngEarth/'
BASE = ROOT / 'mod/beamng_earth' / VFS.lstrip('/')
SIZE = 512
CELL = 128
PALETTES = {
    'stone': ((215, 204, 181), (230, 221, 203), (52, 59, 56)),
    'brick': ((166, 112, 86), (207, 179, 146), (45, 58, 54)),
    'render': ((217, 189, 153), (236, 222, 192), (66, 82, 70)),
}


def shade(color, factor):
    return tuple(min(255, round(value * factor)) for value in color)


def substrate(typ, rng):
    wall = PALETTES[typ][0]
    fine = rng.normal(0, 2.2, (SIZE, SIZE))
    noise = Image.fromarray(rng.integers(70, 185, (28, 28), dtype=np.uint8)).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    mottled = (np.asarray(noise, dtype=float) - 128.) * .23 + fine
    image = Image.fromarray(np.uint8(np.clip(np.asarray(wall) + mottled[:, :, None], 0, 255))).resize((SIZE * 2, SIZE * 2))
    draw = ImageDraw.Draw(image)
    if typ == 'render':
        return image
    step, width = (9, 23) if typ == 'brick' else (20, 64)
    for band in range(4):
        top = band * CELL
        for row in range(1, CELL // step + 1):
            y = (top + row * step) * 2
            draw.line((0, y, SIZE * 2, y), fill=shade(wall, .77 if typ == 'stone' else .85), width=2)
            draw.line((0, y + 2, SIZE * 2, y + 2), fill=shade(wall, 1.06), width=1)
            for x in range(row % 2 * width // 2, SIZE, width):
                draw.line((2 * x, y - 2 * step, 2 * x, y), fill=shade(wall, .82), width=1)
    return image


def bay(image, lights, typ, band, column, rng):
    wall, stone, shutter = PALETTES[typ]
    d = ImageDraw.Draw(image)
    xx, yy = column * CELL, band * CELL
    left, right, top, bottom = (36, 92, 34, 105) if band == 1 else (40, 88, 25, 101)

    def coords(x0, y0, x1, y1):
        return (round(2 * (xx + x0)), round(2 * (yy + y0)), round(2 * (xx + x1)), round(2 * (yy + y1)))

    def rect(x0, y0, x1, y1, color):
        d.rectangle(coords(x0, y0, x1, y1), fill=color)

    def line(points, color, width=1):
        d.line([(round(2 * (xx + x)), round(2 * (yy + y))) for x, y in points], fill=color, width=round(2 * width))

    shadow = shade(stone, .71)
    edge = shade(stone, 1.10)
    rect(left - 6, top - 4, right + 7, bottom + 7, shade(wall, .81))
    rect(left - 4, top - 5, right + 4, bottom + 2, shadow)
    rect(left - 5, top - 6, right + 3, bottom + 1, stone)
    if band == 2 or (band == 0 and typ == 'brick'):
        h = 22 if band == 2 else 16
        # A stone or brick arch, with joints fanning out to the face.
        d.pieslice(coords(left - 7, top - h, right + 7, top + h), 180, 360, fill=shadow)
        d.pieslice(coords(left - 6, top - h + 1, right + 6, top + h + 1), 180, 360, fill=stone)
        d.pieslice(coords(left, top - h + 7, right, top + h - 5), 180, 360, fill=(49, 60, 62))
        line(((60, top - h + 1), (60, top - h + 8)), edge, 2)
        rect(62, top - h + 2, 66, top - h + 7, edge)
    elif band == 1:
        d.polygon([coords(x, y, x, y)[:2] for x, y in ((left - 11, 26), (64, 10), (right + 11, 26))], fill=shadow)
        line(((left - 9, 25), (64, 12), (right + 9, 25)), edge, 2)
        rect(left - 10, 26, right + 10, 28, stone)
    else:
        rect(left - 7, top - 7, right + 5, top - 5, edge)
        rect(left - 4, top - 2, right + 3, top - 1, shadow)

    rect(left, top, right, bottom, (40, 45, 43))
    for y in range(top + 2, bottom - 2):
        # Cool sky reflected in the upper glass, darker frames and curtain folds.
        tint = (56 - (y - top) // 4, 67 - (y - top) // 5, 71 - (y - top) // 5)
        rect(left + 3, y, right - 3, y, tint)
        if column in (0, 3):
            rect(left + 4, y, left + 9 + (y - top) // 20, y, shade(tint, 1.31))
    glass_frame = shade(stone, .66 if typ == 'stone' and band == 0 else .54)
    rect(left + 1, top + 1, right - 1, top + 3, glass_frame)
    rect(left + 1, bottom - 4, right - 1, bottom - 2, glass_frame)
    for x in (left + 2, 63, right - 2):
        rect(x - 1, top + 3, x + 1, bottom - 4, glass_frame)
    for y in (top + 21, bottom - 23):
        rect(left + 2, y, right - 2, y + 1, glass_frame)
    if band == 3:
        for x0, x1 in ((left - 17, left - 6), (right + 6, right + 17)):
            paint = shade(shutter, (.98, 1.22, .89, 1.10)[column])
            rect(x0 + 1, top + 1, x1 + 2, bottom + 2, shadow)
            rect(x0, top, x1, bottom, paint)
            for y in range(top + 4, bottom - 2, 4):
                rect(x0 + 1, y + 1, x1 - 1, y + 1, shade(paint, .77))
            rect(x0, top, x0 + 1, bottom, shade(paint, 1.22))

    # Cast iron and stone lintels are baked rather than duplicated as objects.
    if band != 3 or column % 2 == 0:
        inset = 0 if band == 0 else 19
        lo, hi = inset, CELL - inset
        rail = (40, 44, 42)
        for x in range(lo + 3, hi, 7):
            line(((x, 79), (x, 99)), rail, 1.2)
            if x % 2:
                line(((x, 83), (x + 2, 89), (x, 95), (x - 2, 89), (x, 83)), rail, .68)
        rect(lo, 79, hi, 80, (48, 53, 50))
        rect(lo, 80, hi, 81, rail)
        rect(lo, 98, hi, 100, rail)
    if band == 0:
        rect(0, 103, 128, 104, edge)
        rect(0, 105, 128, 108, stone)
        rect(0, 109, 128, 110, shadow)
    else:
        rect(left - 7, bottom + 2, right + 7, bottom + 3, edge)
        rect(left - 7, bottom + 4, right + 7, bottom + 6, shadow)
    rect(0, 117, 128, 118, edge)
    rect(0, 119, 128, 121, shade(stone, 1.04))
    rect(0, 122, 128, 124, shade(wall, .78))

    if lights:
        cutoff = rng.random()
        for mask, threshold in zip(lights, (.59, .36, .18)):
            if cutoff >= threshold:
                continue
            draw = ImageDraw.Draw(mask)
            warm = (rng.integers(95, 195).item(), rng.integers(65, 126).item(), rng.integers(42, 81).item())
            for x0, x1 in ((left + 5, 60), (66, right - 5)):
                for ya, yb in ((top + 5, top + 19), (top + 24, bottom - 25), (bottom - 20, bottom - 6)):
                    draw.rectangle(coords(x0, ya, x1, yb), fill=warm)


def sheets():
    rng = np.random.default_rng(1927)
    lights = [Image.new('RGB', (SIZE * 2, SIZE * 2)) for _ in range(3)]
    images = {}
    for typ in PALETTES:
        image = substrate(typ, rng)
        for row in range(4):
            for col in range(4):
                bay(image, lights if typ == 'stone' else None, typ, row, col, rng)
        images[typ] = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return images, [m.filter(ImageFilter.GaussianBlur(.8)).resize((256, 256), Image.Resampling.LANCZOS) for m in lights]


def main():
    sys.path.insert(0, str(ROOT / 'server'))
    import bc7

    images, lights = sheets()
    out = BASE / 'fr_urban'
    out.mkdir(exist_ok=True)
    for key, image in images.items():
        (out / (key + '.color.dds')).write_bytes(bc7.dds(np.asarray(image)))
    for name, image in zip(('windows', 'windows_late', 'windows_dawn'), lights):
        (out / (name + '.emissive.dds')).write_bytes(bc7.dds(np.asarray(natural_glow(image))))
    path = BASE / 'buildings.materials.json'
    mats = json.loads(path.read_text())
    for name in images:
        key = 'bne_fr_urban_' + name
        mats[key] = {'name': key, 'mapTo': key, 'class': 'Material', 'version': 1.5,
                     'persistentId': str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth/' + key)),
                     'Stages': [{'baseColorMap': VFS + f'fr_urban/{name}.color.dds',
                                 'emissiveMap': VFS + 'fr_urban/windows.emissive.dds',
                                 'emissiveFactor': [0, 0, 0], 'emissiveIntensity': 100,
                                 'roughnessFactor': .87, 'metallicFactor': 0, 'vertColor': True}],
                     'translucent': False}
    path.write_text(json.dumps(mats, indent=2) + '\n')


if __name__ == '__main__':
    main()

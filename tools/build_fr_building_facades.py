"""Build the French window sheets used by the procedural buildings and distant skyline."""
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

import numpy as np
from PIL import Image, ImageDraw

from window_palette import natural_glow

ROOT = Path(__file__).resolve().parents[1]
VFS = "/levels/beamng_earth/art/shapes/beamngEarth/fr_buildings_facades/"
OUT = ROOT / "mod/beamng_earth" / VFS.lstrip("/")
SIZE = 512
LATE = ("", "_late", "_dawn")


def masonry(wall, joint, courses, bays, size, rng):
    """Lay the joints across a periodic, lightly weathered sheet."""
    noise = rng.normal(0, 1.8, (size, SIZE))
    grain = Image.fromarray(rng.integers(0, 255, (size // 12, 40), dtype=np.uint8))
    noise += (np.asarray(grain.resize((SIZE, size), Image.Resampling.BICUBIC), float) - 128) * .055
    image = Image.fromarray(np.clip(np.asarray(wall) + noise[:, :, None], 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for course in range(courses):
        y = round(course * size / courses)
        draw.line((0, y, SIZE - 1, y), fill=joint)
        for bay in range(bays):
            x = round((bay + .5 * (course % 2)) * SIZE / bays)
            draw.line((x, y, x, round((course + 1) * size / courses) - 1), fill=joint)
    return image


def glazing(draw, box, rng, *, crossbar=True):
    x0, y0, x1, y1 = box
    shade = int(rng.integers(-9, 10))
    frame = (86, 91, 87)
    draw.rectangle(box, fill=(37 + shade, 49 + shade, 55 + shade), outline=frame)
    draw.rectangle((x0 + 2, y0 + 2, x1 - 2, y0 + (y1 - y0) // 3),
                   fill=(65 + shade, 77 + shade, 82 + shade))
    middle = (x0 + x1) // 2
    draw.line((middle, y0, middle, y1), fill=frame)
    if crossbar:
        middle = (y0 + y1) // 2
        draw.line((x0, middle, x1, middle), fill=frame)


def glow(lights, box, rng):
    threshold = rng.random()
    level = int(rng.integers(85, 181))
    x0, y0, x1, y1 = box
    colour = (level, round(level * .83), round(level * .58))
    for mask, share in zip(lights, (.58, .37, .19)):
        if threshold < share:
            ImageDraw.Draw(mask).rectangle((x0 + 2, y0 + 2, x1 - 2, y1 - 2), fill=colour)


def masks(size):
    return [Image.new("RGB", (size, size)) for _ in LATE]


def facade(rng):
    image = Image.new("RGB", (SIZE, SIZE))
    lights = masks(SIZE)
    rows = (
        (3, (205, 194, 174), (175, 163, 143), 5, 9),
        (4, (186, 181, 170), (138, 139, 133), 4, 4),
        (5, (214, 203, 185), (186, 172, 151), 5, 10),
        (5, (163, 103, 85), (139, 96, 79), 14, 23),
    )
    for row, (bays, wall, joint, courses, blocks) in enumerate(rows):
        y = row * 128
        image.paste(masonry(wall, joint, courses, blocks, 128, rng), (0, y))
        draw = ImageDraw.Draw(image)
        for bay in range(bays):
            x = round((bay + .5) * SIZE / bays)
            half = 24 if row == 1 else 22
            top, bottom = y + (36 if row == 1 else 24), y + 100
            trim = (212, 205, 190) if row == 1 else (225, 211, 184)
            box = (x - half, top, x + half, bottom)
            draw.rectangle((box[0] - 4, top - 3, box[2] + 5, bottom + 5), fill=(117, 106, 93))
            draw.rectangle((box[0] - 4, top - 5, box[2] + 4, bottom + 3), fill=trim)
            if row in (0, 3):
                draw.pieslice((box[0] - 5, top - 13, box[2] + 5, top + 11), 180, 360, fill=trim)
                draw.pieslice((box[0] + 2, top - 7, box[2] - 2, top + 10), 180, 360, fill=(48, 54, 52))
                draw.line((x, top - 12, x, top - 5), fill=(167, 151, 130), width=2)
            glazing(draw, box, rng)
            if row in (2, 3):
                shutter = ((82, 99, 90), (106, 107, 98), (103, 88, 81))[(bay + row) % 3]
                for a, b in ((box[0] - 13, box[0] - 6), (box[2] + 6, box[2] + 13)):
                    draw.rectangle((a, top + 1, b, bottom), fill=shutter)
                    for s in range(top + 5, bottom, 5):
                        draw.line((a + 1, s, b - 1, s), fill=tuple(v - 18 for v in shutter))
            if row == 0:
                for s in range(x - 28, x + 29, 5):
                    draw.line((s, bottom - 18, s, bottom), fill=(59, 58, 56))
                draw.line((x - 30, bottom - 18, x + 30, bottom - 18), fill=(59, 58, 56), width=2)
            draw.rectangle((box[0] - 6, bottom + 1, box[2] + 6, bottom + 4), fill=trim)
            glow(lights, box, rng)
        draw.line((0, y + 115, SIZE - 1, y + 115), fill=joint, width=2)
        draw.line((0, y + 117, SIZE - 1, y + 117), fill=tuple(min(255, v + 14) for v in wall), width=2)
    return image, lights


def commerce(rng):
    image = Image.new("RGB", (SIZE, SIZE), (148, 150, 146))
    lights = masks(SIZE)
    lobby = Image.new("RGB", image.size, (149, 148, 139))
    for row, bays in enumerate((5, 4, 2, 3)):
        y = row * 128
        draw = ImageDraw.Draw(image)
        for bay in range(bays):
            x0, x1 = round(bay * SIZE / bays), round((bay + 1) * SIZE / bays) - 1
            if row == 2:  # timber shopfronts, with a separately framed door and unlettered fascia
                paint = ((53, 73, 65), (84, 53, 52))[bay]
                draw.rectangle((x0 + 7, y + 12, x1 - 7, y + 119), fill=(214, 199, 171))
                draw.rectangle((x0 + 13, y + 17, x1 - 13, y + 111), fill=paint)
                draw.rectangle((x0 + 21, y + 24, x1 - 20, y + 36), outline=(166, 146, 107))
                for a, b in ((x0 + 23, x1 - 77), (x1 - 64, x1 - 20)):
                    box = (a, y + 42, b, y + 103)
                    glazing(draw, box, rng, crossbar=False)
                    glow(lights, box, rng)
            else:
                box = (x0 + 8, y + 15, x1 - 8, y + 107)
                glazing(draw, box, rng, crossbar=row != 0)
                draw.line((x0 + 2, y + 114, x1, y + 114), fill=(196, 193, 181), width=3)
                glow(lights, box, rng)
    draw = ImageDraw.Draw(lobby)
    for bay in range(3):
        x0, x1 = round(bay * SIZE / 3), round((bay + 1) * SIZE / 3) - 1
        for row in range(2):
            y = 256 * row
            glazing(draw, (x0 + 10, y + 19, x1 - 10, y + 235), rng)
            draw.line((x0 + 66, y + 153, x1 - 66, y + 153), fill=(166, 150, 103), width=3)
    return image, lights, lobby


def skyline(rng):
    side = 256
    image = Image.new("RGB", (side, side), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    lights = masks(side)
    for y in range(0, side, 16):
        for x in range(0, side, 16):
            box = (x + 4, y + 3, x + 11, y + 12)
            glazing(draw, box, rng, crossbar=False)
            draw.line((x + 3, y + 13, x + 12, y + 13), fill=(193, 189, 180))
            glow(lights, box, rng)
    return image, lights


def generate():
    sys.path.insert(0, str(ROOT / "server"))
    import bc7

    rng = np.random.default_rng(31227)
    face, face_light = facade(rng)
    glass, glass_light, lobby = commerce(rng)
    sky, sky_light = skyline(rng)
    OUT.mkdir(parents=True, exist_ok=True)
    for key, image in dict(facade=face, commerce=glass, lobby=lobby, skyline=sky).items():
        (OUT / f"{key}.color.dds").write_bytes(bc7.dds(np.asarray(image)))
    for key, steps in dict(facade=face_light, commerce=glass_light, skyline=sky_light).items():
        for suffix, image in zip(LATE, steps):
            image = image.resize((256, 256), Image.Resampling.LANCZOS)
            (OUT / f"{key}{suffix}.emissive.dds").write_bytes(bc7.dds(np.asarray(natural_glow(image))))

    materials = {}
    for suffix, colour, emission, roughness, intensity in (
        ("facade", "facade", "facade", .85, 115), ("shop", "commerce", "commerce", .68, 30),
        ("office", "commerce", "commerce", .41, 70), ("lobby", "lobby", None, .43, 0),
        ("sky", None, "skyline", .86, 145), ("skywin", "skyline", "skyline", .86, 145),
    ):
        name = "bne_fr_bld_" + suffix
        stage = dict(roughnessFactor=roughness, metallicFactor=0, vertColor=True)
        if colour:
            stage["baseColorMap"] = VFS + f"{colour}.color.dds"
        if emission:
            stage.update(emissiveMap=VFS + f"{emission}.emissive.dds", emissiveFactor=[0, 0, 0],
                         emissiveIntensity=intensity)
        materials[name] = dict(name=name, mapTo=name, **{"class": "Material"}, version=1.5,
                               persistentId=str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth/" + name)),
                               Stages=[stage], translucent=False)
    (OUT / "main.materials.json").write_text(json.dumps(materials, indent=2) + "\n")


if __name__ == "__main__":
    generate()

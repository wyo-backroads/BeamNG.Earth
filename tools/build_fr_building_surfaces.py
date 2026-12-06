"""Build original tileable materials for France's procedural buildings.

The images model familiar finishes such as lime render, ashlar, northern
brick, canal tile, slate and standing-seam zinc. They contain no source photos
or pixels from BeamNG's content. The existing mesh UVs and tints apply as usual.
"""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import uuid

import npyfirst  # noqa: F401  # NumPy's runtime settings must precede its import.
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
VFS = "/levels/beamng_earth/art/shapes/beamngEarth/fr_buildings_surfaces"
OUT = ROOT / "mod/beamng_earth" / VFS.lstrip("/")
SIZE = 256
Y, X = np.indices((SIZE, SIZE), dtype=np.float32) / SIZE
TAU = 2.0 * np.pi


def noise(rng, columns, rows):
    """Smooth value noise with periodic borders in both directions."""
    grid = rng.uniform(-1, 1, (rows, columns)).astype(np.float32)
    u, v = X * columns, Y * rows
    col, row = u.astype(np.int32), v.astype(np.int32)
    fu, fv = u - col, v - row
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    right, down = (col + 1) % columns, (row + 1) % rows
    a = grid[row, col] * (1 - fu) + grid[row, right] * fu
    b = grid[down, col] * (1 - fu) + grid[down, right] * fu
    return a * (1 - fv) + b * fv


def rgb(base, value):
    return np.asarray(base) + value[:, :, None]


def course(rng, columns, rows, variation=1.0, warp=0.0):
    """Staggered units, with distance to the joints and a stable shade per unit."""
    v = (Y * rows + warp * noise(rng, 5, rows)) % rows
    row = v.astype(np.int32)
    u = (X * columns + .5 * (row % 2) + warp * noise(rng, columns, 7)) % columns
    col = u.astype(np.int32)
    u, v = u - col, v - row
    distance = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    shade = rng.uniform(-variation, variation, (rows, columns))[row, col]
    return u, v, distance, shade


def masonry(rng, base, mortar, columns, rows, joint, variation, warp):
    _, _, distance, shade = course(rng, columns, rows, variation, warp)
    face = np.clip((distance - .4 * joint) / (1.2 * joint), 0, 1)
    grain = noise(rng, 37, 42) * 4 + noise(rng, 85, 85) * 5
    mottled = noise(rng, 13, 17) * 7
    wall = rgb(base, shade + grain + mottled)
    mix = face[:, :, None]
    return wall * mix + rgb(mortar, grain / 2) * (1 - mix), face * .17 + grain * .002


def rubble(rng):
    """Irregular moellons with mixed limestone shades and recessed joints."""
    cells = 8
    nearest = np.full(X.shape, np.inf)
    second = nearest.copy()
    tone = np.zeros(X.shape)
    centers = rng.uniform(.11, .89, (cells, cells, 2))
    stones = rng.uniform(-35, 28, (cells, cells))
    for row in range(cells):
        for col in range(cells):
            cx, cy = (centers[row, col] + (col, row)) / cells
            dx, dy = (X - cx + .5) % 1 - .5, (Y - cy + .5) % 1 - .5
            distance = dx ** 2 + dy ** 2
            closer = distance < nearest
            second = np.where(closer, nearest, np.minimum(second, distance))
            nearest = np.minimum(nearest, distance)
            tone[closer] = stones[row, col]
    gap = np.sqrt(second) - np.sqrt(nearest)
    face = np.clip((gap + noise(rng, 64, 64) * .009) * 75, 0, 1)
    grain = noise(rng, 30, 34) * 10 + noise(rng, 93, 93) * 5
    stone = rgb((182, 175, 157), tone + grain)
    return np.where((face > .25)[:, :, None], stone * (.68 + face[:, :, None] * .32),
                    rgb((122, 114, 101), grain)), face * .15 + grain * .002


def slate(rng, base, columns, rounded=False, cleft=1.0):
    u, v, _, shade = course(rng, columns, 16, variation=12, warp=.025)
    if rounded:
        # Fish-scale slate: each course covers the upper portion of the next.
        edge = .06 + .19 * np.abs(2 * u - 1) ** 3.2
        joint = np.minimum(v - edge, np.minimum(u, 1 - u) * .72)
    else:
        joint = np.minimum(v, np.minimum(u, 1 - u) * .94)
    ridge = np.clip(joint * 19, 0, 1)
    grain = noise(rng, 73, 48) * 6 + noise(rng, 22, 46) * 7
    face = ridge * 23 + 7 * (1 - v)
    return rgb(base, face - 20 + shade + grain * cleft), ridge * .12 + (1 - v) * .045 + grain * .002


def canal(rng):
    """Lap joints and the rounded rolls of southern French canal clay tiles."""
    u = (X * 4 + noise(rng, 4, 18) * .044) % 1
    v = (Y * 16 + noise(rng, 4, 16) * .071) % 1
    roll = np.clip(1 - ((u - .44) / .46) ** 2, 0, 1) ** .59
    lap = np.clip(v * 12, 0, 1)
    shade = rng.uniform(-19, 17, (16, 4))[(Y * 16).astype(np.int32), (X * 4).astype(np.int32)]
    sediment = 8 * noise(rng, 40, 34) + 7 * noise(rng, 61, 65)
    return rgb((168, 110, 78), roll * 38 + lap * 19 - 26 + shade + sediment), roll * .24 + lap * .09


def wood(rng, roof=False):
    if roof:
        _, v, joint, shade = course(rng, 12, 16, variation=15, warp=.022)
        edge = np.minimum(v * 13, 1) * 13
        seed = np.clip(joint * 18, 0, 1)
        grain = 8 * noise(rng, 92, 17) + 6 * noise(rng, 133, 26)
        return rgb((195, 184, 167), shade + grain + edge - 22 * (1 - seed)), seed * .11 + grain * .003
    # Sawn boards on alpine and agricultural façades, left neutral for painted or stained tints.
    u = (X * 12) % 1
    edge = np.clip(np.minimum(u, 1 - u) * 20, 0, 1)
    shade = rng.uniform(-16, 16, 12)[(X * 12).astype(np.int32)]
    grain = 11 * noise(rng, 110, 12) + 6 * noise(rng, 172, 23)
    return rgb((197, 193, 183), shade + grain - 47 * (1 - edge)), edge * .14 + grain * .002


def metal(rng, zinc=False):
    ribs = 10 if zinc else 15
    u = (X * ribs) % 1
    join = np.minimum(u, 1 - u)
    rib = np.maximum(0, 1 - join * (23 if zinc else 12))
    profile = .16 * rib + (0 if zinc else .065 * np.cos(TAU * u))
    mottled = noise(rng, 12, 16) * 6 + noise(rng, 56, 48) * 5
    f = .42 if zinc else .62
    base = (169, 172, 174) if zinc else (208, 206, 198)
    slope = .5 * (np.roll(profile, -1, axis=1) - np.roll(profile, 1, axis=1))
    return rgb(base, slope * 165 * f + mottled), profile + mottled * .002


def mineral(rng, base, detail, macro=1., pores=0):
    grit = noise(rng, 85, 97) * detail + noise(rng, 147, 133) * detail * .6
    mottled = (noise(rng, 8, 9) * 8 + noise(rng, 27, 30) * 7) * macro
    pits = np.maximum(0, noise(rng, 112, 116) - .60) * pores
    return rgb(base, grit + mottled - pits), (grit + .3 * mottled - pits) * .0035


def concrete(rng, panel=False):
    color, height = mineral(rng, (206, 203, 196) if panel else (190, 188, 180), 3, .8, 38)
    if panel:
        distance = np.minimum(np.abs(X - .5), np.abs(Y - .5))
        seam = np.clip(1 - distance * 135, 0, 1)
        return color - seam[:, :, None] * 15, height - seam * .045
    # Formwork bands and faint grain transfer on cast concrete.
    v = (Y * 8) % 1
    edges = np.clip(1 - np.minimum(v, 1 - v) * 19, 0, 1)
    board = noise(rng, 10, 124) * 5 - 7 * edges
    return color + board[:, :, None], height + board * .0025


def marble(rng):
    branch = noise(rng, 5, 6) * .55 + noise(rng, 16, 18) * .16
    vein = np.maximum(0, 1 - np.abs(np.sin(TAU * (X - Y + branch))) * 12)
    clouds = 5 * noise(rng, 6, 6) + 2 * noise(rng, 19, 21)
    return rgb((244, 240, 231), clouds - 10 * vein), clouds * .00035


def glasshouse(rng):
    u, v = (X * 7) % 1, (Y * 4) % 1
    stile = np.minimum(u, 1 - u)
    rail = np.minimum(v, 1 - v)
    grid = (stile < .034) | (rail < .025)
    edge = (stile < .065) | (rail < .045)
    patina = noise(rng, 39, 23) * 5 + noise(rng, 8, 11) * 8
    tone = patina + np.sin(TAU * v) * 7 - edge * 15
    return np.where(grid[:, :, None], rgb((180, 182, 173), patina), rgb((144, 157, 146), tone)), grid * .12


# Material name, roughness, metallicness, normal-map resolution, deterministic recipe.
SURFACES = (
    ("roof_flat", .92, 0, 128, lambda r: mineral(r, (132, 129, 123), 12, 1.3, 22)),
    ("roof_slate", .78, 0, SIZE, lambda r: slate(r, (105, 106, 110), 16)),
    ("roof_shingle", .84, 0, SIZE, lambda r: slate(r, (151, 143, 133), 12, cleft=1.35)),
    ("siding", .85, 0, SIZE, wood),
    ("stucco", .92, 0, 128, lambda r: mineral(r, (230, 223, 211), 5, 1.05, 15)),
    ("roof_metal", .44, .7, 128, lambda r: metal(r, zinc=True)),
    ("panel", .85, 0, 128, lambda r: concrete(r, panel=True)),
    ("metalwall", .60, .38, 128, metal),
    ("stone", .87, 0, SIZE, lambda r: masonry(r, (214, 205, 187), (169, 162, 150), 5, 10, .05, 17, .055)),
    ("marble", .48, 0, 128, marble),
    ("brick", .87, 0, SIZE, lambda r: masonry(r, (180, 120, 95), (169, 155, 137), 8, 20, .08, 20, .035)),
    ("glasshouse", .35, .06, 128, glasshouse),
    ("roof_tiles", .83, 0, SIZE, canal),
    ("roof_slate_round", .78, 0, SIZE, lambda r: slate(r, (110, 112, 117), 5, rounded=True)),
    ("roof_slate_dark", .78, 0, SIZE, lambda r: slate(r, (55, 57, 62), 16)),
    ("roof_wood", .86, 0, SIZE, lambda r: wood(r, roof=True)),
    ("stone_rubble", .91, 0, SIZE, rubble),
    ("cinder", .9, 0, 128, lambda r: masonry(r, (160, 158, 150), (135, 133, 125), 6, 12, .09, 10, .021)),
    ("concrete", .87, 0, 128, concrete),
)


def as_u8(image):
    return np.uint8(np.clip(np.rint(image), 0, 255))


def normal_map(height, size):
    if size != SIZE:
        height = np.asarray(Image.fromarray(height.astype(np.float32)).resize((size, size), Image.Resampling.BOX))
    dx = np.roll(height, 1, axis=1) - np.roll(height, -1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    normal = np.stack((dx * 5, dy * 5, np.ones_like(dx)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return as_u8(127.5 + normal * 127.5)


def material(key, roughness, metalness):
    name = "bne_fr_bld_" + key
    stage = {"baseColorMap": f"{VFS}/{key}.color.dds", "normalMap": f"{VFS}/{key}.normal.dds",
             "baseColorFactor": [1, 1, 1, 1], "roughnessFactor": roughness,
             "metallicFactor": metalness, "vertColor": True}
    data = {"name": name, "mapTo": name, "class": "Material", "version": 1.5,
            "persistentId": str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth/" + name)),
            "Stages": [stage], "translucent": False}
    if key == "concrete":
        data["groundType"] = "CONCRETE"
    return name, data


def build(out):
    sys.path.insert(0, str(ROOT / "server"))
    import earthfast

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    materials = {}
    with TemporaryDirectory(prefix="fr-building-surfaces-") as temp:
        stage = Path(temp)
        jobs = []
        for key, roughness, metalness, size, recipe in SURFACES:
            seed = uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth/fr-surface/" + key).int
            color, height = recipe(np.random.default_rng(seed))
            for suffix, fmt, pixels in (("color", "BC7_SRGB", as_u8(color)), ("normal", "BC5", normal_map(height, size))):
                src, dst = stage / f"{key}.{suffix}.png", stage / f"{key}.{suffix}.dds"
                Image.fromarray(pixels).save(src)
                jobs.append((str(src), str(dst), fmt, suffix, ""))
            name, data = material(key, roughness, metalness)
            materials[name] = data
        errors = earthfast.texture_dds_files(jobs, 4)
        for (_, dest, _, _, _), error in zip(jobs, errors):
            if error:
                raise RuntimeError(f"{Path(dest).name}: {error}")
        for _, dest, _, _, _ in jobs:
            src = Path(dest)
            (out / src.name).write_bytes(src.read_bytes())
    (out / "main.materials.json").write_text(json.dumps(materials, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUT, type=Path)
    build(parser.parse_args().output)

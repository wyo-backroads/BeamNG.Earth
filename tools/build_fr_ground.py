"""Build the original French terrain textures and their level palette."""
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
import sys
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import frsurfaces  # noqa: E402

SIZE = 512


def noise(rng, cells_x, cells_y=None):
    """Tileable smooth grain sampled from a periodic random lattice."""
    cells_y = cells_y or cells_x
    values = rng.standard_normal((cells_y, cells_x))
    x = np.arange(SIZE) * cells_x / SIZE
    y = np.arange(SIZE) * cells_y / SIZE
    i, j = x.astype(int), y.astype(int)
    u, v = x % 1, y[:, None] % 1
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    a = values[j[:, None], i] * (1 - u) + values[j[:, None], (i + 1) % cells_x] * u
    b = values[(j[:, None] + 1) % cells_y, i] * (1 - u) + values[(j[:, None] + 1) % cells_y, (i + 1) % cells_x] * u
    return a * (1 - v) + b * v


def paving(rng, kind):
    nx, ny = {"setts": (16, 16), "brick": (9, 18), "pavers": (5, 8)}[kind]
    y, x = np.indices((SIZE, SIZE), dtype=float)
    y *= ny / SIZE
    x = x * nx / SIZE + (y.astype(int) % 2) / 2
    warp = .07 if kind == "setts" else .025
    x += warp * noise(rng, nx, ny)
    y += warp * noise(rng, nx, ny)
    u, v = x % 1, y % 1
    edge = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    if kind == "setts":
        edge -= .19 * np.clip((abs(u - .5) + abs(v - .5) - .72) / .28, 0, 1)
    bevel = np.clip((edge - .025) / .11, 0, 1)
    cell = rng.uniform(-.22, .22, (ny, nx))[np.floor(y).astype(int) % ny, np.floor(x).astype(int) % nx]
    height = bevel * (.75 + cell) + .05 * noise(rng, 130)
    return height, height * .7 + cell + .07 * noise(rng, 68)


# These seams, grains and relief profiles are shared at the metre scale. The aerial base provides site color.
GRAIN = {
    "asphalt": ((160, 160, .63), (87, 87, .24), (22, 22, .07), (5, 6, .06)),
    "meadow": ((104, 168, .32), (42, 56, .28), (17, 25, .32), (7, 7, .08)),
    "chalk": ((136, 120, .42), (64, 67, .22), (22, 16, .22), (8, 7, .14)),
    "gravel": ((96, 82, .14), (52, 44, .31), (27, 26, .45), (8, 7, .1)),
    "limestone": ((95, 85, .16), (31, 23, .2), (14, 24, .31), (5, 10, .33)),
    "snow": ((170, 160, .35), (85, 85, .25), (32, 28, .21), (9, 10, .19)),
    "mud": ((120, 92, .11), (47, 24, .25), (20, 9, .4), (8, 6, .24)),
    "loam": ((91, 84, .36), (36, 38, .28), (18, 15, .21), (7, 6, .15)),
    "litter": ((80, 105, .26), (30, 38, .5), (18, 13, .15), (7, 7, .09)),
    "dry_grass": ((106, 160, .22), (52, 78, .2), (22, 34, .39), (7, 8, .19)),
    "sand": ((184, 172, .36), (97, 108, .28), (33, 42, .2), (6, 13, .16)),
    "asphalt_macro": ((17, 17, .43), (8, 8, .31), (4, 4, .26)),
    "meadow_macro": ((18, 17, .19), (9, 11, .35), (5, 6, .46)),
    "soil_macro": ((22, 14, .19), (12, 5, .33), (6, 3, .48)),
    "rock_macro": ((10, 18, .18), (5, 11, .38), (5, 5, .44)),
    "snow_macro": ((15, 11, .19), (6, 9, .34), (3, 6, .47)),
}
CONTRAST = {"asphalt": 7, "asphalt_macro": 8, "snow": 8, "sand": 10, "mud": 15, "limestone": 23, "setts": 28,
            "pavers": 23, "brick": 25, "litter": 23}
ASPHALT_NORMAL = {"asphalt": .18, "asphalt_macro": .5}


def relief(rng, kind):
    if kind not in GRAIN:
        return paving(rng, kind)
    raw = sum(weight * noise(rng, x, y) for x, y, weight in GRAIN[kind])
    if kind in {"gravel", "limestone", "litter"}:
        raw = np.tanh(raw * 1.5) + .35 * np.maximum(raw, 0)
    return raw, raw + .09 * noise(rng, 67)


def save(out, data):
    # Every terrain map must fit the engine's 1024-pixel detail slot. Store the 512 sampled texels twice along each
    # axis to keep the shipped PNGs compact. Terrain repeats span metres so this remains sub-centimetre grain.
    Image.fromarray(data).resize((1024, 1024), Image.Resampling.NEAREST).save(out, optimize=True)


def road_mask(kind):
    rng = np.random.default_rng(88041)
    y, x = np.indices((SIZE, SIZE), dtype=float) / (SIZE - 1)
    fine = noise(rng, 36)
    soft = noise(rng, 8, 5)
    if kind == "edge":
        band = np.clip((x - .13 + .08 * soft) / .80, 0, 1)
        return band ** 1.7 * (.82 + fine * .07)
    if kind == "tread":
        return .6 * np.exp(-((x - .5 + .018 * soft) / .25) ** 4) * (.65 + .16 * fine)
    if kind == "variation":
        return np.clip(.14 + .10 * soft, 0, .26) * np.sin(np.pi * x) ** 2
    if kind == "seam":
        return .82 * np.exp(-((x - .5 + .038 * soft) / .068) ** 2)
    if kind == "cracks":
        cells = .6 * soft + .4 * noise(rng, 18)
        return .45 * np.exp(-(cells / .045) ** 2) * np.sin(np.pi * x) ** 2
    radius = np.sqrt((2 * x - 1) ** 2 + (2 * y - 1) ** 2)
    edge = np.clip((.87 + .12 * soft - radius) * 6, 0, 1)
    if kind == "pothole":
        return .87 * edge * np.clip(.87 + fine * .2, 0, 1)
    if kind == "stain":
        return .52 * edge * np.clip(.72 - .52 * radius + soft * .22, 0, 1)
    if kind == "leaves":
        return .62 * edge * np.clip(fine - .19, 0, 1)
    return .78 * edge


def build_markings(out):
    # A low-contrast mineral grain for the white thermoplastic and temporary yellow paint alike.
    rng = np.random.default_rng(67818)
    grain = 244 + 4 * noise(rng, 135) + 3 * noise(rng, 39)
    rgb = np.repeat(np.rint(grain).clip(0, 255).astype(np.uint8)[..., None], 3, axis=2)
    Image.fromarray(rgb).save(out / "marking_b.png", optimize=True)
    y = (np.arange(SIZE) + .5) / SIZE
    dash = (y < .25).astype(np.uint8) * 255  # the stock ribbon's 3 m paint length in its 12 m repeat
    zebra = ((y * 4) % 1 < .5 / 1.2).astype(np.uint8) * 255  # four 0.5 m strips in each 4.8 m crosswalk repeat
    for name, opacity in (("long_dash", dash), ("zebra", zebra)):
        Image.fromarray(np.tile(opacity[:, None], (1, 8))).save(out / f"{name}_o.png", optimize=True)

    # The road quad projects a 3 × 4 m cell. Use independent long, narrow stems and broad directional heads.
    atlas = Image.new("L", (1024, 1024))
    draw = ImageDraw.Draw(atlas)
    straight = [(111, 224), (111, 88), (84, 88), (128, 28), (172, 88), (145, 88), (145, 224)]
    left = [(150, 224), (150, 118), (142, 104), (124, 96), (89, 96), (89, 121), (39, 78), (89, 35),
            (89, 61), (124, 61), (151, 67), (171, 83), (181, 112), (181, 224)]
    for i, poly in enumerate((left, [(256 - x, y) for x, y in left], straight)):
        draw.polygon([(x + i * 256, y) for x, y in poly], fill=255)
    atlas.resize((512, 512), Image.Resampling.LANCZOS).save(out / "arrows_o.png", optimize=True)


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    kinds = sorted({kind for layer in frsurfaces.GROUND.values() for kind in layer if kind})
    for i, kind in enumerate(kinds):
        height, tone = relief(np.random.default_rng(632971 + i), kind)
        tone = (tone - tone.mean()) / tone.std()
        colour = np.rint(127.5 + CONTRAST.get(kind, 15) * tone).clip(0, 255).astype(np.uint8)
        if kind in {"chalk", "loam", "dry_grass", "brick", "meadow", "litter"}:
            # A little warm or green relief in the close grain, equal channel means for the adjoining photo.
            tints = (1.04, .98, .86) if kind in {"chalk", "loam", "dry_grass", "brick"} else (.91, 1.08, .86)
            colour = np.rint(127.5 + (colour.astype(float)[..., None] - 127.5) * tints).clip(0, 255).astype(np.uint8)
        else:
            colour = np.repeat(colour[..., None], 3, axis=2)
        scale = 3.0 if kind.endswith("_macro") else 1.2 if kind in {"setts", "pavers", "brick"} else .65
        scale = ASPHALT_NORMAL.get(kind, scale)
        dx = (np.roll(height, 1, 1) - np.roll(height, -1, 1)) * scale
        dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * scale
        normal = np.stack((dx, dy, np.ones_like(dx)), axis=-1)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        save(out / (kind + "_b.png"), colour)
        save(out / (kind + "_nm.png"), np.rint((normal + 1) * 127.5).astype(np.uint8))
    Image.new("L", (1024, 1024), 128).save(out / "neutral.png", optimize=True)
    for mask in sorted(set(frsurfaces.ROAD_MASK.values())):
        alpha = np.rint(255 * road_mask(mask)).clip(0, 255).astype(np.uint8)
        Image.fromarray(alpha).resize((256, 256), Image.Resampling.BOX).save(out / f"{mask}_o.png", optimize=True)
    build_markings(out)
    (out / "palette.json").write_text(json.dumps(frsurfaces.palette(), indent=2) + "\n", encoding="utf-8")


def build_roads(out):
    original = {}
    for path in ("dirtroad", "tunnel", "roadwear"):
        original.update(json.loads((out / f"{path}.materials.json").read_text(encoding="utf-8")))
    base = "/levels/beamng_earth/art/shapes/beamngEarth/fr_buildings_surfaces/"
    materials = {}
    for source, (kind, colour) in frsurfaces.ROAD.items():
        name = frsurfaces.road_material(source)
        template = original.get(source, {
            "class": "Material", "version": 1.5, "Stages": [{}],
            "translucent": False, "castShadows": False,
            "groundType": {"setts": "COBBLESTONE", "loam": "DIRT", "pavers": "COBBLESTONE"}.get(kind, "ASPHALT"),
        })
        stage = {k: v for k, v in template["Stages"][0].items()
                 if not (k.endswith("Map") and k not in {"opacityMap", "opacityDetailMap"})}
        if kind == "asphalt" and source in frsurfaces.ROAD_MASK:
            # Keep the tint of a half-grey sRGB source in linear space. The wear mask supplies the variation on top
            # of the road below, whose aggregate runs at the road's metric UVs.
            colour = tuple(round(c * .214, 4) for c in colour)
        elif source == frsurfaces.MILLAU_ASPHALT:
            stage["baseColorMap"] = f"{frsurfaces.DIR}asphalt_b.dds"
        elif source in frsurfaces.WALK_CONCRETE:
            stage.update(baseColorMap="/levels/beamng_earth/art/shapes/beamngEarth/eu_surfaces/concrete.color.dds",
                         useAnisotropic=True)
        elif kind == "concrete":
            stage.update(baseColorMap=base + "concrete.color.dds", normalMap=base + "concrete.normal.dds")
        else:
            stage.update(baseColorMap=f"{frsurfaces.DIR}{kind}_b.dds", normalMap=f"{frsurfaces.DIR}{kind}_nm.dds")
        if source in frsurfaces.ASPHALT_PLANAR:
            stage["useAnisotropic"] = True
        if source in frsurfaces.ROAD_MASK:
            stage["opacityMap"] = f"{frsurfaces.DIR}{frsurfaces.ROAD_MASK[source]}_o.dds"
            template = {**template, "translucent": True, "translucentZWrite": False, "translucentRecvShadows": True,
                        "castShadows": False}
        if source == "bne_deck_concrete":
            template = {**template, "castShadows": False}
        alpha = stage.get("baseColorFactor", [1, 1, 1, 1])[-1]
        stage.update(baseColorFactor=[*colour, alpha], roughnessFactor=.94 if source == frsurfaces.MILLAU_ASPHALT else .90)
        materials[name] = {**template, "name": name, "mapTo": name, "Stages": [stage, {}, {}, {}],
                           "persistentId": str(uuid.uuid5(uuid.NAMESPACE_URL, name))}
    for source, (kind, colour) in frsurfaces.MARKINGS.items():
        name = frsurfaces.road_material(source)
        stage = {"baseColorMap": f"{frsurfaces.DIR}marking_b.dds", "baseColorFactor": [*colour, 1.],
                 "metallicFactor": 0, "roughnessFactor": .87}
        if kind != "paint":
            stage["opacityMap"] = f"{frsurfaces.DIR}{kind}_o.dds"
        materials[name] = {"name": name, "mapTo": name, "class": "Material", "version": 1.5,
                           "Stages": [stage], "persistentId": str(uuid.uuid5(uuid.NAMESPACE_URL, name)),
                           "castShadows": False, "translucent": kind != "paint", "translucentZWrite": False,
                           "translucentRecvShadows": True}
    (out / "fr_road_surfaces.materials.json").write_text(json.dumps(materials, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build(ROOT / "mod" / "beamng_earth" / frsurfaces.DIR.lstrip("/"))
    build_roads(ROOT / "mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth")

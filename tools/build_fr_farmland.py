"""Make the tileable colour and normal maps for French plowed soil."""

from pathlib import Path

import npyfirst  # noqa: F401
import numpy as np
from PIL import Image


SIZE = 1024
REPEAT_M = 8.0
FURROWS = 16
OUT = Path(__file__).resolve().parents[1] / "mod/beamng_earth/levels/beamng_earth/art/terrains"


def periodic_noise(rng, cols, rows):
    """Smooth random grid with wrapping at each edge."""
    points = rng.uniform(-1, 1, (rows, cols)).astype(np.float32)
    x = np.arange(SIZE, dtype=np.float32) * (cols / SIZE)
    y = np.arange(SIZE, dtype=np.float32) * (rows / SIZE)
    ix, iy = x.astype(int), y.astype(int)
    u, v = x - ix, y - iy
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    xs = points[:, ix] * (1 - u) + points[:, (ix + 1) % cols] * u
    return (xs[iy] * (1 - v[:, None]) + xs[(iy + 1) % rows] * v[:, None]).astype(np.float32)


def textures():
    rng = np.random.default_rng(607)
    grain = periodic_noise(rng, 164, 185)
    clods = periodic_noise(rng, 55, 71)
    patches = periodic_noise(rng, 11, 9)
    row_wander = periodic_noise(rng, 5, 5)
    row_height = periodic_noise(rng, 22, 14)
    wear = periodic_noise(rng, 6, 9)

    # A rounded crest and a narrower trough. Break up the crest height where clods and flattened soil cover it.
    across = np.arange(SIZE, dtype=np.float32)[None, :] / SIZE
    phase = (across * FURROWS + .31 * row_wander) * (2 * np.pi)
    crest = .76 * np.sin(phase) + .24 * np.cos(2 * phase)
    tilled = np.clip(.56 + .48 * wear + .28 * row_height, .12, 1)
    height_m = .046 * tilled * crest + .009 * clods + .0015 * grain

    metres_per_pixel = REPEAT_M / SIZE
    dx = (np.roll(height_m, -1, axis=1) - np.roll(height_m, 1, axis=1)) / (2 * metres_per_pixel)
    dy = (np.roll(height_m, -1, axis=0) - np.roll(height_m, 1, axis=0)) / (2 * metres_per_pixel)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)

    # Keep the field's photographed colour and add soil contrast at the ridges.
    grain_colour = 15 * tilled * crest + 13 * clods + 9 * grain + 9 * patches
    grain_colour -= grain_colour.mean()
    colour = 128 + grain_colour
    return (
        Image.fromarray(np.rint(colour).astype(np.uint8), "L").convert("RGB"),
        Image.fromarray(np.rint((normal * .5 + .5) * 255).astype(np.uint8), "RGB"),
    )


if __name__ == "__main__":
    for image, suffix in zip(textures(), ("b", "nm")):
        image.save(OUT / f"bngEarth_fr_plowed_{suffix}.png", optimize=True)

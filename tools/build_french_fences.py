"""Build the mapped French boundary panels with the project's COLLADA exporter."""

import io
import json
import random
from pathlib import Path
import sys
import uuid

try:        # (first: numpy's AVX-512 kernels held back before anything imports numpy, tools/npyfirst.py)
    import npyfirst  # noqa: E402,F401
except ImportError:     # (loaded by its path into another process, a test: that process's entry point guards)
    pass
import numpy as np
from PIL import Image, ImageDraw

from build_rail_crossing_props import Mesh, write_dae

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import fast  # noqa: E402
from fences import (FR_HEIGHTS, FR_WALL_HALF_M, FR_WALL_JOIN_M, FR_WALL_OPAQUE_H, FR_WALL_SINK_M,
                    G_FR_WALL, PANEL_M, WALL_ALONG, WALL_H)  # noqa: E402

VFS = "/levels/beamng_earth/art/shapes/beamngEarth"
OUT = ROOT / "mod/beamng_earth" / VFS.lstrip("/") / "fr_fences"
CATALOG = ROOT / "mod/beamng_earth/lua/ge/extensions/beamngEarth/frFenceAssets.lua"
HALF = PANEL_M / 2
COLOURS = {
    "limestone": ((1.02, .98, .90), "stone", 0.),
    "dark_stone": ((.62, .61, .59), "stone", 0.),
    "brick": ((.76, .43, .34), "brick", 0.),
    "render": ((.67, .63, .55), "stucco", 0.),
    "iron": ((.15, .19, .16), None, .45),
    "zinc": ((.47, .50, .48), None, .55),
    "anthracite": ((.18, .20, .21), None, .35),
    "wood": ((.67, .51, .42), "wood", 0.),
    "white": ((.85, .85, .81), None, 0.),
    "acoustic_concrete": ((.51, .52, .50), None, 0.),
    "acoustic_steel": ((.29, .36, .35), None, .48),
    "acoustic_glazing": ((.42, .67, .70), None, 0.),
}


# Repeatable, one-metre materials for the measured sections. Compact alpha
# masks preserve the openings without individual wires, links or pickets.
PATTERNS = {
    "wire": (117, 125, 122),
    "chain": (97, 108, 108),
    "mesh": (58, 84, 72),
    "pickets": (153, 113, 79),
    "rails": (69, 77, 79),
    "slats": (210, 204, 194),
    "ironwork": (52, 60, 56),
}
LEAVES = ("hedge", "thicket")


def foliage(name):
    # Small overlapping sprays over larger patches of light and shade. Wrap
    # the tips of each spray to the opposite edge for continuous strips.
    randomizer = random.Random(604 if name == "hedge" else 281)
    img = Image.new("RGB", (256, 256), (32, 52, 18))
    brush = ImageDraw.Draw(img)
    for scale, count in ((3, 340), (1, 720)):
        for _ in range(count):
            x = randomizer.randrange(256)
            y = randomizer.randrange(256)
            tone = randomizer.randrange(28, 87)
            for _ in range(6):
                cx = (x + scale * randomizer.randint(-8, 8)) % 256
                cy = (y + scale * randomizer.randint(-8, 8)) % 256
                r = scale * randomizer.randint(3, 6)
                q = randomizer.randint(-r, r)
                value = tone + randomizer.randrange(-12, 20)
                colour = (value, value + (27 if name == "hedge" else 18), max(9, value - 22))
                for ix in (0, -256 if cx > 128 else 256):
                    for iy in (0, -256 if cy > 128 else 256):
                        a, b = cx + ix, cy + iy
                        if not (-r <= a <= 255+r and -r <= b <= 255+r):
                            continue
                        shape = [(a-q, b-r), (a+r, b-r//2), (a+q, b+r), (a-r, b+r//2)]
                        brush.polygon(shape, fill=colour)
                        brush.line(shape[:2], fill=tuple(c + 16 for c in colour))
    return img


def pattern(name):
    colour = PATTERNS[name]
    img = Image.new("RGBA", (256, 256), (*colour, 0))
    draw = ImageDraw.Draw(img)
    if name == "wire":
        for y in range(32, 256, 64):
            draw.line([(0, y), (255, y)], fill=colour, width=3)
    elif name == "rails":
        for y in range(24, 256, 64):
            draw.line([(0, y), (255, y)], fill=colour, width=25)
            draw.line([(0, y - 11), (255, y - 11)], fill=(113, 121, 124), width=2)
    elif name == "chain":
        for x in range(-256, 513, 32):
            for dx in (-256, 256):
                draw.line([(x, 0), (x + dx, 256)], fill=colour, width=2)
    elif name == "mesh":
        for x in range(0, 256, 16):
            draw.line([(x, 0), (x, 255)], fill=colour, width=2)
        for y in range(0, 256, 64):
            draw.line([(0, y), (255, y)], fill=colour, width=2)
    else:
        width = {"ironwork": 6, "slats": 30, "pickets": 23}[name]
        for x in range(0, 256, 32):
            draw.rectangle([x, 0, x + width - 1, 255], fill=colour)
            draw.line([(x, 0), (x, 255)], fill=tuple(c+18 for c in colour), width=2)
        for y in range(32, 256, 128):
            draw.line([(0, y), (255, y)], fill=colour, width=9)
    return img


def textures(materials):
    for key in (*PATTERNS, *LEAVES):
        leaf = key in LEAVES
        image = foliage(key) if leaf else pattern(key)
        source = io.BytesIO()
        image.save(source, format="WEBP", lossless=True, quality=100, exact=True)
        # Same BC7 encoder and linear-light mips as the mod's texture builder.
        def write(role, fmt, derive=""):
            fname = f"{key}.{role}.dds"
            (OUT / fname).write_bytes(fast._ef.texture_dds(source.getvalue(), fmt, role, derive, 1))
            return f"{VFS}/fr_fences/{fname}"

        mat = material(key)
        stage = {"baseColorMap": write("color", "BC7_SRGB"), "roughnessFactor": .81, "metallicFactor": 0.}
        materials[mat] = {"name": mat, "mapTo": mat, "class": "Material", "version": 1.5, "Stages": [stage],
                          "persistentId": str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth:" + mat))}
        if leaf:
            stage["normalMap"] = write("normal", "BC5", "normal_box:2.1")
        else:
            materials[mat].update(alphaTest=True, alphaRef=95, translucent=False)


def clipped_hedge(far):
    mesh = Mesh()
    h = FR_HEIGHTS["trim"]
    yz = [(-.28, -.05), (.28, -.05), (.32, h), (-.32, h)] if far else [
        (-.28, -.05), (.28, -.05), (.32, h-.18), (.23, h), (-.23, h), (-.32, h-.18)]
    for (y, z), (v, w) in zip(yz, yz[1:] + yz[:1]):
        points = [(-HALF, y, z), (-HALF, v, w), (HALF, v, w), (HALF, y, z)]
        mesh.face(material("hedge"), points, [(x, j if abs(w-z) < .1 else k) for x, j, k in points])
    for x, section in ((HALF, yz), (-HALF, yz[::-1])):
        mesh.face(material("hedge"), [(x, y, z) for y, z in section], section)
    return mesh


def material(name):
    return "bne_fr_fence_mat_" + name


def box(mesh, name, x, y, z, dx, dy, dz, axes=None):
    start = len(mesh.p)
    mesh.box(material(name), (x, y, z), (dx, dy, dz), axes)
    if COLOURS[name][1]:
        # Project in the plane of each face to keep the masonry courses level.
        for i in range(start, len(mesh.p), 4):
            axis = int(np.argmax(np.abs(mesh.n[i])))
            uv_axes = [(1, 2), (0, 2), (0, 1)][axis]
            mesh.uv[i:i + 4] = [tuple(p[list(uv_axes)]) for p in mesh.p[i:i + 4]]


def rail(mesh, name, a, b, radius):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    centre = (a + b) / 2
    length = float(np.linalg.norm(b - a))
    axis = (b - a) / length
    across = np.array([0., 1., 0.])
    normal = np.cross(axis, across)
    box(mesh, name, *centre, length / 2, radius, radius, (axis, across, normal))


def panel(style, far=False):
    if style == "trim":
        return clipped_hedge(far)
    mesh = Mesh()
    h = FR_HEIGHTS[style]
    if style in {"limestone", "dark_stone"}:
        box(mesh, style, 0., 0., h / 2 - .035, HALF, .135, h / 2 - .015)
        box(mesh, style, 0., 0., h - .027, HALF, .16, .027)
        return mesh
    base = .44 if style == "brick" else .30 if style in {"iron", "mesh", "rails", "slats"} else .18
    masonry = "brick" if style == "brick" else "render"
    box(mesh, masonry, 0., 0., base / 2 - .025, HALF, .11, base / 2 + .025)
    box(mesh, masonry, 0., 0., base - .015, HALF, .135, .025)
    for x in (-HALF + .06, HALF - .06):
        box(mesh, masonry, x, 0., (h - .06) / 2 - .03, .075, .14, h / 2)
        box(mesh, "limestone", x, 0., h - .034, .092, .16, .034)
    width = HALF - .115
    if style in {"brick", "rails"}:
        fill = "wood" if style == "brick" else "anthracite"
        for z in np.linspace(base + .14, h - .13, 2 if style == "brick" else 4):
            box(mesh, fill, 0., 0., z, width, .025, .041 if style == "brick" else .053)
    elif style in {"wood", "slats", "iron"}:
        fill = {"wood": "wood", "slats": "white", "iron": "iron"}[style]
        for z in (base + .12, h - .19):
            box(mesh, fill, 0., .026, z, width, .024, .023)
        count = 12 if far else 18 if style == "slats" else 13
        for x in np.linspace(-width + .055, width - .055, count):
            top = h - .065 - (.08 * (1 - abs(x) / width) if style == "wood" else 0.)
            bar_width = .023 if style == "iron" else .043 if style == "slats" else .056
            box(mesh, fill, x, -.015, (base + top) / 2, bar_width, .022, (top - base) / 2)
            if style == "iron" and not far:
                rail(mesh, fill, (x - .034, -.015, base + .20), (x + .034, -.015, base + .29), .009)
    else:
        for z in (base + .025, h - .09):
            box(mesh, "zinc", 0., 0., z, width, .022, .022)
        height = h - base - .115
        step = .24 if far else .14
        for side in (-1., 1.):
            for start in np.arange(-width - height, width, step):
                lo, hi = max(start, -width), min(start + height, width)
                if hi - lo > .045:
                    rail(mesh, "zinc", (side * lo, .0, base + lo - start),
                         (side * hi, .0, base + hi - start), .010 if far else .006)
    return mesh


def acoustic_panel(far=False):
    """A stepped four-metre glass bay above a grounded concrete plinth."""
    mesh = Mesh()
    base = FR_WALL_OPAQUE_H - .06
    half = WALL_ALONG + FR_WALL_JOIN_M
    box(mesh, "acoustic_concrete", 0., 0., (base-FR_WALL_SINK_M)/2,
        .12, half, (base+FR_WALL_SINK_M)/2)
    for y in (-WALL_ALONG+.030, WALL_ALONG-.030):
        box(mesh, "acoustic_steel", 0., y, (base+WALL_H)/2, .096, .046, (WALL_H-base)/2)
        if not far:
            box(mesh, "acoustic_steel", 0., y, base+.014, .113, .073, .014)
    for z, h in ((FR_WALL_OPAQUE_H-.034, .034), (WALL_H-.026, .026)):
        box(mesh, "acoustic_steel", 0., 0., z, .064, half, h)
    # One double-sided sheet gives a clear view through it without blending two skins.
    low, high = base + .012, WALL_H - .020
    mesh.face(material("acoustic_glazing"), [(0., -WALL_ALONG, low), (0., WALL_ALONG, low),
                                          (0., WALL_ALONG, high), (0., -WALL_ALONG, high)])
    return mesh


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    materials = {}
    for key, (colour, texture, metallic) in COLOURS.items():
        name = material(key)
        stage = {"baseColorFactor": [*colour, 1.], "roughnessFactor": .66 if metallic else .88,
                 "metallicFactor": metallic}
        if texture:
            stage["baseColorMap"] = f"{VFS}/fr_houses/{texture}.color.dds"
            stage["normalMap"] = f"{VFS}/fr_houses/{texture}.normal.dds"
        materials[name] = {"name": name, "mapTo": name, "class": "Material", "version": 1.5, "Stages": [stage],
                           "persistentId": str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth:" + name))}
        if key == "acoustic_glazing":
            stage.update(opacityFactor=.18, roughnessFactor=.18)
            materials[name].update(doubleSided=True, translucent=True, translucentBlendOp="LerpAlpha",
                                   translucentZWrite=False, castShadows=False, alphaTest=False)
    textures(materials)
    (OUT / "main.materials.json").write_text(json.dumps(materials, indent=2) + "\n", encoding="utf-8")
    lua = ["-- Generated by tools/build_french_fences.py", "return {"]
    for style, height in FR_HEIGHTS.items():
        group = f"fr_fence_{style}"
        name = "bne_" + group
        collision = Mesh()
        if style != "trim":
            box(collision, "render", 0., 0., height / 2, HALF, .10, height / 2)
        write_dae(OUT / f"{name}.dae", name, [(48, panel(style)), (2, panel(style, True))], collision)
        lua.append(f"  {group} = {{ '{VFS}/fr_fences/{name}', {height:g} }},")
    name = "bne_" + G_FR_WALL
    collision = Mesh()
    box(collision, "acoustic_concrete", 0., 0., (WALL_H-FR_WALL_SINK_M)/2,
        FR_WALL_HALF_M, WALL_ALONG+FR_WALL_JOIN_M, (WALL_H+FR_WALL_SINK_M)/2)
    write_dae(OUT / f"{name}.dae", name, [(96, acoustic_panel()), (2, acoustic_panel(True))], collision)
    lua.append(f"  {G_FR_WALL} = {{ '{VFS}/fr_fences/{name}', {WALL_H:g} }},")
    CATALOG.write_text("\n".join([*lua, "}", ""]), encoding="utf-8")


if __name__ == "__main__":
    build()

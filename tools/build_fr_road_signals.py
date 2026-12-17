"""Build original French roadside and overhead signal models and their shared lens palette."""

try:
    import npyfirst  # noqa: F401  (apply the server's numerical guard before NumPy)
except ModuleNotFoundError as exc:
    if exc.name != "npyfirst":
        raise
    if __package__:
        from . import npyfirst  # noqa: F401
    elif __name__ == "__main__":
        raise

import io
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image

from build_rail_crossing_props import Mesh, write_dae

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import modtextures  # noqa: E402


ASSET_DIR = 'levels/beamng_earth/art/shapes/beamngEarth/fr_signals'
OUT = ROOT / 'mod/beamng_earth' / ASSET_DIR
MAST = 'bne_fr_signal_mast'
POST = 'bne_fr_signal_post_finish'
HEAD = 'bne_fr_signal_head'
DARK = 'bne_fr_signal_dark'
ACTIVE = 'bne_fr_signal_active'
MOUNT_TOP = 3.72
CURVE_TOP = 7.35
COLORS = ((255, 35, 10), (255, 145, 12), (13, 221, 104))


def arm(mesh, count):
    """A swept tube rising out of the kerb mast and bending over the approach."""
    segments = 8 if count > 5 else 4
    path = [(0., 5.0, 0.)]
    for i in range(1, segments + 1):
        theta = math.pi * i / (2 * segments)
        path.append((-2.16 + 2.16 * math.cos(theta), 5.0 + 2.16 * math.sin(theta), theta))
    path.append((-4.1, 7.16, math.pi / 2))
    rings = []
    for x, z, theta in path:
        radii = .13 if theta == 0 else .105
        angles = [i * 2. * math.pi / count for i in range(count)]
        rings.append([(x + radii * math.cos(a) * math.cos(theta), radii * math.sin(a),
                       z + radii * math.cos(a) * math.sin(theta)) for a in angles])
    for bottom, top in zip(rings[:-1], rings[1:]):
        for i in range(count):
            j = (i + 1) % count
            mesh.face(MAST, [bottom[i], bottom[j], top[j], top[i]])
    mesh.face(MAST, rings[-1])


def lights(mesh, x, z, scale, active, detail):
    """Build one signal head facing -Y with the same three material slots for every copy."""
    y = -.19 * scale
    mesh.box(HEAD, (x, y, z), (.205 * scale, .105 * scale, .49 * scale))
    for channel, dz in enumerate((.302, 0., -.302)):
        lens_z = z + dz * scale
        r = .122 * scale
        face_y = y - .11 * scale
        mesh.disc_y(DARK, x, face_y, lens_z, r)
        angles = [2 * math.pi * i / mesh.segs for i in range(mesh.segs)]
        if active:
            points = [(x + r * math.cos(a), face_y - .002, lens_z + r * math.sin(a)) for a in angles]
            # Each lens stays inside one region of both atlases, even with bilinear sampling.
            uv = [((channel + .5 + .36 * math.cos(a)) / 4, .5 + .36 * math.sin(a)) for a in angles]
            mesh.face(ACTIVE, points, uv)
        if detail:
            hood = np.linspace(-.20, math.pi + .20, mesh.segs // 2 + 1)
            back = [(x + .145 * scale * math.cos(a), face_y + .005,
                     lens_z + .145 * scale * math.sin(a)) for a in hood]
            front = [(px, py - scale * (.115 + .10 * max(0., math.sin(a))), pz)
                     for (px, py, pz), a in zip(back, hood)]
            for i in range(len(hood) - 1):
                mesh.face(HEAD, [back[i], back[i + 1], front[i + 1], front[i]])
                mesh.face(HEAD, [front[i], front[i + 1], back[i + 1], back[i]])


def body(style, active, detail):
    mesh = Mesh(10 if detail else 6)
    is_curve = style == 'curve'
    mast = MAST if is_curve else POST
    mesh.cylinder(mast, 0., 0., -.025, 5.0 if is_curve else MOUNT_TOP, .13 if is_curve else .075)
    if detail:
        mesh.cylinder(mast, 0., 0., -.025, .12, .17 if is_curve else .093)
        mesh.box(HEAD, (0., -.068, .52), (.051, .015, .135))
    lights(mesh, 0., 3.20, 1., active, detail)
    if is_curve:
        arm(mesh, mesh.segs)
        mesh.box(MAST, (-4.04, 0., 7.01), (.10, .055, .21))
        lights(mesh, -4.04, 6.83, 1.04, active, detail)
    elif style == 'post':
        lights(mesh, 0., 1.43, .49, active, detail)
    return mesh


def write_materials():
    def mat(name, stage, **options):
        return dict(name=name, mapTo=name, **{'class': 'Material'}, version=1.5,
                    Stages=[stage, {}, {}, {}], **options)

    lens_map = '/' + ASSET_DIR + '/lens.color.dds'
    materials = {
        MAST: mat(MAST, {'baseColorFactor': [.105, .12, .13, 1.], 'roughnessFactor': .48, 'metallicFactor': .45}),
        POST: mat(POST, {'baseColorFactor': [.52, .55, .56, 1.], 'roughnessFactor': .45, 'metallicFactor': .45}),
        HEAD: mat(HEAD, {'baseColorFactor': [.038, .044, .048, 1.], 'roughnessFactor': .55, 'metallicFactor': .2}),
        DARK: mat(DARK, {'baseColorFactor': [.047, .051, .055, 1.], 'roughnessFactor': .22}),
        ACTIVE: mat(ACTIVE, {'baseColorMap': lens_map, 'emissiveMap': lens_map,
                             'colorPaletteMap': '/' + ASSET_DIR + '/lens_p.color.dds',
                             'emissiveFactor': [1., 1., 1.], 'emissiveIntensityNits': 420.,
                             'instanceDiffuse': True, 'instanceEmissive': True, 'roughnessFactor': .23},
                    emissive=True, translucent=True, translucentBlendOp='Add', castShadows=False),
    }
    (OUT / 'main.materials.json').write_text(json.dumps(materials, indent=2) + '\n', encoding='utf-8')
    colors = Image.new('RGBA', (64, 16))
    slots = Image.new('RGBA', (64, 16))
    for channel, color in enumerate(COLORS):
        slots.paste(tuple(255 if i == channel else 0 for i in range(3)) + (255,),
                    (16 * channel, 0, 16 * (channel + 1), 16))
        for y in range(16):
            for x in range(16):
                gain = max(.55, 1.12 - .065 * math.hypot(x - 7.5, y - 7.5))
                colors.putpixel((16 * channel + x, y), tuple(min(255, round(c * gain)) for c in color) + (255,))
    # Keep the original UNORM sampling and encode DDS in the engine's supported block format.
    # The palette's one-hot channel colors survive this encoding exactly.
    for name, image, role in (('lens.color.dds', colors, 'color'), ('lens_p.color.dds', slots, 'data')):
        source = io.BytesIO()
        image.save(source, format='PNG')
        dds = modtextures.native().texture_dds(source.getvalue(), 'BC7', role)
        # Keep one mip, as in the uncompressed atlas. Its coarsest generated mips would
        # blend the one-hot channels across adjacent lamps and light the wrong lens at range.
        level_size = ((image.width + 3) // 4) * ((image.height + 3) // 4) * 16
        payload = bytearray(dds[:148 + level_size])
        flags = struct.unpack_from('<I', payload, 8)[0] & ~0x20000  # DDSD_MIPMAPCOUNT
        struct.pack_into('<I', payload, 8, flags)
        struct.pack_into('<I', payload, 28, 1)
        struct.pack_into('<I', payload, 108, 0x1000)  # DDSCAPS_TEXTURE
        (OUT / name).write_bytes(payload)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write_materials()
    for style in ('curve', 'post', 'speed'):
        for active in ((True,) if style == 'speed' else (True, False)):
            name = 'bne_fr_signal_' + style + ('' if active else '_static')
            collision = Mesh(4)
            mast = .13 if style == 'curve' else .075
            top = 5.0 if style == 'curve' else MOUNT_TOP
            collision.box(MAST, (0., 0., top / 2), (mast, mast, top / 2))
            write_dae(str(OUT / (name + '.dae')), name, [(40, body(style, active, True)),
                      (5, body(style, active, False))], collision)


if __name__ == '__main__':
    main()

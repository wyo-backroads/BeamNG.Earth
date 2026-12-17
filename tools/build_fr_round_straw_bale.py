"""Build the French round straw bale and its rolled ends.

The forester pivot sits on the ground. Local X is the roll's axle and Z is
up. The side uses the shared French farm straw texture. The end grain
is made from the same fibers, wrapped around a slightly uneven spiral.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import uuid

from PIL import Image
import npyfirst  # noqa: F401
import numpy as np

from build_rail_crossing_props import Mesh, write_dae
from fr_prop_texture import write_normal


ROOT = Path(__file__).resolve().parents[1]
VFS = '/levels/beamng_earth/art/shapes/beamngEarth/fr_straw_bales'
FARM_STRAW = '/levels/beamng_earth/art/shapes/beamngEarth/fr_farm_props/straw.color.dds'
OUT = ROOT/'mod/beamng_earth'/VFS.lstrip('/')
NAME = 'bne_fr_round_straw_bale'
SIDE, END = NAME+'_side', NAME+'_end'
HALF_AXLE, RADIUS, CENTRE_Z = .62, .78, .75


def _ring(x, radius, count, centre_z):
    points = []
    spacing = 360./count
    for index in range(count):
        angle = math.tau*index/count
        deg = math.degrees(angle)
        # Keep the contact patch on the lower detail and collision meshes as
        # well. On a 12-gon the nearest sample would be 30° outside the flat.
        if abs(deg-270.) <= spacing+1e-8 and count <= 12:
            angle = math.radians(270.+(deg-270.)*14./spacing)
        z = max(0., centre_z+radius*math.sin(angle))
        points.append((x, radius*math.cos(angle), z))
    return points


def _end_uv(p):
    return .5+.477*p[1]/RADIUS, .5+.477*(p[2]-CENTRE_Z)/RADIUS


def _bale(tranches, collision=False):
    mesh = Mesh(tranches)
    centre_z = .71 if collision else CENTRE_Z
    sections = ((-.577, .738), (.577, .738)) if collision else (
        (-HALF_AXLE, .935*RADIUS), (-.537, RADIUS), (.537, RADIUS), (HALF_AXLE, .942*RADIUS),
    )
    rings = [_ring(x, r, tranches, centre_z) for x, r in sections]
    for k, (low, high) in enumerate(zip(rings[:-1], rings[1:])):
        d0, d1 = ((sections[s][0]+HALF_AXLE)*2.10 for s in (k, k+1))
        for i, p in enumerate(low):
            j = (i+1) % tranches
            u0, u1 = 7.*i/tranches, 7.*(i+1)/tranches
            mesh.face(SIDE, (p, low[j], high[j], high[i]), ((u0, d0), (u1, d0), (u1, d1), (u0, d1)))
    for index, sign in ((0, -1.), (-1, 1.)):
        rim = rings[index]
        centre = (rim[0][0] if collision else sign*(HALF_AXLE-.017), 0., centre_z)
        for i, point in enumerate(rim):
            following = rim[(i+1) % tranches]
            triangle = (point, following, centre) if sign > 0. else (following, point, centre)
            mesh.face(SIDE if collision else END, triangle, [_end_uv(p) for p in triangle])
    return mesh


def _rolled_texture(out):
    sys.path.insert(0, str(ROOT/'server'))
    import bc7

    src = ROOT/'mod/beamng_earth'/FARM_STRAW.lstrip('/')
    with Image.open(src) as image:
        straw = np.asarray(image.convert('RGB'), dtype=np.float64)
    h, w = straw.shape[:2]
    n = 256
    q = (np.arange(n)+.5)/(n/2)-1.
    y, x = np.meshgrid(q, q, indexing='ij')
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    turns = angle/math.tau
    spiral = radius*5.36-turns + .038*np.sin(9.*angle+8.*radius) + .034*np.sin(x*22.+y*17.)

    # The original straw tile runs along U. The tangential U sweep bends
    # those same fibers round the bale while the radial phase picks new rows.
    u = w*(2.*turns+.125*np.sin(radius*13.+angle))
    v = h*(radius*1.78-.32*turns+.039*np.cos(5.*angle))
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    su, sv = (u-u0)[:, :, None], (v-v0)[:, :, None]
    first = straw[v0 % h, u0 % w]*(1.-su)+straw[v0 % h, (u0+1) % w]*su
    second = straw[(v0+1) % h, u0 % w]*(1.-su)+straw[(v0+1) % h, (u0+1) % w]*su
    fibers = first*(1.-sv)+second*sv
    crease = np.maximum(0., np.cos(math.tau*spiral))**10
    ridge = np.maximum(0., np.sin(math.tau*spiral+.18))**5
    light = 1.018 - .181*crease + .047*ridge - .075*np.exp(-radius*radius/.017)
    rgb = np.rint(np.clip(fibers*light[:, :, None]*np.array([1.035, 1.016, .93]), 0., 255.)).astype(np.uint8)
    mips = bc7.mips(rgb)
    (out/'rolled_end.color.dds').write_bytes(bc7.header(n, n, len(mips))+b''.join(bc7.encode(m) for m in mips))
    normal = np.asarray(Image.fromarray(rgb).resize((128, 128), Image.Resampling.LANCZOS))
    write_normal(out/'rolled_end.normal.dds', normal, 1.3)


def materials():
    mats = {}
    for name, texture, tone in ((SIDE, FARM_STRAW, (1.03, .98, .84)),
                               (END, VFS+'/rolled_end.color.dds', (1.02, .99, .88))):
        mats[name] = {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
                      'persistentId': str(uuid.uuid5(uuid.NAMESPACE_URL, 'beamng-earth:'+name)),
                      'Stages': [{'baseColorFactor': [*tone, 1.], 'metallicFactor': 0.,
                                  'roughnessFactor': .93, 'baseColorMap': texture,
                                  'normalMap': texture.removesuffix('.color.dds') + '.normal.dds'}]}
    return mats


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    write_dae(out/f'{NAME}.dae', NAME, [(40, _bale(24)), (6, _bale(12))], _bale(8, collision=True))
    (out/'main.materials.json').write_text(json.dumps(materials(), indent=2)+'\n', encoding='utf-8')
    _rolled_texture(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    build(parser.parse_args().output)

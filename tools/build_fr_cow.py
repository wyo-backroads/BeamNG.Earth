"""Build a double-sided Holstein sprite for the streamed French pasture props."""

import argparse
import json
from pathlib import Path

from PIL import Image

from build_rail_crossing_props import Mesh, write_dae


ROOT = Path(__file__).resolve().parents[1]
ASSET = Path('levels/beamng_earth/art/shapes/beamngEarth/fr_farm_animals')
NAME = 'bne_fr_cow'
HEIGHT = 1.43


def cook_art(path):
    out = ROOT/'mod/texture_sources'/ASSET
    out.mkdir(parents=True, exist_ok=True)
    art = Image.open(path).convert('RGBA')
    bounds = art.getchannel('A').point(lambda a: 255 if a >= 96 else 0).getbbox()
    if bounds is None:
        raise ValueError('cow artwork needs a visible silhouette on transparency')
    art = art.crop(bounds).resize((500, 246), Image.Resampling.LANCZOS)
    sprite = Image.new('RGBA', (512, 256), (50, 45, 42, 0))
    sprite.paste(art, (6, 5))
    sprite.convert('RGB').save(out/f'{NAME}_b.color.webp', lossless=True)
    sprite.getchannel('A').save(out/f'{NAME}_o.data.webp', lossless=True)


def build():
    out = ROOT/'mod/beamng_earth'/ASSET
    out.mkdir(parents=True, exist_ok=True)
    shape = Mesh()
    half, bottom = 1.45, -.07
    uv = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    # The same alpha-tested silhouette is visible from either flank. A
    # second upright plane would cross the body and show an extra cow at angles.
    shape.face(NAME, ((-half, 0., bottom), (half, 0., bottom),
                      (half, 0., HEIGHT), (-half, 0., HEIGHT)), uv)
    write_dae(out/f'{NAME}.dae', NAME, [(2, shape)], Mesh())
    vfs = '/' + ASSET.as_posix()
    material = {'name': NAME, 'mapTo': NAME, 'class': 'Material', 'version': 1.5,
                'doubleSided': True, 'alphaTest': True, 'alphaRef': 100, 'translucent': False,
                'castShadows': False,
                'Stages': [{'baseColorMap': f'{vfs}/{NAME}_b.color.dds',
                            'opacityMap': f'{vfs}/{NAME}_o.data.dds', 'roughnessFactor': .9}, {}, {}, {}]}
    (out/'main.materials.json').write_text(json.dumps({NAME: material}, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--art', type=Path, help='original RGBA cow artwork to cook')
    args = parser.parse_args()
    if args.art is not None:
        cook_art(args.art)
    build()

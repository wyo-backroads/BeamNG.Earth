#!/usr/bin/env python3
"""Build compact lettering for additional French storefront names and locality subtitles."""

import argparse
import hashlib
import json
from pathlib import Path
import string
import unicodedata
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont, features


ROOT = Path(__file__).resolve().parents[1]
CATALOGS = ROOT / 'mod/beamng_earth/art/frBusinessSigns/catalogs'
SUPPLEMENT = Path(__file__).with_name('fr_business_name_supplement.json')
FONT_URL = ('https://raw.githubusercontent.com/wyo-backroads/Beamngearth-Business-Signs/'
            '2d9ddfe3e75e9f98eb75780790553677b0eb9196/tools/fonts/RobotoCondensed.ttf')
FONT_SHA256 = 'dace262afcee68a5276f200d8026c57221735c0118ab5fda8c2c0d3dc409a8d0'
COMMON = (string.ascii_letters + string.digits + " -–'’ʼ&.,()ÀÂÄÆÇÉÈÊËÎÏÔÖŒÙÛÜŸàâäæçéèêëîïôöœùûüÿ"
          'ÁÃÅÈÍÓÒÑØÚáãåíóòñøúÊËÐÞðþßŠŽšžČćçŁłőűĖėÕõ')


def mask_rectangles(image):
    """Merge equal horizontal ink runs on successive rows."""
    width, height = image.size
    pixels = image.tobytes()
    active, rects = {}, []
    for y in range(height):
        row = b'\0' + pixels[y * width:(y + 1) * width] + b'\0'
        edges = [x for x in range(width + 1) if (row[x] >= 128) != (row[x + 1] >= 128)]
        runs = set(zip(edges[::2], edges[1::2]))
        rects.extend((a, active.pop((a, b)), b, y) for a, b in sorted(active.keys() - runs))
        for run in runs:
            active.setdefault(run, y)
    rects.extend((a, y, b, height) for (a, b), y in sorted(active.items()))
    return rects


def glyph(font, character):
    left, top, right, bottom = font.getbbox(character, anchor='ls')
    result = [round(float(font.getlength(character)), 3)]
    if right > left and bottom > top:
        mask = Image.new('L', (right - left, bottom - top))
        ImageDraw.Draw(mask).text((-left, -top), character, 255, font=font, anchor='ls')
        result.extend((x0 + left, y0 + top, x1 + left, y1 + top) for x0, y0, x1, y1 in mask_rectangles(mask))
    return result


def lettering(font_path, original, supplement):
    from io import BytesIO

    raw = font_path.read_bytes() if font_path else urlopen(FONT_URL, timeout=30).read()
    if hashlib.sha256(raw).hexdigest() != FONT_SHA256:
        raise ValueError('Roboto Condensed source checksum does not match v0.2.4')
    font = ImageFont.truetype(BytesIO(raw), 26, layout_engine=ImageFont.Layout.RAQM)
    font.set_variation_by_axes([700])
    expected = {k for k, names in original['labels'].items() if len(names) > 1}
    if set(supplement) != expected:
        raise ValueError('Supplement must cover the ten commercial categories')
    seen = {unicodedata.normalize('NFC', label).casefold() for label in original['shapes']}
    alphabet = set(COMMON)
    for kind, rows in supplement.items():
        if len(rows) < 50:
            raise ValueError(f'Too few additional storefront names for {kind}')
        for name in rows:
            key = unicodedata.normalize('NFC', name)
            if key != name or name != name.strip() or not 4 <= len(name) <= 35 or key.casefold() in seen:
                raise ValueError(f'Invalid or duplicate storefront name: {name!r}')
            seen.add(key.casefold())
            alphabet.update(name)
    atlas = {ch: glyph(font, ch) for ch in sorted(alphabet)}
    if any(sum(len(atlas[ch]) - 1 for ch in name) > 384 for rows in supplement.values() for name in rows):
        raise ValueError('A new name exceeds the storefront rendering budget')
    return {'format': 1, 'labels': supplement, 'glyphs': atlas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font', type=Path, help='a local copy of the pinned Roboto Condensed font')
    parser.add_argument('--output', type=Path, default=CATALOGS / 'fr-expanded.json')
    opts = parser.parse_args()
    if not features.check_feature('raqm'):
        parser.error('Pillow must include RAQM to shape Roboto Condensed')
    original = json.loads((CATALOGS / 'fr.json').read_bytes())
    additional = json.loads(SUPPLEMENT.read_bytes())
    result = lettering(opts.font, original, additional)
    opts.output.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

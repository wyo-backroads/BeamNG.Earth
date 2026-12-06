"""Draw original street posters and write their lossless game texture sources."""

import argparse
from functools import lru_cache
from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / 'server/data/fonts'
SOURCE = ROOT / 'mod/texture_sources/levels/beamng_earth/art/shapes/beamngEarth/fr_posters'
ART_SIZE = (512, 768)
TEXTURE_SIZE = (512, 1024)
SCALE = 2


@lru_cache(maxsize=48)
def font(name, size):
    return ImageFont.truetype(FONTS / name, size * SCALE)


def scaled(values):
    return tuple(round(value * SCALE) for value in values)


def layer(background):
    image = Image.new('RGB', scaled(ART_SIZE), background)
    return image, ImageDraw.Draw(image)


def title(draw, text, y, size, fill, width=430, family='Overpass-Bold.ttf'):
    face = font(family, size)
    while face.getlength(text) > width * SCALE:
        size -= 1
        face = font(family, size)
    draw.text(scaled((256, y)), text, font=face, fill=fill, anchor='mt')


def rect(draw, coords, color):
    draw.rectangle(scaled(coords), fill=color)


def ellipse(draw, coords, color, outline=None, width=1):
    draw.ellipse(scaled(coords), fill=color, outline=outline, width=width * SCALE)


def line(draw, points, color, width=1):
    draw.line([scaled(p) for p in points], fill=color, width=width * SCALE, joint='curve')


def polygon(draw, points, color):
    draw.polygon([scaled(p) for p in points], fill=color)


def curves(start, sections):
    """Sample cubic outlines, with two-number entries for straight corners."""
    points = [start]
    for section in sections:
        if len(section) == 2:
            points.append(section)
            continue
        a = points[-1]
        b, c, d = section[:2], section[2:4], section[4:]
        for i in range(1, 17):
            t = i / 16
            q = 1 - t
            points.append(tuple(q**3 * a[k] + 3 * q*q*t * b[k] + 3 * q*t*t * c[k] + t**3 * d[k]
                                for k in range(2)))
    return points


def boot(draw, offset, colors):
    leather, shadow, light, sole = colors
    x, y = offset

    def shape(start, sections, fill):
        polygon(draw, [(px+x, py+y) for px, py in curves(start, sections)], fill)

    shape((165, 300), [(201, 294, 251, 298, 282, 308), (271, 364, 264, 411, 264, 450),
                       (266, 469, 280, 487, 284, 506), (292, 537, 284, 568, 278, 578),
                       (238, 591), (185, 586), (136, 598, 83, 607, 44, 595),
                       (25, 591, 15, 579, 21, 567), (28, 550, 57, 547, 79, 539),
                       (110, 530, 148, 494, 160, 474), (179, 436, 171, 378, 165, 300)], leather)
    shape((165, 300), [(195, 293, 255, 297, 282, 308), (280, 316),
                       (244, 307, 196, 306, 166, 311)], light)
    shape((232, 315), [(218, 378, 218, 428, 226, 470), (229, 508, 225, 541, 215, 575),
                       (273, 571), (284, 553, 289, 526, 279, 503), (269, 473, 258, 474, 264, 433),
                       (268, 389, 276, 346, 280, 317), (254, 311, 239, 312, 232, 315)], shadow)
    shape((32, 565), [(55, 552, 89, 557, 116, 540), (136, 528, 153, 509, 163, 490),
                      (145, 522, 128, 546, 104, 557), (79, 574, 53, 571, 32, 565)], light)
    line(draw, [(195+x, 316+y), (200+x, 366+y), (200+x, 411+y), (195+x, 453+y), (183+x, 487+y)], light, 2)
    shape((21, 573), [(48, 596, 101, 587, 140, 581), (166, 577, 193, 562, 222, 563),
                      (238, 562, 263, 566, 282, 557), (278, 601), (220, 603), (217, 581),
                      (192, 577, 165, 590, 138, 594), (83, 607, 35, 608, 21, 587), (21, 573)], sole)


def boots_poster():
    cream, wine = '#f0ded1', '#44222f'
    image, draw = layer(cream)
    title(draw, 'BOTTES', 43, 88, wine)
    title(draw, 'FEMME', 136, 82, wine)
    ellipse(draw, (54, 237, 488, 647), '#dfafa1')
    ellipse(draw, (50, 588, 469, 641), '#d19b92')
    boot(draw, (155, -43), ('#b56948', '#92432e', '#cf9269', '#4b2a25'))
    boot(draw, (61, 18), ('#713e35', '#552c30', '#ad715c', '#39252b'))
    rect(draw, (0, 665, 512, 768), wine)
    title(draw, 'MAISON BRUNE', 689, 38, cream, family='FiraSansCondensed-Medium.ttf')
    return image


def regular(center, radius, n):
    x, y = center
    return [(x + radius * sin(i * 2*pi/n), y - radius * cos(i * 2*pi/n)) for i in range(n)]


def football(draw, x, y, radius, paper, blue):
    ellipse(draw, (x-radius, y-radius, x+radius, y+radius), paper, blue, 4)
    points = regular((x, y), radius*.34, 5)
    outer = regular((x, y), radius*.90, 5)
    for inner, edge in zip(points, outer):
        line(draw, [inner, edge], blue, 3)
        ex, ey = edge
        dx, dy = (ex-x)/radius, (ey-y)/radius
        polygon(draw, [(ex-dx*8-dy*12, ey-dy*8+dx*12), (ex-dx*17, ey-dy*17),
                       (ex-dx*8+dy*12, ey-dy*8-dx*12), (ex+dx*6, ey+dy*6)], blue)
    polygon(draw, points, blue)


def football_poster():
    blue, teal, gold, paper = '#142532', '#203e4c', '#e7b94d', '#faf2d9'
    image, draw = layer(blue)
    polygon(draw, [(0, 624), (512, 278), (512, 663), (0, 738)], teal)
    for y in (529, 560, 591):
        line(draw, [(0, y+50), (512, y-291)], '#345461', 2)
    title(draw, 'DIMANCHE,', 50, 70, gold)
    title(draw, 'C’EST MATCH !', 127, 70, paper)
    shield = curves((128, 258), [(384, 258), (384, 407), (384, 470, 329, 528, 256, 559),
                                (180, 523, 128, 470, 128, 407), (128, 258)])
    polygon(draw, shield, blue)
    line(draw, shield, gold, 8)
    title(draw, 'FC BELRIVE', 285, 35, paper, 210)
    line(draw, [(153, 344), (359, 344)], gold, 3)
    football(draw, 256, 433, 58, paper, blue)
    rect(draw, (0, 639, 512, 768), gold)
    title(draw, '15 H  •  STADE MUNICIPAL', 685, 35, blue, family='FiraSansCondensed-Medium.ttf')
    return image


def market_poster():
    green, lighter, paper = '#25463a', '#37604b', '#fff0cd'
    image, draw = layer(green)
    title(draw, 'LE MARCHÉ', 44, 76, paper)
    title(draw, 'DU QUARTIER', 126, 65, paper)
    ellipse(draw, (44, 219, 469, 646), lighter)
    ellipse(draw, (74, 551, 448, 613), '#2d503d')
    # Golden pear, the stalk woven into a dark leaf, and a cutaway shading plane.
    polygon(draw, curves((189, 343), [(154, 366, 161, 424, 119, 463),
                                      (53, 533, 117, 602, 185, 597), (263, 601, 307, 556, 272, 486),
                                      (254, 455, 227, 425, 223, 382), (218, 356, 201, 342, 189, 343)]), '#e9bb59')
    polygon(draw, curves((123, 473), [(94, 509, 102, 572, 149, 585), (110, 571, 77, 552, 94, 509),
                                      (103, 489, 113, 478, 123, 473)]), '#cc933d')
    line(draw, [(191, 355), (185, 324), (197, 306)], '#633e32', 8)
    polygon(draw, curves((193, 328), [(210, 295, 259, 291, 275, 299), (259, 322, 211, 339, 193, 328)]), '#a2b259')
    # Folded carrot leaves and two distinctly lit tapered roots.
    polygon(draw, curves((392, 402), [(362, 345, 388, 277, 410, 277), (405, 309, 399, 360, 397, 393),
                                      (423, 356, 454, 346, 461, 350), (451, 378, 420, 399, 401, 414)]), '#a0b677')
    polygon(draw, curves((399, 421), [(366, 383, 325, 365, 306, 366), (318, 396, 360, 421, 389, 429),
                                      (399, 421)]), '#779963')
    polygon(draw, curves((377, 403), [(409, 397, 435, 415, 422, 443), (404, 479, 350, 535, 277, 590),
                                      (301, 541, 332, 456, 377, 403)]), '#df723e')
    polygon(draw, curves((352, 440), [(379, 420, 396, 415, 414, 419), (386, 459, 349, 512, 283, 584),
                                      (300, 537, 327, 478, 352, 440)]), '#f19650')
    for x, y, dx, dy in ((369, 453, 17, 8), (355, 477, 9, 5), (329, 502, 13, 6), (319, 530, 9, 4)):
        line(draw, [(x, y), (x+dx, y+dy)], '#bc592d', 3)
    rect(draw, (0, 657, 512, 768), paper)
    title(draw, 'FRAIS DE SAISON', 691, 46, green)
    return image


def build(out, preview):
    out.mkdir(parents=True, exist_ok=True)
    designs = {'bottes': boots_poster, 'football': football_poster, 'marche': market_poster}
    sheet = Image.new('RGB', (3 * ART_SIZE[0], ART_SIZE[1])) if preview else None
    for i, (name, design) in enumerate(designs.items()):
        image = design()
        # The game requires power-of-two compressed textures. A 2:3 panel maps this tall texture back to ART_SIZE.
        image.resize(TEXTURE_SIZE, Image.Resampling.LANCZOS).save(out / f'{name}.color.webp', lossless=True, method=6)
        if sheet is not None:
            sheet.paste(image.resize(ART_SIZE, Image.Resampling.LANCZOS), (i * ART_SIZE[0], 0))
    if sheet is not None:
        sheet.save(preview, optimize=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=SOURCE)
    parser.add_argument('--preview', type=Path)
    args = parser.parse_args()
    build(args.out, args.preview)

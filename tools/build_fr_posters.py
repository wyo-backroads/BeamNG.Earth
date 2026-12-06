"""Draw original street posters and write their lossless game texture sources."""

import argparse
from functools import lru_cache
from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / 'server/data/fonts'
SOURCE = ROOT / 'mod/texture_sources/levels/beamng_earth/art/shapes/beamngEarth/fr_posters'
POSTER_ART = Path(__file__).with_name('assets') / 'fr_posters'
MAKEUP_PORTRAIT = POSTER_ART / 'atelier-rouge-velours.webp'
VIVACE_PHOTO = POSTER_ART / 'vivace-110-studio.jpg'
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


def makeup_poster():
    paper, ink, berry = '#fbf5fb', '#3c2649', '#972944'
    image, _ = layer(paper)
    with Image.open(MAKEUP_PORTRAIT) as source:
        art = source.convert('RGB').resize(scaled((512, 512)), Image.Resampling.LANCZOS)
    # Feather the pale illustration edges into the poster without affecting the face.
    fade = Image.new('L', art.size, 255)
    upper = Image.linear_gradient('L').resize(scaled((512, 42)))
    lower = Image.linear_gradient('L').resize(scaled((512, 65))).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    fade.paste(upper, (0, 0))
    fade.paste(lower, (0, art.height - lower.height))
    image.paste(art, scaled((0, 176)), fade)

    draw = ImageDraw.Draw(image)
    draw.text(scaled((40, 49)), 'ATELIER ROUGE', fill=berry, font=font('Overpass-Bold.ttf', 30), anchor='lt')
    line(draw, [(42, 94), (105, 94)], '#a97da5', 2)
    draw.text(scaled((33, 116)), 'VELOURS', fill=ink,
              font=font('FiraSansCondensed-Medium.ttf', 102), anchor='lt')
    line(draw, [(42, 702), (99, 702)], '#a97da5', 2)
    draw.text(scaled((40, 718)), 'ROUGE À LÈVRES', fill=berry, font=font('Overpass-Bold.ttf', 31), anchor='lt')
    return image


def chamonix_poster():
    navy, cream, coral = '#173c56', '#f8eedb', '#eb7153'
    ink, pale, ice = '#153248', '#c2dce0', '#80afc0'
    image, draw = layer(navy)
    title(draw, 'SKI À', 41, 55, coral)
    title(draw, 'CHAMONIX', 104, 84, cream, 438)

    ellipse(draw, (326, 216, 451, 341), '#ee956b')
    polygon(draw, [(0, 418), (45, 366), (91, 351), (122, 314), (151, 323), (199, 264),
                   (219, 245), (236, 250), (273, 286), (306, 307), (330, 334), (376, 351),
                   (425, 323), (475, 355), (512, 365), (512, 525), (0, 499)], pale)
    polygon(draw, [(45, 366), (91, 351), (122, 314), (151, 323), (199, 264), (219, 245),
                   (236, 250), (273, 286), (306, 307), (282, 300), (271, 308), (248, 277),
                   (228, 271), (213, 260), (203, 295), (168, 318), (147, 340), (126, 328),
                   (106, 360), (81, 362), (52, 384)], cream)
    polygon(draw, [(213, 260), (224, 298), (253, 322), (271, 368), (330, 398), (385, 458),
                   (241, 430), (207, 375), (219, 348), (188, 324), (203, 295)], ice)
    polygon(draw, [(0, 426), (57, 401), (122, 413), (168, 393), (210, 412), (287, 448),
                   (334, 438), (396, 407), (445, 407), (512, 378), (512, 564), (0, 532)], '#5991a8')
    polygon(draw, curves((0, 479), [(77, 451, 135, 452, 223, 481), (325, 516, 438, 539, 512, 537),
                                    (512, 670), (0, 670)]), cream)
    polygon(draw, curves((0, 510), [(88, 484, 147, 488, 246, 519), (354, 550, 447, 572, 512, 565),
                                    (512, 608), (398, 609, 293, 588, 215, 563), (108, 530, 60, 532, 0, 551)]), pale)
    line(draw, [(23, 571), (102, 580), (142, 596)], ice, 3)
    line(draw, [(320, 557), (382, 570), (466, 581)], ice, 3)

    # The skis and poles come first so the silhouette reads at billboard distance.
    for points in ([(135, 564), (334, 598), (384, 605), (398, 599)],
                   [(120, 582), (359, 621), (406, 627), (425, 620)]):
        line(draw, points, navy, 7)
        line(draw, points[-2:], coral, 7)
    line(draw, [(167, 441), (91, 521)], navy, 3)
    line(draw, [(82, 515), (99, 528)], navy, 3)
    line(draw, [(344, 465), (325, 577)], navy, 3)
    line(draw, [(316, 576), (334, 579)], navy, 3)

    polygon(draw, curves((202, 464), [(243, 466), (261, 498, 255, 520, 233, 530), (196, 555),
                                      (181, 541), (207, 507), (196, 491, 191, 478, 202, 464)]), '#466d80')
    polygon(draw, curves((229, 465), [(252, 462), (278, 475, 294, 487, 303, 505),
                                      (312, 522, 302, 542, 290, 553), (273, 584), (253, 579),
                                      (263, 540), (270, 524), (236, 504, 220, 487, 229, 465)]), ink)
    polygon(draw, [(186, 538), (201, 549), (199, 560), (216, 571), (213, 578), (179, 573),
                   (173, 561)], ink)
    polygon(draw, [(253, 566), (274, 571), (277, 587), (301, 596), (301, 604), (255, 597),
                   (248, 589)], ink)
    line(draw, [(182, 558), (194, 561)], pale, 3)
    line(draw, [(254, 580), (273, 585)], pale, 3)

    polygon(draw, curves((262, 389), [(277, 392, 291, 417, 285, 430), (272, 451, 260, 474, 252, 484),
                                      (233, 490, 201, 481, 190, 466), (196, 431, 224, 402, 252, 391),
                                      (262, 389)]), coral)
    polygon(draw, curves((209, 427), [(211, 424, 233, 413, 246, 415), (232, 436), (226, 474), (217, 482),
                                      (195, 476, 190, 472, 190, 466), (197, 440, 200, 436, 209, 427)]), '#bd5145')
    polygon(draw, curves((250, 401), [(264, 391, 281, 400, 289, 416), (308, 445), (340, 456), (337, 471),
                                      (298, 467), (280, 456, 274, 441, 266, 430), (250, 401)]), '#ff9369')
    ellipse(draw, (332, 452, 352, 474), ink)
    ellipse(draw, (156, 431, 177, 450), ink)
    line(draw, [(170, 437), (204, 416), (227, 412)], coral, 12)
    ellipse(draw, (236, 354, 288, 401), ink)
    polygon(draw, curves((238, 369), [(242, 352, 260, 345, 277, 354), (288, 359, 292, 373, 287, 378),
                                      (264, 372), (238, 369)]), cream)
    polygon(draw, [(257, 369), (287, 372), (290, 385), (276, 391), (257, 380)], '#6eb9c1')
    line(draw, [(264, 373), (281, 378)], cream, 2)
    polygon(draw, [(250, 392), (277, 397), (274, 407), (241, 403)], '#f6c482')

    rect(draw, (0, 656, 512, 768), navy)
    title(draw, 'AU PIED DU MONT-BLANC', 691, 37, cream, family='FiraSansCondensed-Medium.ttf')
    return image

def vivace_poster():
    ink, paper = '#34294f', '#fffafd'
    image, _ = layer(paper)

    def wash(color, outline, softness):
        mask = Image.new('L', image.size)
        polygon(ImageDraw.Draw(mask), outline, 255)
        image.paste(color, (0, 0, *image.size), mask.filter(ImageFilter.GaussianBlur(softness * SCALE)))

    wash('#c5cff8', curves((449, -65), [
        (503, 101, 343, 221, 207, 294), (111, 344, 64, 440, 127, 522),
        (212, 636, 433, 591, 569, 474), (569, -65),
    ]), 24)
    wash('#ecc5e2', curves((-75, 517), [
        (101, 442, 185, 514, 211, 618), (230, 696, 365, 735, 446, 805),
        (-75, 807),
    ]), 26)
    wash('#e0e4fc', curves((555, 483), [
        (388, 600, 271, 596, 125, 574), (27, 560, 79, 643, 231, 656),
        (397, 665, 471, 633, 555, 591),
    ]), 18)
    draw = ImageDraw.Draw(image)
    line(draw, curves((515, 171), [
        (468, 274, 378, 298, 262, 335), (140, 374, 55, 403, -19, 500),
    ]), '#faf8ff', 3)
    line(draw, curves((-16, 594), [
        (117, 544, 189, 583, 294, 594), (405, 608, 451, 571, 534, 522),
    ]), '#fffafd', 4)
    line(draw, curves((274, 626), [
        (381, 635, 462, 610, 531, 558),
    ]), '#f9edfb', 2)

    for x, y, radius, color in (
        (443, 80, 19, '#fff9fd'), (468, 104, 7, '#956da8'), (417, 276, 22, '#fffaff'),
        (57, 310, 12, '#ad84bc'), (87, 292, 5, '#fef5fa'), (427, 575, 13, '#fffafd'),
        (457, 593, 7, '#ae81bd'), (104, 590, 10, '#fffafd'),
    ):
        polygon(draw, [(x, y-radius), (x+radius*.17, y-radius*.17), (x+radius*.74, y),
                       (x+radius*.17, y+radius*.17), (x, y+radius), (x-radius*.17, y+radius*.17),
                       (x-radius*.74, y), (x-radius*.17, y-radius*.17)], color)

    brand_face = font('Overpass-Bold.ttf', 34)
    position = 40.0
    for char in 'CHERRIER':
        draw.text(scaled((position, 78)), char, fill=ink, font=brand_face, anchor='lt')
        position += brand_face.getlength(char) / SCALE + 4.1
    line(draw, [(40, 127), (103, 127)], '#ad83b7', 2)

    word = Image.new('RGBA', scaled((466, 155)))
    title_draw = ImageDraw.Draw(word)
    title_draw.text(scaled((10, 14)), 'VIVACE', fill=ink, font=font('FiraSansCondensed-Medium.ttf', 128),
                    anchor='lt', stroke_width=1, stroke_fill=ink)
    word = word.rotate(7, Image.Resampling.BICUBIC, expand=True)
    image.paste(word, scaled((22, 137)), word)

    # BeamNG's official Vivace 110 (M) image matching the supplied reference.
    # https://documentation.beamng.com/game/e9a4153073d7a894fd06fdbd5337ee339889b543.jpg
    # Keep the car's colors and remove the studio backdrop with a traced outline.
    with Image.open(VIVACE_PHOTO) as source:
        photo = source.convert('RGBA')
    car_outline = curves((57, 232), [
        (58, 208, 60, 177, 65, 169), (78, 152, 106, 130, 120, 106),
        (115, 101), (111, 94, 167, 87, 212, 83), (277, 75, 353, 75, 406, 80),
        (472, 84, 509, 105, 566, 154), (608, 158, 650, 164, 679, 176),
        (718, 190, 744, 218, 745, 251), (746, 268, 742, 282, 738, 289),
        (738, 301), (727, 315, 656, 332, 621, 336), (510, 337),
        (502, 347, 489, 361, 474, 365), (439, 376, 407, 362, 396, 326),
        (150, 276), (146, 300, 128, 313, 106, 312), (81, 312, 73, 289, 69, 271),
        (61, 264, 56, 247, 57, 232),
    ])
    mask = Image.new('L', (photo.width*SCALE, photo.height*SCALE))
    polygon(ImageDraw.Draw(mask), car_outline, 255)
    mask = mask.resize(photo.size, Image.Resampling.LANCZOS)
    photo.putalpha(mask)
    photo = photo.crop((56, 74, 747, 371))
    photo = photo.resize(scaled((439, 189)), Image.Resampling.LANCZOS).rotate(
        7, Image.Resampling.BICUBIC, expand=True
    )

    wash('#a398bc', curves((46, 531), [
        (164, 527, 312, 519, 448, 490), (485, 499, 467, 519, 399, 532),
        (284, 550, 157, 563, 64, 549), (37, 543, 38, 537, 46, 531),
    ]), 10)
    image.paste(photo, scaled((18, 320)), photo)
    draw = ImageDraw.Draw(image)

    line(draw, [(42, 645), (123, 645)], '#a47bab', 2)
    draw.text(scaled((40, 664)), 'L’ÉLAN AU QUOTIDIEN', fill=ink,
              font=font('Overpass-Bold.ttf', 35), anchor='lt')
    return image


def build(out, preview):
    out.mkdir(parents=True, exist_ok=True)
    designs = {
        'bottes': boots_poster, 'football': football_poster, 'marche': market_poster,
        'maquillage': makeup_poster, 'chamonix': chamonix_poster, 'vivace': vivace_poster,
    }
    sheet = Image.new('RGB', (len(designs) * ART_SIZE[0], ART_SIZE[1])) if preview else None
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

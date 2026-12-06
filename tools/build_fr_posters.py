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


def makeup_poster():
    paper, wine, red = '#f7e9df', '#6a263e', '#bf2b42'
    black, shine = '#211d27', '#38303d'
    skin, shade = '#e6ac91', '#ca846e'
    image, draw = layer(paper)

    def shape(start, sections, color):
        polygon(draw, curves(start, sections), color)

    title(draw, 'ROUGE', 42, 103, wine)
    title(draw, 'À LÈVRES', 146, 83, wine)
    ellipse(draw, (46, 251, 462, 667), '#edc2be')
    ellipse(draw, (72, 275, 436, 639), '#e4abae')

    # The silhouette and fringe stay distinct even when the poster is small on screen.
    shape((119, 469), [(105, 405, 112, 342, 143, 305), (174, 266, 236, 253, 282, 268),
                       (347, 287, 369, 342, 367, 402), (369, 478, 380, 529, 405, 578),
                       (338, 611, 193, 610, 98, 574), (121, 532, 128, 502, 119, 469)], black)
    shape((141, 364), [(147, 325, 180, 290, 215, 289), (183, 320, 169, 359, 169, 404),
                       (171, 482, 166, 528, 154, 552), (134, 516, 138, 437, 141, 364)], shine)

    shape((88, 664), [(91, 603, 133, 579, 194, 560), (223, 550, 265, 550, 293, 560),
                      (354, 578, 399, 611, 409, 664), (88, 664)], wine)
    shape((195, 569), [(215, 553, 222, 527, 214, 503), (288, 497),
                       (283, 527, 290, 548, 313, 565), (294, 604, 225, 613, 195, 569)], skin)
    shape((212, 532), [(242, 543, 269, 546, 289, 557), (287, 536, 286, 516, 291, 503),
                       (216, 504), (212, 532)], shade)
    shape((156, 649), [(169, 618, 179, 596, 194, 564), (205, 575, 226, 598, 251, 609),
                      (201, 624, 186, 641, 176, 665), (156, 649)], '#8e3c52')
    shape((318, 571), [(287, 600, 267, 605, 251, 609), (282, 618, 302, 637, 314, 663),
                      (339, 663), (341, 627, 326, 594, 318, 571)], '#8e3c52')

    shape((166, 406), [(165, 357, 194, 322, 236, 320), (285, 311, 329, 342, 339, 395),
                       (347, 442, 335, 483, 312, 511), (295, 535, 267, 551, 243, 547),
                       (209, 543, 172, 500, 165, 462), (161, 439, 160, 423, 166, 406)], skin)
    shape((314, 354), [(339, 378, 349, 432, 336, 473), (326, 512, 293, 540, 266, 546),
                       (286, 528, 303, 506, 312, 483), (328, 447, 326, 397, 314, 354)], '#d8947c')
    ellipse(draw, (174, 453, 215, 479), '#df968b')
    ellipse(draw, (292, 452, 331, 476), '#df968b')
    shape((158, 419), [(153, 383, 152, 342, 182, 317), (211, 291, 285, 288, 322, 325),
                       (344, 349, 348, 370, 348, 408), (337, 400, 322, 387, 313, 366),
                       (309, 383), (279, 383), (277, 369), (274, 383), (237, 385), (229, 375),
                       (228, 385), (194, 389), (186, 379), (182, 392), (165, 411), (158, 419)], black)
    shape((168, 349), [(187, 311, 221, 302, 255, 299), (226, 309, 187, 332, 177, 361),
                       (170, 370), (168, 349)], shine)

    # Amber lens tint keeps both eyes readable behind the deep maroon frames.
    lenses = [((174, 402), [(188, 398, 224, 398, 240, 405), (248, 413, 243, 442, 233, 449),
                             (220, 457, 188, 455, 180, 445), (174, 437, 168, 414, 174, 402)]),
              ((270, 404), [(283, 398, 319, 396, 335, 402), (344, 407, 339, 431, 331, 441),
                             (323, 452, 292, 454, 279, 448), (270, 443, 264, 416, 270, 404)])]
    for start, parts in lenses:
        outline = curves(start, parts)
        polygon(draw, outline, '#edbba1')
        line(draw, outline, wine, 7)
    line(draw, curves((244, 415), [(252, 410, 262, 410, 268, 415)]), wine, 6)
    line(draw, [(155, 407), (174, 413)], wine, 5)
    line(draw, [(337, 408), (348, 403)], wine, 5)
    for x, y in ((209, 427), (302, 426)):
        line(draw, curves((x-10, y+1), [(x-3, y-7, x+7, y-7, x+13, y)]), black, 2)
        ellipse(draw, (x-1, y-5, x+6, y+4), black)
    line(draw, curves((255, 432), [(255, 442, 249, 451, 247, 463), (251, 467, 259, 468, 265, 464)]), shade, 3)
    shape((227, 486), [(239, 478, 243, 477, 254, 482), (261, 477, 270, 480, 280, 485),
                       (272, 496, 263, 502, 253, 502), (242, 501, 234, 496, 227, 486)], red)
    line(draw, curves((232, 487), [(243, 488, 256, 493, 276, 486)]), '#8d253d', 2)
    line(draw, [(246, 496), (259, 497)], '#ed6874', 2)

    # A single lipstick silhouette gives the product its own visual anchor.
    ellipse(draw, (357, 618, 455, 638), '#be7f91')
    shape((386, 529), [(386, 505), (390, 492, 412, 475, 421, 476), (423, 484, 422, 505, 422, 532),
                       (386, 529)], red)
    shape((389, 503), [(397, 490, 413, 474, 421, 476), (426, 482, 404, 502, 389, 503)], '#e56771')
    rect(draw, (382, 527, 426, 565), '#d5a761')
    rect(draw, (389, 530, 397, 565), '#f5cf8f')
    rect(draw, (378, 563, 431, 625), '#3c2230')
    rect(draw, (385, 566, 394, 621), '#633748')

    rect(draw, (0, 657, 512, 768), wine)
    title(draw, 'ATELIER ROUGE', 689, 42, paper, family='FiraSansCondensed-Medium.ttf')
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
    purple, ink, cream = '#463052', '#231d32', '#fff1d8'
    coral, light, shadow = '#e37555', '#faac79', '#9e4150'
    image, draw = layer(purple)
    title(draw, 'CHERRIER', 49, 43, '#efae9c')
    title(draw, 'VIVACE', 107, 107, cream)
    line(draw, [(208, 230), (304, 230)], '#eb996d', 3)

    # The disc and the bend frame the car in the flat travel-poster style.
    ellipse(draw, (112, 264, 428, 576), '#cd8289')
    polygon(draw, curves((0, 495), [(150, 486, 330, 440, 512, 391), (512, 668), (0, 668)]), '#594166')
    polygon(draw, curves((0, 595), [(130, 574, 350, 522, 512, 455), (512, 668), (0, 668)]), '#312640')
    line(draw, curves((0, 636), [(180, 607, 362, 562, 512, 501)]), '#b37386', 5)
    for i, (x, y) in enumerate(((26, 602), (201, 584), (371, 551))):
        line(draw, [(x, y+10), (x+52, y-2-i*2)], '#edb9a8', 3)
    ellipse(draw, (39, 543, 485, 592), ink)

    # Draw the dark running gear first so the body arches can frame the tyres.
    for x, y, w in ((139, 535, 40), (367, 539, 44)):
        ellipse(draw, (x-w, y-43, x+w, y+44), ink)
        ellipse(draw, (x-w+7, y-37, x+w-7, y+36), '#393140')
        ellipse(draw, (x-26, y-28, x+26, y+28), '#b193a5')
        ellipse(draw, (x-21, y-23, x+21, y+23), '#605368')
        for i in range(5):
            angle = i*2*pi/5
            line(draw, [(x + 6*sin(angle), y - 6*cos(angle)),
                        (x + 22*sin(angle+.28), y - 22*cos(angle+.28))], '#d9bac1', 4)
        ellipse(draw, (x-7, y-7, x+7, y+7), '#eee0cc')

    polygon(draw, curves((42, 501), [(45, 480, 51, 458, 66, 447), (93, 437), (126, 404),
        (153, 377, 179, 355, 216, 350), (258, 346, 284, 351, 308, 358),
        (327, 371, 344, 396, 362, 412), (391, 420, 424, 432, 445, 444),
        (463, 456, 477, 474, 480, 494), (483, 512, 477, 532, 465, 541),
        (409, 549), (408, 518, 393, 496, 369, 495), (347, 490, 322, 508, 321, 547),
        (182, 543), (184, 516, 164, 494, 140, 494), (115, 495, 97, 516, 99, 541),
        (55, 535), (46, 524, 43, 512, 42, 501)]), coral)
    polygon(draw, curves((51, 471), [(66, 446), (94, 438), (127, 404),
        (157, 376, 180, 358, 216, 351), (249, 347, 280, 351, 308, 358),
        (326, 369, 342, 396, 361, 412), (394, 421, 431, 434, 444, 444),
        (416, 448), (350, 426), (148, 443), (91, 463)]), light)
    polygon(draw, curves((102, 437), [(132, 406), (159, 382, 181, 369, 211, 364),
        (244, 360, 273, 362, 294, 368), (318, 377, 335, 396, 350, 414),
        (290, 418), (118, 443)]), ink)
    polygon(draw, curves((128, 432), [(150, 406), (168, 386, 193, 372, 218, 370),
        (248, 365, 271, 369, 289, 374), (307, 380, 325, 397, 339, 410), (283, 413),
        (135, 436)]), '#64637e')
    polygon(draw, [(135, 431), (159, 405), (211, 373), (228, 371), (183, 425)], '#8f8196')
    polygon(draw, [(229, 368), (240, 368), (234, 422), (225, 423)], ink)
    line(draw, [(289, 375), (304, 393), (307, 413)], '#39364c', 4)
    polygon(draw, curves((303, 430), [(306, 419, 322, 421, 330, 426), (328, 434), (314, 437), (303, 430)]), ink)

    # Sill shading, panel seams and contrasting lamps stay legible at billboard scale.
    polygon(draw, curves((49, 508), [(72, 515), (100, 505), (107, 505), (98, 529), (98, 539), (56, 532)]), shadow)
    polygon(draw, curves((177, 523), [(221, 525, 273, 524, 325, 517), (321, 546), (182, 543)]), shadow)
    polygon(draw, curves((408, 523), [(433, 526, 461, 521, 478, 516), (472, 534), (465, 539), (409, 546)]), shadow)
    line(draw, curves((79, 476), [(149, 455, 258, 447, 321, 444)]), light, 4)
    line(draw, curves((230, 433), [(225, 465, 225, 490, 229, 519)]), shadow, 2)
    line(draw, [(284, 457), (299, 454)], shadow, 4)
    line(draw, [(184, 460), (197, 458)], shadow, 4)
    polygon(draw, [(51, 473), (66, 456), (83, 456), (76, 470), (55, 479)], '#612b4b')
    line(draw, [(56, 469), (74, 460)], '#ff9b91', 3)
    polygon(draw, curves((409, 449), [(428, 448), (462, 457, 474, 481, 479, 495),
        (464, 510), (429, 512), (425, 489), (414, 472), (409, 449)]), '#b05257')
    polygon(draw, [(420, 474), (449, 473), (472, 481), (471, 490), (443, 489), (424, 483)], cream)
    polygon(draw, [(428, 495), (474, 493), (470, 508), (444, 511), (434, 507)], ink)
    line(draw, [(442, 505), (466, 502)], '#8e7789', 2)

    rect(draw, (0, 652, 512, 768), '#efae9c')
    title(draw, 'L’ÉLAN AU QUOTIDIEN', 691, 40, ink, family='FiraSansCondensed-Medium.ttf')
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

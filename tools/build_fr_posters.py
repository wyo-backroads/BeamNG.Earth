"""Draw original street posters and write their lossless game texture sources."""

import argparse
from functools import lru_cache
from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / 'server/data/fonts'
SOURCE = ROOT / 'mod/texture_sources/levels/beamng_earth/art/shapes/beamngEarth/fr_posters'
VIVACE_PHOTO = Path(__file__).with_name('assets') / 'fr_posters' / 'vivace-110-studio.jpg'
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
    black, shine = '#211d27', '#3e3344'
    skin, shade = '#e7ae95', '#cc8674'
    image, draw = layer(paper)

    def shape(start, sections, color):
        polygon(draw, curves(start, sections), color)

    title(draw, 'ROUGE', 42, 103, wine)
    title(draw, 'À LÈVRES', 146, 83, wine)
    ellipse(draw, (46, 251, 462, 667), '#edc2be')
    ellipse(draw, (72, 275, 436, 639), '#e4abae')

    # The hair falls around the bowed head and curls back across one shoulder.
    shape((102, 633), [(124, 593, 116, 551, 103, 513), (89, 472, 97, 435, 105, 394),
                       (112, 329, 140, 281, 198, 266), (269, 246, 325, 276, 350, 333),
                       (371, 376, 359, 436, 370, 489), (377, 529, 411, 558, 402, 602),
                       (396, 631, 371, 645, 342, 644), (357, 629, 360, 613, 354, 599),
                       (320, 627, 239, 647, 176, 638), (137, 635, 114, 640, 102, 633)], black)
    shape((121, 438), [(122, 374, 143, 309, 201, 281), (168, 313, 157, 353, 157, 398),
                       (155, 485, 186, 553, 153, 600), (161, 535, 117, 482, 121, 438)], shine)
    shape((321, 297), [(349, 331, 361, 380, 354, 414), (348, 449, 363, 489, 379, 515),
                       (394, 540, 399, 568, 394, 589), (390, 555, 367, 531, 351, 502),
                       (328, 462, 334, 424, 339, 389), (346, 353, 331, 314, 321, 297)], shine)

    # The open collar and narrow shoulder line leave space for the sweep of hair.
    shape((82, 663), [(84, 617, 146, 592, 183, 578), (217, 565, 246, 563, 285, 563),
                      (334, 571, 381, 607, 405, 663), (82, 663)], wine)
    shape((198, 587), [(219, 564, 221, 538, 213, 506), (281, 494),
                       (278, 523, 290, 552, 321, 580), (300, 608, 275, 624, 241, 617),
                       (217, 614, 207, 603, 198, 587)], skin)
    shape((221, 509), [(239, 519, 257, 521, 282, 516), (282, 536, 289, 551, 300, 562),
                       (269, 555, 244, 548, 220, 539), (221, 509)], shade)
    shape((115, 653), [(141, 615, 158, 599, 194, 581), (204, 592, 218, 609, 238, 617),
                       (208, 629, 191, 644, 186, 662), (115, 653)], '#8e3c52')
    shape((323, 579), [(302, 603, 274, 620, 248, 618), (281, 630, 298, 647, 301, 661),
                       (355, 662), (351, 624, 340, 596, 323, 579)], '#8e3c52')

    shape((170, 396), [(174, 352, 202, 325, 239, 329), (285, 333, 326, 364, 336, 405),
                       (341, 430, 332, 448, 339, 463), (348, 474, 344, 482, 335, 484),
                       (334, 510, 309, 534, 290, 543), (273, 552, 251, 550, 233, 539),
                       (201, 520, 180, 490, 170, 458), (162, 433, 165, 416, 170, 396)], skin)
    shape((318, 383), [(338, 411, 331, 450, 339, 463), (347, 473, 344, 480, 335, 484),
                       (334, 511, 310, 532, 290, 543), (276, 550, 267, 549, 258, 547),
                       (292, 536, 310, 513, 315, 487), (319, 448, 320, 403, 318, 383)], '#d89782')
    shape((167, 435), [(149, 423, 154, 460, 168, 473), (180, 478, 181, 460, 176, 449),
                       (172, 441, 170, 438, 167, 435)], '#d99780')
    ellipse(draw, (186, 462, 230, 486), '#df968b')
    ellipse(draw, (296, 472, 331, 490), '#df968b')

    # Heavy fringe follows the tilt rather than sitting level across the frames.
    shape((155, 426), [(157, 385, 151, 350, 177, 321), (203, 286, 266, 286, 306, 311),
                       (343, 332, 357, 381, 345, 419), (333, 420, 321, 412, 312, 405),
                       (291, 409, 272, 407, 260, 402), (254, 400), (251, 405), (226, 402),
                       (217, 396), (215, 403), (193, 400), (184, 392), (175, 407, 161, 421, 155, 426)], black)
    shape((169, 364), [(182, 330, 210, 311, 247, 313), (214, 323, 191, 345, 182, 364),
                       (176, 374), (169, 364)], shine)

    lens_a = curves((176, 414), [(195, 411, 229, 414, 244, 423), (255, 432, 244, 459, 232, 466),
                                (213, 476, 188, 465, 180, 453), (174, 441, 172, 425, 176, 414)])
    lens_b = curves((273, 428), [(288, 426, 314, 429, 329, 436), (339, 443, 332, 468, 320, 473),
                                (306, 479, 287, 472, 279, 465), (275, 458, 269, 438, 273, 428)])
    for outline in (lens_a, lens_b):
        polygon(draw, outline, '#eec0a8')
        line(draw, outline, wine, 7)
    line(draw, curves((247, 432), [(254, 427, 265, 429, 273, 437)]), wine, 6)
    line(draw, [(154, 417), (176, 426)], wine, 5)
    line(draw, [(329, 440), (342, 438)], wine, 5)

    # Closed eyelids and individual lashes point down over both lenses.
    line(draw, curves((186, 439), [(198, 452, 219, 455, 235, 446)]), black, 4)
    line(draw, curves((278, 450), [(288, 463, 309, 466, 324, 456)]), black, 4)
    for start, end in [((194, 446), (187, 452)), ((203, 450), (199, 457)), ((213, 452), (212, 459)),
                       ((286, 457), (280, 462)), ((296, 461), (294, 467)), ((307, 462), (308, 468))]:
        line(draw, [start, end], black, 2)
    line(draw, curves((264, 445), [(264, 459, 259, 464, 264, 472), (273, 477, 285, 478, 288, 474)]), shade, 3)
    shape((262, 493), [(272, 486, 282, 488, 289, 492), (299, 489, 306, 492, 314, 495),
                       (304, 505, 297, 510, 286, 509), (275, 508, 269, 502, 262, 493)], red)
    line(draw, curves((266, 495), [(277, 497, 285, 501, 310, 495)]), '#8d253d', 2)
    line(draw, curves((278, 505), [(282, 506, 290, 507, 296, 506)]), '#ed6874', 2)
    ellipse(draw, (157, 470, 176, 500), None, '#dca665', 4)

    # A foreground lock curls across the collar and reveals the gold earring.
    shape((138, 463), [(141, 496, 159, 525, 181, 552), (205, 581, 219, 607, 184, 632),
                       (203, 629, 216, 620, 225, 607), (233, 642, 194, 653, 159, 650),
                       (126, 648, 111, 625, 117, 600), (131, 615, 146, 612, 155, 599),
                       (176, 569, 136, 532, 126, 506), (121, 490, 125, 476, 138, 463)], black)
    shape((140, 511), [(155, 549, 205, 584, 190, 612), (180, 629, 164, 635, 150, 632),
                       (177, 621, 182, 603, 171, 579), (164, 561, 145, 531, 140, 511)], shine)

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
    purple, ink, cream, peach = '#463052', '#231d32', '#fff1d8', '#efae9c'
    image, draw = layer(purple)
    title(draw, 'CHERRIER', 49, 43, peach)
    title(draw, 'VIVACE', 107, 107, cream)
    line(draw, [(208, 230), (304, 230)], '#eb996d', 3)

    # BeamNG's official Vivace 110 (M) studio image matching the supplied reference.
    # https://documentation.beamng.com/game/e9a4153073d7a894fd06fdbd5337ee339889b543.jpg
    with Image.open(VIVACE_PHOTO) as original:
        width = image.width
        photo = original.convert('RGB').resize((width, round(width * original.height / original.width)),
                                                Image.Resampling.LANCZOS)
    image.paste(photo, scaled((0, 270)))
    line(draw, [(0, 268), (512, 268)], '#826885', 2)
    line(draw, [(0, 558), (512, 558)], '#826885', 2)
    polygon(draw, [(0, 625), (512, 574), (512, 652), (0, 652)], '#312640')
    line(draw, [(0, 634), (512, 583)], '#b37386', 3)
    for x, y in ((45, 617), (208, 601), (370, 585)):
        line(draw, [(x, y), (x + 50, y - 5)], '#edb9a8', 2)

    rect(draw, (0, 652, 512, 768), peach)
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

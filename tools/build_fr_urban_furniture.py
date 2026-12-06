"""Generate French cast-metal sidewalk furniture, park benches and public postboxes."""

import json
import math
from pathlib import Path
import random
import uuid

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from build_fr_town_props import beam, loft, polar
from build_rail_crossing_props import Mesh, _font, write_dae


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/fr_urban_furniture'
SOURCE = ROOT / 'mod/texture_sources/levels/beamng_earth/art/shapes/beamngEarth/fr_urban_furniture'
BLACK = 'bne_fr_urban_cast_iron'
EDGE = 'bne_fr_urban_cast_iron_edge'
YELLOW = 'bne_fr_urban_ochre'
MEDIAN_WHITE = 'bne_fr_median_bollard_white_plastic'
MEDIAN_GROOVE = 'bne_fr_median_bollard_white_recess'
RAIL_WHITE = 'bne_fr_sidewalk_rail_white_enamel'
POST_YELLOW = 'bne_fr_postbox_yellow'
POST_BEVEL = 'bne_fr_postbox_ochre'
POST_SLOT = 'bne_fr_postbox_slot'
POST_GAP = 'bne_fr_postbox_gap'
POST_LABEL = 'bne_fr_postbox_label'
BRASS = 'bne_fr_postbox_lock'
WOOD = 'bne_fr_bench_timber'
WOOD_LIGHT = 'bne_fr_bench_timber_light'
WOOD_DARK = 'bne_fr_bench_timber_dark'
WOOD_COLORS = (WOOD_LIGHT, WOOD, WOOD_DARK, WOOD)
NOTICE_FRAME = 'bne_fr_community_notice_frame'
NOTICE_TILE = 'bne_fr_community_notice_tile'
NOTICE_TILE_LIGHT = 'bne_fr_community_notice_tile_light'
NOTICE_FACE = 'bne_fr_community_notice_face'
PLANTER_STONE = 'bne_fr_stone_planter_limestone'
PLANTER_SHADOW = 'bne_fr_stone_planter_shadow'
PLANTER_SOIL = 'bne_fr_stone_planter_soil'
PLANT_GREEN = 'bne_fr_stone_planter_leaf'
PLANT_LIGHT = 'bne_fr_stone_planter_leaf_light'
PLANT_BLOOM = ('bne_fr_stone_planter_pink', 'bne_fr_stone_planter_yellow', 'bne_fr_stone_planter_cream')


def bollard(detail):
    mesh = Mesh(12 if detail else 8)
    circle = polar(mesh.segs)
    profile = [(-.04, .076), (.035, .076), (.058, .064), (.09, .055), (.78, .045),
               (.810, .056), (.835, .058), (.87, .064), (.911, .063), (.94, .033)]
    if not detail:
        profile = [profile[i] for i in (0, 2, 4, 6, 8, 9)]
    else:
        # Two small turned rings and curved transitions on the cap.
        profile[3:5] = [(.076, .057), (.091, .057), (.106, .055), (.133, .054),
                        (.145, .051), (.765, .045), (.78, .045), (.793, .051)]
        profile[-2:-1] = [(.891, .064), (.905, .064), (.923, .056)]
    rings = [[(u * r, v * r, z) for u, v in circle] for z, r in profile]
    for i, (low, high) in enumerate(zip(rings, rings[1:])):
        loft(mesh, EDGE if detail and i in (1, 3, 6, 12, 15) else BLACK, low, high)
    mesh.face(BLACK, rings[-1])
    return mesh


def rail(color, detail):
    mesh = Mesh(12 if detail else 6)
    for x in (-.692, .692):
        mesh.box(color, (x, 0., .445), (.027, .031, .495))
        if detail:
            mesh.box(color, (x, 0., .943), (.036, .037, .007))
    for z in (.18, .68, .89):
        mesh.box(color, (0., 0., z), (.675, .022, .023))
    for sign in (-1, 1):
        beam(mesh, color, (-.67, 0., .43 - .248 * sign), (.67, 0., .43 + .248 * sign), .015)
    if detail:
        # The cast boss and its raised pin read from either sidewalk.
        centre = [(u*.040, 0., .43+v*.040) for u, v in polar(12)]
        for side in (-1., 1.):
            face = [(u*.028, side*.035, .43+v*.028) for u, v in polar(12)]
            if side < 0:
                loft(mesh, color, centre, face)
                mesh.face(color, face)
            else:
                loft(mesh, color, centre[::-1], face[::-1])
                mesh.face(color, face[::-1])
            mesh.disc_y(EDGE if color == BLACK else color, 0., side*.037, .43, .012, front=side < 0)
        for x in (-.695, .695):
            mesh.box(color, (x, 0., .024), (.037, .048, .026))
            for y in (-.036, .036):
                mesh.cylinder(EDGE if color == BLACK else color, x, y, .045, .055, .009)
    return mesh


def collision(color, rail_panel):
    mesh = Mesh(6)
    if rail_panel:
        mesh.box(color, (0., 0., .47), (.729, .042, .51))
    else:
        mesh.cylinder(color, 0., 0., -.04, .94, .067)
    return mesh


def median_bollard(detail):
    mesh = Mesh(12 if detail else 8)
    levels = [(0., .110), (.014, .110), (.031, .097), (.048, .087), (.285, .087),
              (.598, .087), (.643, .087), (.683, .081), (.709, .063), (.720, .046)]
    if detail:
        # Shallow grooves are part of the moulding, with rounded shoulders in the same plastic.
        levels[5:5] = [(h + d, r) for h in (.320, .380, .440, .500, .560)
                       for d, r in ((-.012, .087), (-.006, .080), (.006, .080), (.012, .087))]
    circle = polar(mesh.segs)
    rings = [[(u*r, v*r, z) for u, v in circle] for z, r in levels]
    mesh.face(MEDIAN_WHITE, rings[0][::-1])
    for i, (low, high) in enumerate(zip(rings, rings[1:])):
        r0, r1 = levels[i][1], levels[i+1][1]
        color = MEDIAN_GROOVE if detail and r0 == .080 and r1 == .080 else MEDIAN_WHITE
        loft(mesh, color, low, high)
    mesh.face(MEDIAN_WHITE, rings[-1])
    return mesh


def rail_tube(mesh, points, radius):
    """A circular tube swept along a path in the XZ plane."""
    rings = []
    circle = [(-v, u) for u, v in polar(mesh.segs)]
    for i, (x, z) in enumerate(points):
        a, b = points[max(0, i-1)], points[min(i+1, len(points)-1)]
        dx, dz = b[0]-a[0], b[1]-a[1]
        length = math.hypot(dx, dz)
        rings.append([(x - v*radius*dz/length, u*radius, z + v*radius*dx/length) for u, v in circle])
    mesh.face(RAIL_WHITE, rings[0][::-1])
    for low, high in zip(rings, rings[1:]):
        loft(mesh, RAIL_WHITE, low, high)
    mesh.face(RAIL_WHITE, rings[-1])


def sidewalk_rail(detail):
    mesh = Mesh(10 if detail else 6)
    end, bend, shoulder = .664, .105, .814
    steps = 5 if detail else 2
    # One continuous white handrail rolls into both posts.
    left = [(-end + bend + bend*math.cos(math.pi*(1. - i/(2*steps))),
             shoulder + bend*math.sin(math.pi*(1. - i/(2*steps)))) for i in range(steps+1)]
    right = [(-x, z) for x, z in reversed(left)]
    rail_tube(mesh, [(-end, .013), *left, *right, (end, .013)], .031)
    rail_tube(mesh, [(-end+.008, .425), (end-.008, .425)], .021)
    for x in (-end, end):
        mesh.box(RAIL_WHITE, (x, 0., .011), (.036, .060, .011))
        if detail:
            for y in (-.045, .045):
                mesh.cylinder(RAIL_WHITE, x, y, .022, .027, .007)
    return mesh


def white_prop_collision(rail_panel):
    mesh = Mesh(6)
    if rail_panel:
        for x in (-.664, .664):
            mesh.box(RAIL_WHITE, (x, 0., .423), (.031, .031, .423))
        mesh.box(RAIL_WHITE, (0., 0., .906), (.600, .031, .044))
        mesh.box(RAIL_WHITE, (0., 0., .425), (.632, .021, .021))
    else:
        mesh.cylinder(MEDIAN_WHITE, 0., 0., 0., .70, .090)
    return mesh


def rounded_rectangle(width, depth, radius, segments):
    """A rounded rectangle, with a straight front boundary from its last point to its first."""
    points = []
    for x, y, start in ((width-radius, -depth+radius, -math.pi/2),
                        (width-radius, depth-radius, 0.),
                        (-width+radius, depth-radius, math.pi/2),
                        (-width+radius, -depth+radius, math.pi)):
        for i in range(segments + 1):
            a = start + i * math.pi / (2 * segments)
            points.append((x + radius * math.cos(a), y + radius * math.sin(a)))
    return points


def post_ring(z, width, depth, radius, segments, shift=0.):
    return [(x, y+shift, z) for x, y in rounded_rectangle(width, depth, radius, segments)]


def front_panel(mesh, material, width, height, radius, y, z, segments):
    mesh.face(material, [(x, y, z+v) for x, v in rounded_rectangle(width, height, radius, segments)])


def opening(x0, x1, z0, z1, y):
    return [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]


def mail_slots(mesh, detail):
    """Two recessed intakes set into one divided frame under the yellow hood."""
    front = -.265
    # Front band with actual holes left open for the throat walls and inner flaps.
    for x0, x1, z0, z1 in ((-.282, .282, 1.242, 1.301), (-.282, .282, 1.389, 1.424),
                          (-.282, -.253, 1.301, 1.389), (.253, .282, 1.301, 1.389),
                          (-.016, .016, 1.301, 1.389)):
        mesh.face(POST_SLOT, opening(x0, x1, z0, z1, front))
    for sign in (-1., 1.):
        x0, x1 = sorted((.016*sign, .253*sign))
        mouth = opening(x0, x1, 1.301, 1.389, front)
        jamb = opening(x0+.013, x1-.013, 1.307, 1.379, -.231)
        for i in range(4):
            j = (i+1) % 4
            mesh.face(POST_GAP if i == 2 else POST_SLOT, [mouth[i], mouth[j], jamb[j], jamb[i]])
        mesh.face(POST_GAP, jamb)
        if detail:
            mesh.face(EDGE, [(x0+.015, -.232, 1.361), (x1-.015, -.232, 1.361),
                             (x1-.015, -.249, 1.379), (x0+.015, -.249, 1.379)])
    for z in (1.246, 1.420):
        mesh.box(POST_BEVEL, (0., -.254, z), (.283, .014, .004))


def postbox(detail):
    mesh = Mesh(12 if detail else 6)
    segments = 5 if detail else 2
    # Low stepped plinth and a heavy cast pedestal with a flared head.
    stand = ((0., .212, .181, .024), (.039, .212, .181, .024),
             (.058, .193, .162, .025), (.087, .193, .162, .027),
             (.113, .169, .144, .026), (.22, .151, .130, .027),
             (.570, .126, .110, .027), (.660, .141, .116, .030),
             (.720, .184, .143, .035), (.755, .223, .166, .040),
             (.796, .223, .166, .040))
    foot = [post_ring(*row, segments) for row in stand]
    mesh.face(POST_BEVEL, foot[0][::-1])
    for i, (lower, upper) in enumerate(zip(foot, foot[1:])):
        loft(mesh, POST_BEVEL if i in (1, 3, 7) else POST_YELLOW, lower, upper)

    # The canopy stands out over the slot; its front and side corners roll into the crown.
    cabinet = ((.768, .292, .205, .063, .008), (.815, .345, .244, .073, .003),
               (.845, .357, .255, .075, 0.), (1.242, .357, .255, .075, 0.),
               (1.424, .357, .255, .075, 0.), (1.454, .357, .285, .075, -.013),
               (1.493, .350, .282, .075, -.013), (1.535, .332, .262, .073, -.010),
               (1.570, .306, .231, .068, -.007), (1.594, .268, .198, .065, -.004),
               (1.600, .235, .171, .061, 0.))
    body = [post_ring(z, w, d, r, segments, shift) for z, w, d, r, shift in cabinet]
    mesh.face(POST_YELLOW, body[0][::-1])
    for i, (lower, upper) in enumerate(zip(body, body[1:])):
        if i == 3:
            # The straight front segment is replaced by the recessed intake.
            for j in range(len(lower)-1):
                mesh.face(POST_YELLOW, [lower[j], lower[j+1], upper[j+1], upper[j]])
            for x in (-.282, .282):
                wall = [(x, -.255, 1.242), (x, -.265, 1.242), (x, -.265, 1.424), (x, -.255, 1.424)]
                mesh.face(POST_SLOT, wall if x < 0. else wall[::-1])
        else:
            loft(mesh, POST_BEVEL if i == 4 else POST_YELLOW, lower, upper)
    mesh.face(POST_YELLOW, body[-1])
    mail_slots(mesh, detail)

    # The shallow door reveal sits around a plain yellow hinged panel.
    front_panel(mesh, POST_GAP, .276, .188, .021, -.256, 1.051, segments)
    front_panel(mesh, POST_YELLOW, .272, .184, .018, -.260, 1.051, segments)
    front_panel(mesh, POST_SLOT, .236, .083, .013, -.264, 1.143, segments)
    mesh.face(POST_LABEL, opening(-.227, .227, 1.066, 1.220, -.269),
              ((0., 0.), (1., 0.), (1., 1.), (0., 1.)))
    for x in (-.063, .063):
        mesh.box(POST_BEVEL, (x, -.269, 1.023), (.009, .010, .009))
    mesh.box(POST_BEVEL, (0., -.280, 1.023), (.067, .007, .009))
    mesh.disc_y(BRASS, 0., -.264, .909, .018)
    if detail:
        mesh.box(POST_GAP, (0., -.266, .909), (.006, .001, .003))
        for z in (.924, 1.171):
            mesh.box(POST_BEVEL, (-.280, -.254, z), (.010, .010, .027))
        for x in (-.222, .222):
            mesh.disc_y(BRASS, x, -.270, 1.144, .005)
    return mesh


def timber_slat(mesh, color, centre, length, width, thickness, angle):
    """A bevel-edged slat with its grain running along the plank."""
    x, y, z = centre
    c, s = math.cos(angle), math.sin(angle)
    ring = rounded_rectangle(width / 2, thickness / 2, .004, 1)
    ends = [[(x + dist, y + a*c-b*s, z + a*s+b*c) for a, b in ring]
            for dist in (-length/2, length/2)]
    mesh.face(color, ends[0][::-1])
    mesh.face(color, ends[1])
    for i in range(len(ring)):
        j = (i+1) % len(ring)
        edge = math.dist(ring[i], ring[j]) / width
        mesh.face(color, [ends[0][i], ends[0][j], ends[1][j], ends[1][i]],
                  ((0., 0.), (0., edge), (1., edge), (1., 0.)))


def park_bench(detail):
    mesh = Mesh(10 if detail else 6)
    for i, y in enumerate((-.180, -.085, .010, .105)):
        timber_slat(mesh, WOOD_COLORS[i], (0., y, .460 + y*.06), 1.84, .086, .035, .06)
    for i, z in enumerate((.620, .724, .828)):
        timber_slat(mesh, WOOD_COLORS[i], (0., .203 + (z-.620)*.28, z), 1.84, .096, .030, 1.298)
    for x in (-.725, .725):
        forefoot, aftfoot = (x, -.212, .020), (x, .242, .020)
        front, back = (x, -.156, .421), (x, .157, .421)
        # Cast frames with subtly splayed feet and a shaped rear upright.
        for a, b, w in ((forefoot, (x, -.195, .161), .025), ((x, -.195, .161), front, .021),
                        (aftfoot, (x, .198, .192), .025), ((x, .198, .192), back, .023),
                        (front, back, .025), (back, (x, .189, .596), .026),
                        ((x, .189, .596), (x, .263, .857), .022)):
            beam(mesh, BLACK, a, b, w)
        for p in (forefoot, aftfoot):
            mesh.box(EDGE, p, (.040, .035, .020))
        arm = [(x, -.126, .449), (x, -.172, .534), (x, -.164, .595),
               (x, -.128, .629), (x, -.038, .651), (x, .076, .647), (x, .188, .616)]
        if not detail:
            arm = [arm[i] for i in (0, 2, 3, 5, 6)]
        for a, b in zip(arm, arm[1:]):
            beam(mesh, BLACK, a, b, .018)
        if detail:
            for y in (-.180, -.085, .010, .105):
                z = .478 + y*.06
                mesh.cylinder(EDGE, x, y, z, z+.002, .008)
            for z in (.620, .724, .828):
                mesh.disc_y(EDGE, x, .185 + (z-.620)*.28, z, .008)
    if detail:
        beam(mesh, BLACK, (-.724, .082, .393), (.724, .082, .393), .018)
    return mesh


def street_prop_collision(mail):
    mesh = Mesh(6)
    if mail:
        mesh.box(POST_YELLOW, (0., 0., 1.174), (.344, .244, .405))
        mesh.box(POST_YELLOW, (0., 0., .391), (.140, .124, .391))
    else:
        mesh.box(BLACK, (0., -.038, .457), (.914, .191, .021))
        mesh.box(BLACK, (0., .223, .725), (.914, .026, .150),
                 ((1., 0., 0.), (0., .962, -.273), (0., .273, .962)))
    return mesh


def notice_roof(mesh, detail):
    for side in (-1., 1.):
        def roof(x, length, top=0.):
            return (x, side * length, 1.912 - length*.69 + top)

        def patch(points, material):
            mesh.face(material, points if side < 0. else points[::-1])

        corners = ((-.68, .24), (.68, .24), (.68, 0.), (-.68, 0.))
        patch([roof(x, d) for x, d in corners], NOTICE_TILE)
        patch([roof(x, d, -.045) for x, d in corners][::-1], WOOD_DARK)
        for edge in (((-.68, .24), (.68, .24)), ((.68, .24), (.68, 0.)),
                     ((-.68, 0.), (-.68, .24))):
            a, b = edge
            patch([roof(*a, -.045), roof(*b, -.045), roof(*b), roof(*a)], NOTICE_TILE)
        if detail:
            # Staggered pan tiles with a visible raised crest and overlapping courses.
            for row, (start, end) in enumerate(((0., .086), (.079, .163), (.156, .237))):
                for i in range(12):
                    x = -.594 + i*.108
                    peak = .014 if (i + row) % 3 else .019
                    color = NOTICE_TILE_LIGHT if (i + row * 2) % 5 in (1, 2) else NOTICE_TILE
                    for a, b, ha, hb in ((x-.038, x, .004, peak), (x, x+.038, peak, .004)):
                        patch([roof(a, end, ha), roof(b, end, hb), roof(b, start, hb), roof(a, start, ha)], color)
    # Barrel ridge tiles cover the meeting of the two roof slopes.
    if detail:
        for i in range(12):
            x = -.621 + i*.113
            mesh.box(NOTICE_TILE_LIGHT if i % 3 else NOTICE_TILE,
                     (x, 0., 1.930), (.055, .038, .020))
    else:
        mesh.box(NOTICE_TILE, (0., 0., 1.930), (.677, .035, .020))


def community_notice(detail):
    mesh = Mesh(8 if detail else 6)
    for x in (-.511, .511):
        mesh.box(WOOD_DARK, (x, .014, .894), (.046, .044, .894))
        if detail:
            mesh.box(NOTICE_FRAME, (x, .014, .034), (.051, .050, .034))
            beam(mesh, WOOD_DARK, (x, .020, 1.595), (x, -.135, 1.745), .023)
    mesh.box(WOOD, (0., .022, 1.264), (.569, .036, .423))
    for x in (-.549, .549):
        mesh.box(NOTICE_FRAME, (x, -.029, 1.262), (.025, .019, .429))
    for z in (.852, 1.671):
        mesh.box(NOTICE_FRAME, (0., -.031, z), (.525, .022, .023))
    mesh.face(NOTICE_FACE, opening(-.523, .523, .876, 1.647, -.050),
              ((0., .125), (1., .125), (1., .875), (0., .875)))
    if detail:
        for x in (-.550, .550):
            for z in (.866, 1.662):
                mesh.disc_y(BRASS, x, -.051, z, .006)
        mesh.box(WOOD_DARK, (0., .004, 1.734), (.615, .094, .034))
    notice_roof(mesh, detail)
    return mesh


def flower_cluster(mesh, detail):
    positions = [(-.34, -.10, .566), (-.30, .10, .603), (-.21, .01, .565), (-.12, -.10, .582),
                 (-.10, .12, .558), (-.024, .014, .610), (.071, -.115, .551), (.116, .093, .577),
                 (.19, .002, .602), (.29, -.093, .575), (.31, .108, .586), (.36, .016, .554)]
    for i, (x, y, h) in enumerate(positions):
        if not detail and i % 2:
            continue
        angle = i * 2.39996
        reach = .10
        end_x, end_y = x + math.cos(angle)*.027, y + math.sin(angle)*.027
        beam(mesh, PLANT_GREEN, (x, y, .330), (end_x, end_y, h-.007), .005)
        for k in range(3 if detail else 2):
            a = angle + k * 2.095
            c, s = math.cos(a), math.sin(a)
            axis = (c*reach, s*reach)
            normal = (-s*.032, c*.032)
            z = .367 + (.015*k)
            peak = (x+axis[0]*.49, y+axis[1]*.49, z+.042)
            corners = [(x, y, z), (x+axis[0]*.43-normal[0], y+axis[1]*.43-normal[1], z+.024),
                       (x+axis[0], y+axis[1], z+.031),
                       (x+axis[0]*.43+normal[0], y+axis[1]*.43+normal[1], z+.024)]
            for j, q in enumerate(corners):
                mesh.face(PLANT_LIGHT if (i+k) % 3 == 1 else PLANT_GREEN,
                          [q, corners[(j+1) % 4], peak])
        color = PLANT_BLOOM[i % len(PLANT_BLOOM)]
        tilt_x, tilt_y = math.cos(angle)*.23, math.sin(angle)*.23
        for a in range(5):
            c, s = math.cos(angle+a*math.tau/5), math.sin(angle+a*math.tau/5)

            def petal(length, spread, rise):
                u, v = c*length-s*spread, s*length+c*spread
                return end_x+u, end_y+v, h + u*tilt_x + v*tilt_y + rise

            mesh.face(color, [petal(.006, 0., -.013), petal(.023, -.011, -.008),
                              petal(.036, -.005, -.009), petal(.036, .006, -.009),
                              petal(.021, .013, -.007)])
        mesh.cylinder(PLANT_BLOOM[1], end_x, end_y, h-.020, h-.003, .008)


def stone_planter(detail):
    mesh = Mesh(5 if detail else 4)
    segments = 3 if detail else 1
    profile = ((0., .437, .223, .031), (.039, .472, .245, .040), (.286, .472, .245, .040),
               (.300, .500, .270, .048), (.355, .500, .270, .048), (.368, .488, .258, .042))
    rings = [post_ring(*row, segments) for row in profile]
    mesh.face(PLANTER_STONE, rings[0][::-1])
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        loft(mesh, PLANTER_SHADOW if i == 2 else PLANTER_STONE, a, b)
    top = post_ring(.368, .418, .196, .033, segments)
    soil = post_ring(.329, .421, .201, .033, segments)
    loft(mesh, PLANTER_STONE, rings[-1], top)
    loft(mesh, PLANTER_SHADOW, top, soil)
    mesh.face(PLANTER_SOIL, soil)
    if detail:
        # Two staggered courses of dressed limestone over recessed mortar.
        for side in (-1., 1.):
            for row, (z0, z1, edges) in enumerate(((.051, .158, (-.412, -.185, .020, .209, .412)),
                                                    (.168, .273, (-.412, -.264, -.043, .172, .412)))):
                for i, (x0, x1) in enumerate(zip(edges, edges[1:])):
                    mesh.box(PLANTER_STONE if (i+row) % 4 else PLANTER_SHADOW,
                             ((x0+x1)/2., side*.244, (z0+z1)/2.),
                             ((x1-x0)/2.-.004, .006, (z1-z0)/2.))
            for z in (.104, .219):
                mesh.box(PLANTER_STONE, (side*.470, 0., z), (.007, .207, .051))
    flower_cluster(mesh, detail)
    return mesh


def community_prop_collision(notice):
    mesh = Mesh(4)
    if notice:
        for x in (-.511, .511):
            mesh.box(WOOD_DARK, (x, .014, .861), (.046, .044, .861))
        mesh.box(NOTICE_FRAME, (0., .012, 1.264), (.574, .051, .428))
    else:
        mesh.box(PLANTER_STONE, (0., 0., .181), (.478, .252, .181))
    return mesh


def notice_face():
    """Local community messages and hand-drawn pictograms for the notice cabinet."""
    image = Image.new('RGB', (512, 512), '#e9e1ce')
    draw = ImageDraw.Draw(image)
    font_dir = ROOT / 'server/data/fonts'
    bold = lambda s: ImageFont.truetype(font_dir / 'Overpass-Bold.ttf', s)
    body = lambda s: ImageFont.truetype(font_dir / 'FiraSansCondensed-Medium.ttf', s)
    green, cream, ink, rust = '#25433d', '#faf2dc', '#304038', '#994b44'
    draw.rectangle((0, 64, 511, 158), fill=green)
    draw.text((22, 81), 'INFOS COMMUNALES', fill=cream, font=bold(35))
    draw.text((24, 125), 'VIE LOCALE', fill='#dfc994', font=bold(18))
    for x, section, title, sub, time, paper in (
        (19, 'LECTURE', 'Bourse aux livres', 'Livres à partager', 'SAMEDI  •  10 H', '#faefce'),
        (262, 'JARDIN', 'Troc de plants', 'Apportez vos semis', 'DIMANCHE  •  15 H', '#dce8d9'),
    ):
        draw.rectangle((x+3, 173, x+234, 407), fill='#c6bda9')
        draw.rectangle((x, 169, x+230, 403), fill=paper)
        draw.text((x+14, 184), section, fill=rust, font=bold(19))
        draw.text((x+14, 246), title, fill=ink, font=bold(25))
        draw.text((x+14, 282), sub, fill=ink, font=body(22))
        draw.line((x+14, 332, x+216, 332), fill=rust, width=2)
        draw.text((x+14, 350), time, fill=green, font=bold(19))
    draw.line(((197, 211), (197, 237)), fill=green, width=3)
    draw.line(((197, 217), (183, 210), (183, 230), (197, 237), (211, 230), (211, 210), (197, 217)),
              fill=green, width=3)
    draw.line(((440, 236), (446, 208), (461, 206), (454, 220), (443, 225), (431, 211), (421, 212), (436, 230)),
              fill=green, width=3)
    draw.text((24, 416), 'RENDEZ-VOUS DES HABITANTS', fill=green, font=bold(17))
    SOURCE.mkdir(parents=True, exist_ok=True)
    image.save(SOURCE / 'community_notice.color.webp', lossless=True, method=6)


def postbox_label():
    """Original collection card, with a hand-drawn envelope and French schedule typography."""
    image = Image.new('RGB', (512, 256), '#eaf0ee')
    draw = ImageDraw.Draw(image)
    navy, mid, white = '#203b67', '#36679b', '#f7fbfa'
    draw.rectangle((0, 0, 511, 88), fill=navy)
    draw.rectangle((30, 24, 84, 63), outline=white, width=4)
    draw.line(((31, 26), (57, 47), (83, 26)), fill=white, width=4)
    draw.text((107, 11), 'COURRIER', fill=white, font=_font(44))
    draw.text((109, 61), 'CENTRE-VILLE  •  BOÎTE PUBLIQUE', fill=white, font=_font(16))
    draw.text((32, 100), 'HORAIRES DE LEVÉE', fill=navy, font=_font(26))
    draw.line(((30, 138), (482, 138)), fill=mid, width=2)
    for y, day, hour in ((152, 'LUNDI – VENDREDI', '16 h 00'), (192, 'SAMEDI', '12 h 00')):
        draw.text((32, y), day, fill='#344554', font=_font(21))
        draw.text((480, y), hour, fill=navy, font=_font(22), anchor='rt')
    draw.rectangle((0, 238, 511, 255), fill=mid)
    SOURCE.mkdir(parents=True, exist_ok=True)
    image.save(SOURCE / 'postbox_label.color.webp', lossless=True, quality=100, method=6, exact=True)


def bench_grain():
    """Subtle lengthwise timber grain shared by the slat colour variants."""
    image = Image.new('RGB', (512, 128), (228, 224, 216))
    draw = ImageDraw.Draw(image)
    rand = random.Random(241)
    for y in range(-3, 132, 2):
        tint = rand.randint(196, 239)
        colour = (tint, tint, tint)
        amplitude = rand.uniform(.8, 3.5)
        phase = rand.uniform(0., math.tau)
        points = [(x, y + amplitude * math.sin(phase + x / 110.)) for x in range(0, 516, 8)]
        draw.line(points, fill=colour, width=rand.choice((1, 1, 2)))
    SOURCE.mkdir(parents=True, exist_ok=True)
    image.filter(ImageFilter.GaussianBlur(.35)).save(SOURCE / 'bench_grain.color.webp', lossless=True,
                                                     quality=100, method=6, exact=True)


def rotate_front(mesh, c, s):
    """Rotate the authored -Y front onto the placement catalog's front axis."""
    def rotate(vertices):
        return [(c*x-s*y, s*x+c*y, z) for x, y, z in vertices]

    mesh.p, mesh.n = rotate(mesh.p), rotate(mesh.n)
    return mesh


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assets = (
        ('bne_fr_urban_bollard', bollard(True), bollard(False), collision(BLACK, False)),
        ('bne_fr_corner_rail', rail(BLACK, True), rail(BLACK, False), collision(BLACK, True)),
        ('bne_fr_corner_rail_yellow', rail(YELLOW, True), rail(YELLOW, False), collision(YELLOW, True)),
        ('bne_fr_median_bollard_white', median_bollard(True), median_bollard(False), white_prop_collision(False)),
        ('bne_fr_sidewalk_rail_white', sidewalk_rail(True), sidewalk_rail(False), white_prop_collision(True)),
        ('bne_fr_community_notice', community_notice(True), community_notice(False), community_prop_collision(True)),
        ('bne_fr_stone_planter', stone_planter(True), stone_planter(False), community_prop_collision(False)),
    )
    for name, high, low, col in assets:
        write_dae(OUT / (name + '.dae'), name, [(24, high), (3, low)], col)
    for name, model, mail, c, s in (('bne_fr_postbox', postbox, True, 0., 1.),
                                   ('bne_fr_park_bench', park_bench, False, -1., 0.)):
        lods = [(36, rotate_front(model(True), c, s)), (6, rotate_front(model(False), c, s))]
        write_dae(OUT / (name + '.dae'), name, lods, rotate_front(street_prop_collision(mail), c, s))
    styles = {BLACK: ([.025, .035, .032, 1], .28, .49), EDGE: ([.054, .065, .060, 1], .30, .42),
              YELLOW: ([.72, .47, .054, 1], .14, .56),
              MEDIAN_WHITE: ([.91, .92, .89, 1], .0, .66), MEDIAN_GROOVE: ([.71, .73, .70, 1], .0, .74),
              RAIL_WHITE: ([.88, .89, .86, 1], .18, .48),
              POST_YELLOW: ([.97, .654, .016, 1], .18, .35), POST_BEVEL: ([.78, .439, .013, 1], .16, .44),
              POST_SLOT: ([.047, .053, .055, 1], .36, .41), POST_GAP: ([.013, .016, .015, 1], .02, .76),
              BRASS: ([.58, .50, .28, 1], .71, .36), POST_LABEL: ([1., 1., 1., 1.], 0., .57),
              WOOD: ([.318, .151, .060, 1], 0., .59), WOOD_LIGHT: ([.389, .207, .086, 1], 0., .57),
              WOOD_DARK: ([.260, .116, .052, 1], 0., .64),
              NOTICE_FRAME: ([.064, .155, .116, 1], .12, .62), NOTICE_FACE: ([1., 1., 1., 1.], 0., .64),
              NOTICE_TILE: ([.293, .081, .043, 1], 0., .76),
              NOTICE_TILE_LIGHT: ([.450, .168, .081, 1], 0., .73),
              PLANTER_STONE: ([.62, .543, .403, 1], 0., .87),
              PLANTER_SHADOW: ([.484, .409, .303, 1], 0., .92),
              PLANTER_SOIL: ([.087, .056, .036, 1], 0., .93),
              PLANT_GREEN: ([.104, .252, .046, 1], 0., .81),
              PLANT_LIGHT: ([.176, .348, .073, 1], 0., .77),
              PLANT_BLOOM[0]: ([.69, .134, .258, 1], 0., .69),
              PLANT_BLOOM[1]: ([.90, .614, .057, 1], 0., .72),
              PLANT_BLOOM[2]: ([.94, .857, .686, 1], 0., .68)}
    mats = {name: {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
                   'Stages': [{'baseColorFactor': color, 'metallicFactor': metal, 'roughnessFactor': rough}],
                   'persistentId': str(uuid.uuid5(uuid.NAMESPACE_OID, 'BeamNGEarth/' + name))}
            for name, (color, metal, rough) in styles.items()}
    textures = '/levels/beamng_earth/art/shapes/beamngEarth/fr_urban_furniture/'
    mats[POST_LABEL]['Stages'][0]['baseColorMap'] = textures + 'postbox_label.color.dds'
    mats[NOTICE_FACE]['Stages'][0]['baseColorMap'] = textures + 'community_notice.color.dds'
    for mat in (WOOD, WOOD_LIGHT, WOOD_DARK):
        mats[mat]['Stages'][0]['baseColorMap'] = textures + 'bench_grain.color.dds'
    for mat in (PLANT_GREEN, PLANT_LIGHT, *PLANT_BLOOM):
        mats[mat]['doubleSided'] = True
    postbox_label()
    bench_grain()
    notice_face()
    (OUT / 'main.materials.json').write_text(json.dumps(mats, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

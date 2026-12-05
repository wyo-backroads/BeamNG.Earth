"""The A40 tunnel clearance gantry and its suspended warning bar."""
import math

import dmath
import frroadmesh as fr
import signmesh as sm


def _face(mesh, material, x, z, points, *, scale=1., y=fr.LETTERING_Y):
    mesh.face(material, [(x+a*scale, y, z+b*scale) for a, b in points])


def _disc(mesh, material, x, z, radius, y):
    ring = [(dmath.cos(a*math.tau/32), dmath.sin(a*math.tau/32)) for a in range(32)]
    _face(mesh, material, x, z, ring, scale=radius, y=y)


def _warning_board(mesh, edge, split, x, z, height):
    width = abs(split-edge)
    centre = (edge+split)/2
    inward = 1 if split > edge else -1
    mesh.box(sm.METAL, (centre, 0., z), (width/2, .024, .46))
    _face(mesh, sm.WHITE, centre, z, fr._outline(width, .92, 0., .034), y=fr.BOARD_FACE_Y)
    red = sm.print_ink(sm.RED)
    count = max(1, round((width-.08)/.63))
    pitch = (width-.08)/count
    for i in range(count):
        for shape in (((0., -.45), (.20, -.45), (.42, 0.), (.22, 0.)),
                      ((.22, 0.), (.42, 0.), (.20, .45), (0., .45))):
            points = [(inward*(.04 + pitch*(i+a/.45)), b*.94) for a, b in shape]
            _face(mesh, red, edge, z, points if inward > 0 else points[::-1])
    # The B12 restriction disc overlays the warning board and uses the same mounting.
    _disc(mesh, red, x, z, .324, fr.LETTERING_Y-.002)
    _disc(mesh, sm.print_ink(sm.WHITE), x, z, .261, fr.LETTERING_Y-.004)
    fr.lettering(mesh, f'{height:.1f} m'.replace('.', ','), z, .115, .455, x=x, mixed=True,
                 face_y=fr.LETTERING_Y-.003)
    black = sm.print_ink(sm.BLACK)
    for sign in (-1, 1):
        points = [(-.07, .135*sign), (.07, .135*sign), (0., .071*sign)]
        _face(mesh, black, x, z, points if sign < 0 else points[::-1], y=fr.LETTERING_Y-.007)


def draw(mesh, gantry):
    """Draw in the planner's transformed road frame with a deck-relative clearance."""
    height = gantry['clearance_m']
    datum = gantry['centre'][2]
    beam = gantry['bottom'] - datum + .16
    left, right = gantry['poles']
    for x, base in zip((left, right), gantry['bases']):
        low = base - datum - .24
        mesh.box(sm.METAL, (x, 0., (beam+low)/2), (.14, .16, (beam-low)/2))
        mesh.box(sm.METAL, (x, 0., low+.27), (.16, .20, .055))
    mesh.box(sm.METAL, ((left+right)/2, 0., beam), ((right-left)/2+.10, .13, .15))

    # The light warning bar hangs level across this carriageway below the steel support.
    bar_left = max(left+.24, -.43*gantry['road_width'])
    bar_right = min(right-.24, .43*gantry['road_width'])
    width = bar_right-bar_left
    midpoint = (bar_right+bar_left)/2
    mesh.box(sm.METAL, (midpoint, -.09, height+.047), (width/2, .045, .047))
    segments = max(2, round(width/.38))
    for i in range(segments):
        x0, x1 = (bar_left+(i+n)*width/segments for n in (0, 1))
        colour = sm.print_ink(sm.RED if i % 2 else sm.WHITE)
        _face(mesh, colour, 0., height, ((x0, 0.), (x1, 0.), (x1, .094), (x0, .094)), y=-.137)
    for fraction in (.09, .91):
        x = bar_left + fraction*width
        low, top = height+.094, beam-.13
        mesh.box(sm.METAL, (x, -.09, (low+top)/2), (.012, .012, (top-low)/2))
        mesh.box(sm.METAL, (x, -.09, low), (.036, .034, .065))
    lane_offset = min(gantry['road_width']*.24, 1.78)
    lane_left, lane_right = gantry.get('lane_positions') or (-lane_offset, lane_offset)
    split = (lane_left+lane_right)/2
    _warning_board(mesh, left+.24, split-.05, lane_left, beam-.38, height)
    _warning_board(mesh, right-.24, split+.05, lane_right, beam-.38, height)

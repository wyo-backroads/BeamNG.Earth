"""Original French bend and right-of-way pictograms in units of plate width.

The Cerema IISR Part 2 and Part 3 annexes illustrate the sign conventions.
The outlines here are geometric artwork shared by the mesh and texture paths.
"""

import math


BENDS = frozenset(('A1A', 'A1B', 'A1C', 'A1D'))
BEND_PANEL_WIDTH_M = .90
BEND_CLEARANCE_M = 1.45
BEND_SIGN_HEIGHT_M = round(BEND_CLEARANCE_M + BEND_PANEL_WIDTH_M * math.sqrt(3.) / 2., 2)
SIGNATURE = 'fr-warning-art-1'


def _curve(start, control_a, control_b, end):
    points = []
    for i in range(1, 9):
        t = i / 8
        s = 1 - t
        points.append(tuple(s**3*a + 3*s*s*t*b + 3*s*t*t*c + t**3*d
                            for a, b, c, d in zip(start, control_a, control_b, end)))
    return tuple(points)


def _single_bend():
    foot = (-.143, -.310)
    enter = (-.143, -.177)
    crest = (.061, .075)
    tip = (.126, .037)
    join = (.015, -.018)
    exit_stem = (-.068, -.177)
    return (foot, enter, *_curve(enter, (-.143, -.073), (-.074, .026), crest), tip,
            *_curve(tip, (.096, .007), (.049, -.009), join),
            *_curve(join, (-.041, -.047), (-.068, -.108), exit_stem),
            (-.068, -.310), (-.106, -.260))


def _double_bend():
    enter = (-.133, -.079)
    outer = (-.049, -.044)
    inside = (.054, -.110)
    stem = (.054, .032)
    exit_stem = (.128, -.166)
    low = (.035, -.199)
    inner = (-.057, -.128)
    return ((-.133, -.311), enter, *_curve(enter, (-.133, -.037), (-.084, -.022), outer),
            *_curve(outer, (-.015, -.063), (.024, -.092), inside), stem, (.091, .111),
            (.128, .032), exit_stem, *_curve(exit_stem, (.128, -.215), (.075, -.225), low),
            *_curve(low, (.004, -.183), (-.032, -.153), inner), (-.057, -.311), (-.095, -.255))


def _equal_priority_cross():
    # Rotate a centered, equal-arm cross by 45 degrees to form the AB1 X.
    arm, half = .185, .033
    cross = ((-half, -arm), (half, -arm), (half, -half), (arm, -half), (arm, half), (half, half),
             (half, arm), (-half, arm), (-half, half), (-arm, half), (-arm, -half), (-half, -half))
    diagonal = math.sqrt(.5)
    return tuple(((x-z)*diagonal, (x+z)*diagonal-.143) for x, z in cross)


def _centre_bend(points):
    centre_x = (min(x for x, _ in points) + max(x for x, _ in points)) / 2
    # The white field narrows upward. Size about its visual centre so the
    # high end of a curved symbol leaves a deliberate gap to either border.
    return tuple(((x-centre_x)*.90, (z+.145)*.90-.145) for x, z in points)


_SINGLE = _centre_bend(_single_bend())
_DOUBLE = _centre_bend(_double_bend())
_OUTLINES = {
    'A1A': _SINGLE,
    'A1B': tuple((-x, z) for x, z in reversed(_SINGLE)),
    'A1C': _DOUBLE,
    'A1D': tuple((-x, z) for x, z in reversed(_DOUBLE)),
    'AB1': _equal_priority_cross(),
    # AB2 gives the continuing road a wide stem, pointed top and notched base.
    'AB2': ((-.074, -.282), (0., -.241), (.074, -.282), (.074, -.114), (.161, -.114),
            (.161, -.061), (.074, -.061), (.074, .036), (0., .162), (-.074, .036),
            (-.074, -.061), (-.161, -.061), (-.161, -.114), (-.074, -.114)),
}


def outline(code):
    return _OUTLINES.get(code, ())

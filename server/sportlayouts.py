"""Centred, metre-scale scenery layouts for mapped outdoor sports facilities."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Marking:
    points: np.ndarray
    width: float
    material: str | None = None


@dataclass(frozen=True)
class Layout:
    length: float
    width: float
    lines: tuple[Marking, ...]
    equipment: tuple[dict, ...] = ()
    shape: str = 'rect'
    track_width: float = 0.


_ALIASES = {
    'association_football': 'soccer', 'football': 'soccer',
    'football_american': 'american_football', 'gridiron': 'american_football', 'americanfootball': 'american_football',
    'running': 'athletics', 'track': 'athletics', 'track_and_field': 'athletics',
    'baseball_softball': 'softball', 'beach_volleyball': 'beachvolleyball',
    'rugby_union': 'rugby', 'rugby_league': 'rugby',
    'fieldhockey': 'field_hockey',
    'five_a_side': 'futsal', 'multipurpose': 'multi', 'multisport': 'multi',
}


def canonical(sport):
    """Resolve common source spellings. Unknown values do not imply a particular sport."""
    key = str(sport or '').strip().lower().replace('-', '_').replace(' ', '_')
    resolved = _ALIASES.get(key, key)
    return resolved if resolved in _LAYOUTS or resolved == 'multi' else None


def _mark(points, width=.10):
    return Marking(np.asarray(points, dtype=np.float64), width)


def _rect(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _arc(x, y, radius, start=0., end=2. * math.pi, segments=32):
    a = np.linspace(start, end, segments + 1)
    return np.column_stack((x + radius * np.cos(a), y + radius * np.sin(a)))


def _uniform(length, width, official_length, official_width):
    s = min(1., length / official_length, width / official_width)
    return official_length * s, official_width * s, s


def _ends(kind, x, width=None):
    """Pairs face the playing area. The equipment front points along local +X."""
    dims = {'width': width} if width is not None else {}
    return tuple({'kind': kind, 'x': side * x, 'y': 0., 'yaw': yaw, **dims}
                 for side, yaw in ((-1., 0.), (1., math.pi)))


def _racket(sport, length, width):
    if sport == 'tennis':
        official = 23.77, (10.97 if width >= 9.1 else 8.23)
        service, alley = 6.40, (1.37 if width >= 9.1 else 0.)
    elif sport == 'padel':
        official = 20., 10.
        service, alley = 6.95, 0.
    else:
        official = 13.41, 6.10
        service, alley = 2.134, 0.
    length, court_width, s = _uniform(length, width, *official)
    x, y = length / 2., court_width / 2.
    service *= s
    singles = y - alley * s
    lines = [_mark(_rect(-x, x, -y, y), .06)]
    for side in (-1, 1):
        sx = side * service
        lines.append(_mark([(sx, -singles), (sx, singles)], .05))
        if sport == 'pickleball':
            lines.append(_mark([(sx, 0), (side * x, 0)], .05))
        else:
            lines.append(_mark([(side * .12 + sx, 0), (0, 0)], .05))
            if sport == 'tennis':
                lines.append(_mark([(side * (x - .11), 0), (side * x, 0)], .05))
    if alley:
        lines += [_mark([(-x, a), (x, a)], .05) for a in (-singles, singles)]
    net_width = min(width, court_width + (1.83 * s if sport == 'tennis' else 0.))
    return Layout(length, court_width, tuple(lines), ({'kind': f'{sport}_net', 'x': 0., 'y': 0., 'width': net_width},))


def _basketball(sport, length, width):
    half = length < 20.5
    length, width, s = _uniform(length - (0.55 if half else 1.1), width, 15. if half else 28., 15.)
    x, y = length / 2., width / 2.
    lines = [_mark(_rect(-x, x, -y, y), .055)]
    if not half:
        lines += [_mark([(0., -y), (0., y)], .055), _mark(_arc(0., 0., 1.80 * s), .055)]
    equipment = []
    for direction in ((1,) if half else (1, -1)):
        rim = -x + 1.575
        throw = -x + 5.80 * s
        key = 2.45 * s
        lateral, three = y - .90 * s, 6.75 * s
        start = math.asin(min(1., lateral / three))
        end = rim + three * math.cos(start)
        paths = ([(-x, -key), (throw, -key), (throw, key), (-x, key)],
                 _arc(throw, 0., 1.8 * s, -math.pi / 2., math.pi / 2., 20),
                 _arc(rim, 0., 1.30 * s, -math.pi / 2., math.pi / 2., 18),
                 [(-x, -lateral), (end, -lateral)], _arc(rim, 0., three, -start, start, 30),
                 [(end, lateral), (-x, lateral)])
        lines.extend(_mark(np.asarray(p) * (direction, 1.), .055) for p in paths)
        equipment.append({'kind': 'basketball_hoop', 'x': direction * (-x + 1.20), 'y': 0.,
                          'yaw': 0. if direction == 1 else math.pi})
    return Layout(length, width, tuple(lines), tuple(equipment))


def _soccer(sport, length, width):
    small = sport == 'futsal' or length < 50. or width < 31.
    length = min(length - (1.5 if small else 3.8), 42. if sport == 'futsal' else 105.)
    width = min(width, 25. if sport == 'futsal' else 68.)
    x, y = length / 2., width / 2.
    s = min(1., length / (36. if small else 90.), width / (20. if small else 48.))
    center = (3. if small else 9.15) * s
    lines = [_mark(_rect(-x, x, -y, y)), _mark([(0, -y), (0, y)]), _mark(_arc(0., 0., center))]
    lines.append(_mark([(-.10, 0.), (.10, 0.)], .15))
    for direction in (1., -1.):
        if small:
            paths = [_arc(-x, 0., 6. * s, -math.pi / 2., math.pi / 2., 24)]
            penalty = -x + 6. * s
        else:
            paths = [[(-x, -w * s), (-x + d * s, -w * s), (-x + d * s, w * s), (-x, w * s)]
                     for d, w in ((5.50, 9.16), (16.50, 20.16))]
            penalty = -x + 11. * s
            angle = math.acos(5.50 / 9.15)
            paths.append(_arc(penalty, 0., 9.15 * s, -angle, angle, 18))
        paths.append([(penalty - .10, 0.), (penalty + .10, 0.)])
        for side in (-1., 1.):
            paths.append(_arc(-x, side * y, 1. * s, -side * math.pi / 2., 0., 8))
        lines.extend(_mark(np.asarray(p) * (direction, 1.)) for p in paths)
    goal_width = (3. if small else 7.32) * s
    return Layout(length, width, tuple(lines), _ends('futsal_goal' if small else 'soccer_goal', x, goal_width))


_YARD_DIGITS = {
    '0': [(-.5, -.6), (.5, -.6), (.5, .6), (-.5, .6), (-.5, -.6)],
    '1': [(-.30, .35), (.04, .60), (.04, -.60)],
    '2': [(-.5, .6), (.5, .6), (.5, 0.), (-.5, -.05), (-.5, -.6), (.5, -.6)],
    '3': [(-.5, .6), (.5, .6), (.5, 0.), (-.30, 0.), (.5, 0.), (.5, -.6), (-.5, -.6)],
    '4': [(-.5, .6), (-.5, 0), (.5, 0), (.5, .6), (.5, -.6)],
    '5': [(.5, .6), (-.5, .6), (-.5, 0), (.5, 0), (.5, -.6), (-.5, -.6)],
}


def _american_football(sport, length, width):
    length, width, scale = _uniform(length - 4.5, width, 109.728, 48.768)
    x, y = length / 2., width / 2.
    yard = length / 120.
    lines = [_mark(_rect(-x, x, -y, y), .14)]
    for number in range(101):
        pos = (number - 50) * yard
        if number % 5 == 0:
            lines.append(_mark([(pos, -y), (pos, y)], .12 if number % 10 == 0 else .10))
        else:
            for lateral in (-2.82 * scale, 2.82 * scale):
                lines.append(_mark([(pos, lateral - .30 * scale), (pos, lateral + .30 * scale)], .10))
        if number and number < 100 and number % 10 == 0:
            label = str(min(number, 100 - number))
            for side in (-1., 1.):
                for digit, dx in zip(label, (-.83, .83)):
                    pts = (np.asarray(_YARD_DIGITS[digit]) + (dx, 0.)) * side * scale * 1.2
                    lines.append(_mark(pts + (pos, side * (y - 6. * scale)), .12))
    return Layout(length, width, tuple(lines), _ends('football_goalpost', x, 5.64 * scale))


def stadium(length, width):
    """Closed oval, with the same straight lengths when both axes shrink equally."""
    radius = width / 2.
    offset = max(0., (length - width) / 2.)
    right = _arc(offset, 0., radius, -math.pi / 2., math.pi / 2., 32)
    left = _arc(-offset, 0., radius, math.pi / 2., 3. * math.pi / 2., 32)
    return np.vstack((right, left, right[:1]))


def _athletics(sport, length, width, straight=False):
    lane_width = 1.22
    if straight:
        lanes = min(10, max(1, round(width / lane_width)))
        width = min(width, lane_width * lanes)
        x, y = length / 2., width / 2.
        lines = [_mark(_rect(-x, x, -y, y), .05)]
        for a in np.linspace(-y, y, lanes + 1)[1:-1]:
            lines.append(_mark([(-x, a), (x, a)], .05))
        for a in (-x + min(1.5, x * .15), x - min(2.5, x * .2)):
            lines.append(_mark([(a, -y), (a, y)], .055))
        return Layout(length, width, tuple(lines))
    width = min(width, length, 106.)
    length = min(length, 195.)
    lanes = min(8, max(2, int(width / 8.)))
    track_width = lanes * lane_width
    lines = [_mark(stadium(length - 2. * dx, width - 2. * dx), .055)
             for dx in lane_width * np.arange(lanes + 1)]
    straight_x = max(0., (length - width) / 2.)
    finish = straight_x * .80
    lines.append(_mark([(finish, -width / 2.), (finish, -width / 2. + track_width)], .065))
    if straight_x > 4.:
        for i in range(lanes):
            a = -straight_x * .6 + i * min(.85, straight_x / lanes)
            side = width / 2. - lane_width * i
            lines.append(_mark([(a, side - lane_width), (a, side)], .055))
    return Layout(length, width, tuple(lines), shape='stadium', track_width=track_width)


def _volleyball(sport, length, width):
    beach = sport == 'beachvolleyball'
    length, marked_width, s = _uniform(length, width, 16. if beach else 18., 8. if beach else 9.)
    x, y = length / 2., marked_width / 2.
    lines = [_mark(_rect(-x, x, -y, y), .05)]
    if not beach:
        lines.extend(_mark([(a, -y), (a, y)], .05) for a in (-3. * s, 0., 3. * s))
    return Layout(length, marked_width, tuple(lines),
                  ({'kind': 'volleyball_net', 'x': 0., 'y': 0., 'width': min(width, marked_width + 1.5 * s)},))


def _handball(sport, length, width):
    length, width, s = _uniform(length - 1.5, width, 40., 20.)
    x, y = length / 2., width / 2.
    lines = [_mark(_rect(-x, x, -y, y), .08), _mark([(0., -y), (0., y)], .05)]
    for direction in (-1., 1.):
        long_arc = _arc(-x, 0., 9. * s, -math.pi / 2., math.pi / 2., 44)
        lines.extend(_mark(long_arc[j:j + 2] * (direction, 1.), .05) for j in range(0, len(long_arc) - 1, 2))
        lines.append(_mark(_arc(-x, 0., 6. * s, -math.pi / 2., math.pi / 2., 22) * (direction, 1.), .06))
        lines.append(_mark([(direction * (-x + 7. * s), -.5 * s), (direction * (-x + 7. * s), .5 * s)], .05))
    return Layout(length, width, tuple(lines), _ends('handball_goal', x, 3. * s))


def _rugby(sport, length, width):
    length, width, s = _uniform(length, width, 120., 70.)
    x, y = length / 2., width / 2.
    lines = [_mark(_rect(-x, x, -y, y)), _mark([(0., -y), (0., y)])]
    for side in (-1., 1.):
        lines += [_mark([(side * d * s, -y), (side * d * s, y)]) for d in (28., 50.)]
        lines += [_mark([(side * 10. * s, j * s), (side * 10. * s, min(j + 4., 35.) * s)])
                  for j in range(-35, 35, 7)]
    return Layout(length, width, tuple(lines), _ends('rugby_goalpost', 50. * s, 5.6 * s))


def _baseball(sport, length, width):
    length, width = min(length, 156.), min(width, 152.)
    x, y = length / 2., width / 2.
    home = -.69 * x
    side = min(18.29 if sport == 'softball' else 27.43, y * 1.02, length * .36)
    diagonal = side / math.sqrt(2.)
    xline = home + min(y * .97, x - home)
    wide = xline - home
    lines = [_mark([(xline, -wide), (home, 0.), (xline, wide)], .10),
             _mark(_arc(home + diagonal * .87, 0., .8), .10)]
    for bx, by in ((home, 0.), (home + diagonal, diagonal), (home + 2. * diagonal, 0.), (home + diagonal, -diagonal)):
        radius = .20
        lines.append(_mark([(bx - radius, by), (bx, by - radius), (bx + radius, by), (bx, by + radius), (bx - radius, by)], .18))
    for side in (-1., 1.):
        a, b = sorted((side * .32, side * 1.45))
        lines.append(_mark(_rect(home - .85, home + 1., a, b), .075))
    backstop = {'kind': 'baseball_backstop', 'x': home - min(.11 * length, 6.5), 'y': 0.,
                'width': min(13., width * .45)}
    return Layout(length, width, tuple(lines), (backstop,), shape='diamond')


def _field_hockey(sport, length, width):
    length, width, s = _uniform(length - 1.5, width, 91.40, 55.0)
    x, y = length / 2., width / 2.
    lines = [_mark(_rect(-x, x, -y, y), .075), _mark([(0, -y), (0, y)], .075)]
    for direction in (-1, 1):
        lines.append(_mark([(direction * 22.9 * s, -y), (direction * 22.9 * s, y)], .075))
        lines.append(_mark(_arc(-x, 0., 14.63 * s, -math.pi / 2., math.pi / 2., 24) * (direction, 1.), .075))
    return Layout(length, width, tuple(lines), _ends('field_hockey_goal', x, 3.66 * s))


def _cricket(sport, length, width):
    length, width = min(length, 153.), min(width, length, 150.)
    lines = []
    for sign in (-1., 1.):
        bowling = sign * 10.06
        popping = sign * 8.84
        lines += [_mark([(bowling, -1.32), (bowling, 1.32)], .055),
                  _mark([(popping, -2.24), (popping, 2.24)], .055)]
        lines += [_mark([(popping, y), (bowling + sign * 1.8, y)], .055) for y in (-1.32, 1.32)]
    return Layout(length, width, tuple(lines), shape='stadium')


_LAYOUTS = {
    'tennis': (_racket, 17., 6.), 'padel': (_racket, 15., 6.), 'pickleball': (_racket, 9., 4.2),
    'basketball': (_basketball, 8., 6.), 'soccer': (_soccer, 23., 12.), 'futsal': (_soccer, 18., 10.),
    'american_football': (_american_football, 45., 22.), 'athletics': (_athletics, 22., 13.),
    'volleyball': (_volleyball, 12., 6.), 'beachvolleyball': (_volleyball, 12., 6.),
    'handball': (_handball, 21., 10.), 'rugby': (_rugby, 50., 25.),
    'baseball': (_baseball, 32., 25.), 'softball': (_baseball, 26., 22.),
    'field_hockey': (_field_hockey, 40., 20.), 'cricket': (_cricket, 50., 32.),
}


def layout(sport, length, width, *, straight=False):
    """Fit sport markings in the available rectangle with X as the playing direction.

    Only athletics accepts a straight course. Unknown sports and undersize footprints have no markings.
    """
    sport = canonical(sport)
    if sport is None or sport == 'multi' or not math.isfinite(length) or not math.isfinite(width):
        return None
    if sport == 'athletics' and straight:
        return _athletics(sport, length, width, straight=True) if length >= 12. and width >= 1.0 else None
    builder, min_length, min_width = _LAYOUTS[sport]
    if length < min_length or width < min_width:
        return None
    return builder(sport, length, width)

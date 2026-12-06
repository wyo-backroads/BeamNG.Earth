"""Cast-iron lighting for pedestrian spaces in historic French city centres."""

import math


VERSION = 'fr-ornate-lamps-v1'
GROUP = 'fr_ornate_lantern'
HEIGHT = 5.2
HEAD = (0., 0., 4.27)
BOXES = ((-.242, -.242, -.026, .242, .242, .902),
         (-.121, -.121, .867, .121, .121, 4.192),
         (-.273, -.273, 4.149, .273, .273, HEIGHT))
MIN_WALK = 2.6
ROAD_CLASSES = frozenset(('primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street'))

# Centre and reach around historic civic streets. The walk/clearance tests still apply in these areas.
CENTRES = (
    (48.8557, 2.3471, 3400.),    # Paris
    (45.7634, 4.8338, 1550.),    # Lyon
    (44.8420, -.5743, 1650.),    # Bordeaux
    (48.5824, 7.7493, 1100.),    # Strasbourg
    (47.2147, -1.5568, 1150.),   # Nantes
    (43.6044, 1.4436, 1250.),    # Toulouse
    (50.6370, 3.0638, 1100.),    # Lille
    (43.6097, 3.8780, 1000.),    # Montpellier
    (49.4430, 1.0941, 1000.),    # Rouen
    (48.6936, 6.1833, 1050.),    # Nancy
    (47.3216, 5.0415, 1000.),    # Dijon
    (47.3944, .6849, 1050.),     # Tours
    (43.9503, 4.8055, 900.),     # Avignon
    (47.9965, .1973, 950.),      # Le Mans
    (43.4915, -1.4753, 850.),    # Bayonne
)


def districts(frame, box):
    """Project only the city cores that could reach the tile, with a small curb halo."""
    if frame is None:
        return ()
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic((x0 + x1) / 2., (y0 + y1) / 2., 0.)
    reach = math.hypot(x1 - x0, y1 - y0) / 2. + 12.
    lon_m = 111000. * math.cos(math.radians(float(lat)))
    return tuple((*frame.geodetic_to_enu(a, b, 0.)[:2], radius) for a, b, radius in CENTRES
                 if math.hypot((lat-a)*111000., (lon-b)*lon_m) < radius + reach)


def in_centre(centres, x, y):
    return any((x-a)**2 + (y-b)**2 <= radius**2 for a, b, radius in centres)


def wide_walk(spec, walk):
    """A lit urban road's attached sidewalk has room for the post and a walking lane."""
    return (spec.urban and spec.cls in ROAD_CLASSES and spec.kind in ('paved', 'cobble')
            and not spec.link and not walk.get('median') and not walk.get('detached')
            and not walk.get('roundabout_curb') and walk.get('w', 0.) >= MIN_WALK)

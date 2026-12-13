"""Enclosed galleries over divided motorways and their mapped abutment buildings."""
import numpy as np

import mapgeom
import frservicebuildings as kit

CLEARANCE = 6.5


def _crosses(ring, centre, axis, lines):
    """Distinct transverse carriageways through the span. Ignore duplicate cells, ramps and splits."""
    import buildings as b

    offsets = []
    normal = np.array([-axis[1], axis[0]])
    for path in lines:
        for p, q in zip(path[:-1], path[1:]):
            along = (q - p) @ normal
            if abs(along) < max(.001, .75 * np.linalg.norm(q - p)):
                continue
            u = ((centre - p) @ normal) / along
            if 0. <= u <= 1.:
                point = p + u * (q - p)
                if b._inside(ring, point):
                    offsets.append((point - centre) @ axis)
    return offsets and max(offsets) - min(offsets) >= 6.


def _joined(outline, wing):
    """Two shared corners on an edge, with a tolerance for rounded Overture coordinates."""
    import buildings as b

    on = b._edge_dist(outline, np.vstack([wing, wing[0]])) < .8
    return bool(np.any(on & np.roll(on, -1) & (np.linalg.norm(outline - np.roll(outline, -1, axis=0), axis=1) > 2.)))


def _candidates(frame, box, layers, skip):
    """Whole outlines from the halo before per-tile ownership. No canopies or inferred ML roofs."""
    import buildings as b

    x, y, r, t = box
    seen = {}
    for f in layers:
        if not isinstance(f, mapgeom.Features) or not len(f.kind) or 'height' not in f.attrs:
            continue
        h = f.attrs['height']
        cx, cy = f.outer_centres(frame)
        for i in np.flatnonzero((h >= 7.5) & (h <= 27.) & (cx > x - 100.) & (cx < r + 100.)
                                & (cy > y - 100.) & (cy < t + 100.)):
            key = f.ids[i]
            if (key in skip or key in seen or ('class' in f.attrs and str(f.attrs['class'][i]) not in kit.ACCEPT)
                    or ('src_dataset' in f.attrs and f.attrs['src_dataset'][i] != 'OpenStreetMap')):
                continue
            parts = f.parts(i)
            if len(parts) == 1 and len(parts[0]) == 1:
                ring = b.clean_ring(mapgeom.enu_rings(f, frame, [parts[0][0]])[0] - (x, y))
                if ring is not None:
                    seen[key] = ring
    return seen


def plans(frame, box, layers, roads, areas, skip):
    """Require full service sites on opposite sides, commercial evidence and a physical crossing.
    Keep the same IDs at all LODs. No freestanding columns are placed in the road corridor.
    """
    import buildings as b

    sites = [s for s in areas if s['kind'] == 'services' and set(s['icons']) & {'food', 'shop', 'coffee'}]
    if len(sites) < 2 or not roads:
        return {}
    x, y, r, t = box
    shapes = _candidates(frame, box, layers, skip)
    if not shapes:
        return {}
    lines = b.road_lines(frame, roads, x, y, size=max(r - x, t - y), classes={'motorway'},
                         margin=100., skip_sub={'link'})
    matches = {}
    for key, ring in shapes.items():
        c, u, length, width = b.oriented_box(ring)
        if not (10. <= length <= 85. and 1.6 <= width <= .45 * length and _crosses(ring, c, u, lines)):
            continue
        ends = [next((site['osm_site'] for site in sites
                      if b._inside(site['ring'], c + (x, y) + sign * u * (length + 6.))), None)
                for sign in (-1, 1)]
        if None in ends or ends[0] == ends[1]:
            continue
        matches[key] = 'gallery'
        # Connected side blocks serve as the supports. Propagate at most one
        # extra bay, and only through buildings with a shared facade.
        fringe = [ring]
        for _ in range(2):
            more = []
            for k, wing in shapes.items():
                if k in matches or not any(_joined(other, wing) for other in fringe):
                    continue
                if (any(b._inside(site['ring'], wing.mean(0) + (x, y)) for site in sites)
                        and b.road_through(wing, lines) < 1.):
                    matches[k] = 'lobby'
                    more.append(wing)
            fringe = more
    return matches


def fit(spec, attrs, frame, origin, elev, gmax, areas):
    import buildings as b

    role = attrs['_fr_aire']
    if role == 'gallery':
        c, u, hl, hw = b.oriented_box(spec.ring)
        v = np.array([-u[1], u[0]])
        # Corner samples alone miss a crowned motorway. Probe the full
        # bounding slab at <=2 m intervals on the physics ground.
        a, d = np.meshgrid(np.linspace(-hl, hl, int(np.ceil(hl)) + 1),
                           np.linspace(-hw, hw, int(np.ceil(hw)) + 1))
        probes = c + a.reshape(-1, 1) * u + d.reshape(-1, 1) * v
        ground, = b._ground_up(frame, *origin, elev, [probes])
        high = max(gmax, float(np.max(ground[np.isfinite(ground)], initial=gmax)))
        spec.min_h = max(spec.min_h, CLEARANCE + high - gmax)
        kit._apply(spec, kit.Fit((role,), None), max(3.2, attrs['_fr_aire_height'] - spec.min_h), attrs)
    elif spec.min_h <= .5:
        old = kit._facility(spec.ring, str(attrs.get('class') or ''), areas, origin)
        profile = kit.Fit((role,) + (old.uses if old else ()), old.forecourt if old else None)
        kit._apply(spec, profile, float(attrs['height']), attrs)

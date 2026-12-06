"""Open motorway closure booms at the two Millau bridge approaches."""
import numpy as np

import exitsigns
import frmillau
import frsignshoulder
import furniture
import geotiles
import signmesh as sm
import signplacement


# The south gate node sits on the carriageway, between the two hinges.
# OSM n1701002593 / w361682131, © OpenStreetMap contributors, ODbL 1.0.
SOUTH = (44.0674935, 3.0250494)
# Inferred southbound station at the same approach distance from its abutment.
NORTH = (44.09252443, 3.02097569)
SITES = (('millau-south-closure', SOUTH, 361682131, 1, 'mapped'),
         ('millau-north-closure', NORTH, 472304184, -1, 'inferred'))
STATION_OFFSETS = (0., -4., 4., -9., 9., -15., 15., -25., 25., -35., 35.)
BASE_CLEARANCE = .52
MEDIAN_CLEARANCE = .24
OUTER_SETBACKS = (.9, 1.3, .65, 1.7, 2.25, 2.9, 3.8)
MEDIAN_SETBACKS = (.35, .25, .45, .65, .85, 1.1, 1.4, 1.65)


def _xy(frame, location):
    return np.asarray(frame.geodetic_to_enu(*location, 0.)[:2])


def near(frame):
    return abs(frame.lat0 - 44.08) <= .09 and abs(frame.lon0 - 3.02) <= .12


def _approach(point, way, north, roads, way_ids):
    feature = frmillau.FEATURE_IDS[1 if north > 0 else 0]
    matches = []
    for fid, spec, line, lon in roads:
        mapped = way_ids.get(fid) or exitsigns._way_id(fid)
        if (spec.cls != 'motorway' or spec.kind != 'paved' or spec.link or not spec.oneway
                or spec.dir not in (-1, 1) or len(line) < 2):
            continue
        if mapped != way and feature not in (frmillau.source_feature(fid), frmillau.source_feature(mapped)):
            continue
        hit = exitsigns._nearest(point, [(fid, spec, line, lon)])
        if hit[0] <= 8. and hit[7][1] * spec.dir * north >= .86:
            matches.append(hit)
    return min(matches, key=lambda hit: (hit[0], str(hit[1])), default=None)


def _mounts(hit, frame, elev, ground, pavement, rails, obstacles, occupied):
    _, _, spec, line, segment, fraction, _, _ = hit
    arc = furniture._arclen(line)
    station = arc[segment] + fraction * (arc[segment + 1] - arc[segment])
    outer = None
    for offset in STATION_OFFSETS:
        at = station + spec.dir * offset
        if not 1. <= at <= arc[-1] - 1.:
            continue
        p, tangent = furniture._at(line, np.array([at]))
        centre, travel = p[0], tangent[0] * spec.dir
        right = np.array([travel[1], -travel[0]])
        pair = []
        for side in (1., -1.):
            clearance = BASE_CLEARANCE if side > 0. else MEDIAN_CLEARANCE
            setbacks = OUTER_SETBACKS if side > 0. else MEDIAN_SETBACKS
            for verge in setbacks:
                foot = centre[:2] + side * right * (spec.width / 2. + verge)
                if (not pavement.clear(foot, clearance) or not rails.clear(foot, clearance)
                        or not obstacles.clear(foot, clearance)
                        or any(np.linalg.norm(foot - other) < 1.4 for other in occupied)):
                    continue
                probes = np.array([foot, foot - .54 * clearance * travel, foot + .54 * clearance * travel,
                                   foot + .54 * clearance * side * right])
                heights = (frsignshoulder._heights(frame, elev, probes) if ground is None else
                           np.broadcast_to(ground(*probes.T), (len(probes),)))
                if (np.isfinite(heights).all() and abs(heights[0] - centre[2]) <= 1.8
                        and np.ptp(heights) <= .48):
                    pair.append((side, np.r_[foot, heights[0]]))
                    break
        if len(pair) == 2:
            return travel, pair
        if outer is None and pair and pair[0][0] > 0.:
            outer = travel, pair
    return outer


def _draw(mesh, foot, travel, side):
    mesh.transform(foot, travel)
    if side > 0.:
        mesh.box(sm.METAL, (0., 0., .08), (.32, .30, .08))
        mesh.box(sm.WHITE, (.11, .02, .53), (.21, .19, .39))
    else:
        # The narrow divider has an integral pedestal rather than a side cabinet.
        mesh.box(sm.METAL, (0., 0., .08), (.15, .14, .08))
        mesh.box(sm.WHITE, (0., 0., .53), (.13, .12, .39))
    mesh.box(sm.METAL, (0., .0, .74), (.12, .13, .61))
    # Both arms stand open; each white and red section is solid on all four sides.
    for stripe in range(14):
        mesh.box(sm.RED if stripe % 2 else sm.WHITE, (0., .0, 1.03 + (stripe + .5) * .32),
                 (.050, .047, .16))
    mesh.box(sm.BLACK, (0., -.055, 1.68), (.15, .090, .143))
    mesh.rect(sm.METAL, .281, .242, 1.68, -.167, .023)
    mesh.rect(sm.BLACK, .252, .214, 1.68, -.172, .016)
    mesh.panel_body(.320, .320, 4.69, .160, face_y=-.074, back_y=-.012)
    mesh.rect(sm.RED, .298, .298, 4.69, -.077, .149)
    for height in (4.12, 5.08):
        mesh.box(sm.BLACK, (0., -.041, height), (.057, .073, .060))
        mesh.rect(sm.YELLOW, .077, .077, height, -.120, .0385)


def _display(frame, elev, ground, mesh, gate, travel, contexts, occupied):
    right = np.array([travel[1], -travel[0]])
    for advance in (6., 9., 12., -6., -9.):
        for offset in (1., 1.65, 2.4):
            point = gate[:2] + advance * travel + offset * right
            if (any(not context.clear(point, .76) for context in contexts)
                    or any(np.linalg.norm(point - other) < 1.65 for other in occupied)):
                continue
            samples = np.stack((point, point - .48 * right, point + .48 * right))
            heights = (frsignshoulder._heights(frame, elev, samples) if ground is None else
                       np.broadcast_to(ground(*samples.T), (len(samples),)))
            if (not np.isfinite(heights).all() or abs(heights[0] - gate[2]) > 1.8
                    or np.ptp(heights) > .48):
                continue
            foot = np.r_[point, heights[0]]
            mesh.transform(foot, travel)
            mesh.box(sm.METAL, (0., 0., 1.05), (.057, .06, 1.08))
            mesh.box(sm.METAL, (0., 0., 2.14), (.68, .102, .52))
            mesh.box(sm.BLACK, (0., -.095, 2.14), (.62, .017, .46))
            return foot
    return None


def add(frame, box, roads, way_ids, elev, ground, mesh, *, decks=(), rings=(), guardrails=(),
        obstacles=None, occupied=()):
    if not near(frame):
        return []
    sites = [(name, point, way, north, source) for name, pin, way, north, source in SITES
             if geotiles.box_owns(box, *(point := _xy(frame, pin)))]
    if not sites:
        return []
    from frlocaldirections import barrier_context

    pavement = signplacement.pavement([(sp.width / 2., line) for _, sp, line, _ in roads]
                                       + [(half, line) for line, half in decks], rings)
    rails = barrier_context(guardrails)
    obstacles = obstacles if obstacles is not None else signplacement.Context()
    result = []
    for name, point, way, north, source in sites:
        hit = _approach(point, way, north, roads, way_ids)
        if hit is None or (fit := _mounts(hit, frame, elev, ground, pavement, rails, obstacles, occupied)) is None:
            continue
        travel, pair = fit
        for side, foot in pair:
            _draw(mesh, foot, travel, side)
            result.append({'kind': 'millau-closure-gate', 'site': name, 'source': source, 'pos': foot.tolist(),
                           'into': travel.tolist(), 'side': 'outer' if side > 0. else 'median'})
        board = _display(frame, elev, ground, mesh, pair[0][1], travel, (pavement, rails, obstacles), occupied)
        if board is not None:
            result.append({'kind': 'millau-closure-display', 'site': name, 'source': source, 'pos': board.tolist(),
                           'into': travel.tolist(), 'side': 'outer'})
    return result


def hide_replaced_gate(frame, points, signs):
    """Drop the generic lift gate when its approach-specific equipment was drawn."""
    if not any(row.get('site') == SITES[0][0] and row.get('kind') == 'millau-closure-gate'
               for _, records in signs for row in records):
        return points
    anchor = _xy(frame, SOUTH)
    return [p for p in points if p[2] != 'lift_gate' or np.linalg.norm(np.asarray(p[:2]) - anchor) > 4.]

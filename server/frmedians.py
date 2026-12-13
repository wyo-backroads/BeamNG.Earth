"""French town medians and concrete dividers on opposing motorway connectors."""

from collections import defaultdict

import numpy as np

import dnp
import frrouterefs
import furniture


VERSION = 'fr-medians-2-opposing-links'
CLASSES = {'trunk', 'primary', 'secondary', 'tertiary'}
PAIR_MIN_M = 18.
PAIR_GAP_M = (1.0, 16.)
RESERVE_MARGIN_M = 2.5


def _eligible(spec):
    speed = spec.kmh
    return (spec.cls in CLASSES and spec.kind == 'paved' and not spec.link and not spec.mountain
            and ((speed is None and spec.urban) or (speed is not None and 20. <= speed <= 70.)))


def _identity(feature, i):
    attributes = feature.attrs
    name = ' '.join(str(attributes['name'][i]).casefold().split()) if 'name' in attributes else ''
    refs = frrouterefs.compact([str(attributes[key][i]) for key in ('osm_ref', 'ref') if key in attributes])
    return ({('name', name)} if name not in ('', 'none', 'nan') else set()) | {('ref', ref) for ref in refs}


def paired_index(paths, seen, excluded):
    """Index opposed carriageways that have a shared mapped route or street name."""
    identities, groups = {}, defaultdict(list)
    for fid, spec, line, _ in paths:
        if (fid in excluded or fid not in seen or not _eligible(spec) or not spec.oneway or spec.dir not in (-1, 1)
                or len(line) < 2 or spec.width < max(2.9, 2.6*(spec.lanes or 1))):
            continue
        if fid not in identities:
            identities[fid] = _identity(*seen[fid][:2])
        mapped = identities[fid]
        if not mapped:
            continue
        lo, hi = line[:, :2].min(0), line[:, :2].max(0)
        row = fid, spec, line, lo, hi
        for token in mapped:
            groups[token].append(row)
    return identities, groups


def paired_bands(fid, spec, pts, index):
    """Check the actual pavement gap, directions and running levels along each curb."""
    import roads

    identities, groups = index
    tokens = identities.get(fid)
    if not tokens:
        return []
    bounds = np.r_[pts[:, :2].min(0)-30., pts[:, :2].max(0)+30.]
    adjacent = {id(row): row for token in sorted(tokens) for row in groups[token]
                if row[0] != fid and np.all(row[3] <= bounds[2:]) and np.all(row[4] >= bounds[:2])}
    if not adjacent:
        return []
    points = roads.densify(pts, spacing=2.0)
    if len(points) < 2:
        return []
    arc = furniture._arclen(points)
    _, tangent = furniture._at(points, arc)
    direction = spec.dir*tangent
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    gap = np.full(len(points), np.inf)
    for _, other, line, _, _ in adjacent.values():
        beside, other_tangent = furniture._at(line, furniture._project(line, points[:, :2]))
        delta = beside[:, :2]-points[:, :2]
        width = dnp.vecdot(delta, normal) - (spec.width+other.width)/2.
        valid = ((dnp.vecdot(direction, other_tangent)*other.dir <= -.93)
                 & (np.abs(dnp.vecdot(delta, direction)) <= 1.)
                 & (np.abs(points[:, 2]-beside[:, 2]) <= .85)
                 & (PAIR_GAP_M[0] <= width) & (width <= PAIR_GAP_M[1]))
        gap[valid] = np.minimum(gap[valid], width[valid])
    runs = []
    sections = np.flatnonzero(np.diff(np.r_[False, np.isfinite(gap), False])).reshape(-1, 2)
    for a, b in sections:
        if arc[b-1]-arc[a] < PAIR_MIN_M:
            continue
        widths = gap[a:b]
        band = min(roads.MEDIAN_CURB_W, widths.min()/2.-.17)
        if widths.max() <= roads.MEDIAN_SLAB_M:
            band = widths.min()/2.-.17
        run = roads.offset_polyline(points[a:b], spec.dir*(spec.width/2.+band/2.))
        runs.append((band, run))
    return runs


def reserve_width(spec, feature, i, tags):
    """A physical OSM divider on a measured two-lane road can be rendered in place."""
    import roads

    if (not _eligible(spec) or spec.oneway or spec.lanes != 2 or spec.median
            or not tags or tags.get('divider') != 'median'
            or roads._osm(feature, 'lanes', i, 2., 2.) != 2.
            or roads.parking_width(spec) > .01 or abs(roads.driving_offset(spec)) > .04):
        return 0.
    # The tag must describe this whole source section, rather than just one
    # way in an Overture segment assembled from several ways.
    parts = roads.lane_tag_parts(feature, i)
    if (len(parts) != 1 or parts[0][2] is None or parts[0][0] > .001 or parts[0][1] < .999
            or (parts[0][3] or {}).get('divider') != 'median'):
        return 0.
    if any(tags.get(key) for key in ('placement', 'placement:forward', 'placement:backward', 'turn:lanes',
                                    'turn:lanes:forward', 'turn:lanes:backward', 'turn:lanes:both_ways',
                                    'bus:lanes', 'bus:lanes:forward', 'bus:lanes:backward', 'psv:lanes', 'busway')):
        return 0.
    if any(str(tags.get(key, expected)) != expected for key, expected in (
            ('lanes:forward', '1'), ('lanes:backward', '1'), ('lanes:both_ways', '0'))):
        return 0.
    mapped = roads._osm(feature, 'width', i, 6.8, 12.)
    if mapped is None:
        return 0.
    drive, count = roads.lane_layout(spec)
    width = min(.80, mapped-6.2, drive-6.2)
    return width if count == 2 and width >= .60 else 0.


def french_sections(frame, run, width, index):
    """A raised band's full footprint must stay in France when border data is available."""
    import roads

    points = roads.densify(run, spacing=2.)
    if len(points) < 2:
        return []
    sides = [roads.offset_polyline(points, side*width/2.) for side in (-1, 1)]
    xy = np.vstack((points, *sides))[:, :2]
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.)
    covered = np.asarray(index.codes_at(np.c_[lat, lon])) == 'FR'
    return roads._runs_outside(points, ~covered.reshape(3, len(points)).all(axis=0))


# Synthetic shoulders can overlap on tightly paired connectors. Keep the complete
# running width, the 11 cm half-stripe and a margin on each side of the stock wall.
LINK_EDGE_KEEP_M = .15
LINK_MAX_GAP_M = 2.7


class DividedLink(tuple):
    """A four-field roads_out row with a verified physical reserve, for medians only."""


def connector_context(row, seen):
    """A painted separator is not a barrier. Only accept a two-way link whose entire measured
    source provides a physical divider and space for one full lane in each direction."""
    import franceroads
    import roads

    fid, spec, _, _ = row
    if (fid not in seen or spec.cls not in ('motorway', 'trunk') or spec.kind != 'paved'
            or not franceroads.enabled(spec) or spec.lanes != 2 or spec.width < 8.2 or roads.has_sidewalks(spec)):
        return row
    feature, i = seen[fid][:2]
    parts = roads.lane_tag_parts(feature, i)
    if (len(parts) != 1 or parts[0][0] > .001 or parts[0][1] < .999 or parts[0][2] is None
            or roads._osm(feature, 'width', i, 8.2, 13.) is None):
        return row
    tags = parts[0][3] or {}
    if (tags.get('divider') not in ('barrier', 'median')
            or any(tags.get(k) for k in ('placement', 'turn:lanes', 'turn:lanes:forward', 'turn:lanes:backward'))
            or any(str(tags.get(k, v)) != v for k, v in (('lanes:forward', '1'), ('lanes:backward', '1'),
                                                         ('lanes:both_ways', '0')))):
        return row
    return DividedLink(row)


def _link_lines(paths):
    import franceroads
    import roads

    for row in paths:
        fid, spec, path = row[:3]
        if spec is None or len(path) < 2:
            continue
        if isinstance(row, DividedLink):
            # Feed the existing native pairing kernel two lane axes, leaving the rendered
            # road, its grading, its markings and the navigation graph intact.
            end = furniture._arclen(path)[-1] - 6.
            if end > 6.:
                line = franceroads.segment(path, 6., end)
                for side in (-1, 1):
                    axis = roads.offset_polyline(line, -side * 2.25)
                    yield fid, spec._replace(dir=side), axis[:, :2], None, 3.6
                continue
        protected = 0.
        if (spec.link and spec.oneway and spec.dir in (-1, 1) and spec.kind == 'paved'
                and franceroads.freeway_link(spec) and franceroads.enabled(spec) and not roads.has_sidewalks(spec)):
            drive, lanes = franceroads.paint_layout(spec)
            if 1 <= lanes <= 2 and drive >= 3.2 * lanes:
                protected = drive + 2. * LINK_EDGE_KEEP_M
        yield fid, spec, np.asarray(path, np.float64)[:, :2], None, protected


def connector_rows(frame, roads_near, box, elev, mapped, widened, french_ground):
    """Pair links separately so a ramp cannot partner with a through road. Use the stock
    3 m concrete sections with the verge rail stride for a continuous inside bend."""
    import euguardrails
    import guardrails
    import medians
    from geotiles import box_owns
    from droprails import _ground

    if not euguardrails.enabled() or not any(sp and sp.link and sp.france for _, sp, *_ in roads_near):
        return []
    lines = list(_link_lines(roads_near))
    if sum(row[4] > 0 for row in lines) < 2:
        return []
    modules = medians._modules(lines, box, False, 'FR', mapped, getattr(elev, 'content_bands', None),
                               LINK_MAX_GAP_M, guardrails.MODULE_STEP_M)
    if len(modules):
        mid = (modules[:, 2:4]+modules[:, 4:6])/2.
        modules = modules[box_owns(box, *mid.T)]
    if widened and len(modules):
        modules = medians._clear_widened(modules, widened)
    if not len(modules):
        return []
    # Both lanes and the base must share one support surface. Measure transverse grade
    # locally at the wall as well as checking for split levels on either side.
    a, b = modules[:, 2:4], modules[:, 4:6]
    mid = (a+b)/2.
    normal = np.c_[b[:, 1]-a[:, 1], a[:, 0]-b[:, 0]]
    normal /= dnp.norm(normal, axis=1)[:, None]
    probes = np.concatenate((a, b, mid, mid+normal*.5, mid-normal*.5, mid+normal*2., mid-normal*2.))
    z = french_ground(probes) if french_ground is not None else _ground(frame, elev, probes)
    start, end, base, right, left, lane_a, lane_b = np.split(z, 7)
    usable = ((np.abs(lane_a-lane_b) < medians.FR_SPLIT_DROP_M)
              & (np.abs(base-(lane_a+lane_b)/2.) < medians.FR_CENTRE_STEP_M)
              & (np.abs(base-(start+end)/2.) < .1) & (np.abs(right-left) <= .15))
    usable &= euguardrails._french_stations(frame, np.c_[mid, base])
    if not usable.any():
        return []
    selected = modules[usable]
    rows = np.asarray(medians.fast._ef.median_rows(selected, start[usable], end[usable]))
    # The native concrete module follows the grade on its Y axis. Fit its X
    # axis to crossfall too, preserving the reversed basis of the start cap.
    across = rows[:, 8:11]
    along = rows[:, 11:14]
    across[:, 2] = (right-left)[usable] * np.where(selected[:, 1] == 1., -1., 1.)
    up = np.cross(across, along)
    up /= dnp.norm(up, axis=1)[:, None]
    rows[:, 14:17] = up
    rows[:, 8:11] = np.cross(along, up)
    return rows.tolist()

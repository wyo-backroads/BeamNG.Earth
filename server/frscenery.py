"""French scenery boards anchored to documented features and directed roads."""
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import dnp
import exitsigns
import frmillau_signs
import inferredsigns
import signlayout
import signplacement
import signroads
import signshards


DATA = Path(__file__).with_name('data') / 'fr_scenery_sites.json'
REVIEWED_A40 = DATA.with_name('fr_scenery_a40.json')
ARDIERE_DATA = DATA.with_name('fr_scenery_a6.json')
NATIONAL_DATA = DATA.with_name('fr_scenery_national.json.gz')
RIVER_DATA = DATA.with_name('fr_scenery_rivers.json')
HALO_M = 155.
RELOCATION_M = (0., -18., 18., -36., 36., -54., 54.)
REGIONAL_OFFSETS_M = (0., 18., 36., 54., 78., 102., 126.)
REGIONAL_REVIEW_M = 240.
RIVER_REVIEW_M = 350.
ROAD_CLASSES = (*exitsigns.MAIN_CLASSES, *exitsigns.EXPRESSWAY_CLASSES)
NAMED = {'tourist', 'river', 'viaduct', 'regional_welcome'} | frmillau_signs.KINDS
FACILITIES = {'escape_ramp', 'truck_inspection', 'pull_over'}
KINDS = NAMED | FACILITIES | {'crosswind', 'emergency_shoulder'}


@lru_cache(maxsize=1)
def _catalogue():
    tiles = defaultdict(list)
    digest = hashlib.sha256(b'fr-scenery-v5')
    seen = set()
    for path in (DATA, REVIEWED_A40, ARDIERE_DATA, NATIONAL_DATA, RIVER_DATA, frmillau_signs.DATA):
        try:
            content = path.read_bytes()
            data = json.loads(gzip.decompress(content) if path.suffix == '.gz' else content)
            if data['format'] != 1:
                continue
            for row in data['sites']:
                lon, lat = row['point']
                if row['kind'] in KINDS and row.get('source') and row['id'] not in seen:
                    if row['kind'] == 'river' and path in (NATIONAL_DATA, RIVER_DATA):
                        row = dict(row, inferred=True)
                    tiles[signshards.tile(lat, lon)].append(row)
                    seen.add(row['id'])
        except (OSError, ValueError, TypeError, KeyError, EOFError):
            continue
        digest.update(content)
    return digest.hexdigest()[:16] if seen else None, dict(tiles)


def version():
    import frregionborders
    import frrivercrossings

    return _catalogue()[0], frregionborders.version(), frrivercrossings.VERSION


def records(frame, box, halo=HALO_M):
    """Fetch only nearby entries from the bundled catalogue."""
    tiles = _catalogue()[1]
    if not tiles:
        return []
    x0, y0, x1, y1 = box
    h = halo
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-h, x0-h, x1+h, x1+h]),
                                        np.array([y0-h, y1+h, y0-h, y1+h]), 0.)
    west, east, south, north = float(min(lon)), float(max(lon)), float(min(lat)), float(max(lat))
    xa, ya = signshards.tile(north, west)
    xb, yb = signshards.tile(south, east)
    return [row for x in range(xa, xb + 1) for y in range(ya, yb + 1)
            for row in tiles.get((x, y), ()) if west <= row['point'][0] <= east and south <= row['point'][1] <= north]


def _road(frame, site, point, axis, pavements):
    """Match the indexed way, or a single replacement ribbon along the surveyed approach."""
    road_fid = site.get('road_fid')
    ways = set(site.get('road_ids', ()))
    trace = exitsigns._xy(frame, site['approach']) if len(site.get('approach', ())) >= 3 else None
    exact, aligned = [], []
    for i in exitsigns._near_rows(pavements, point, 22.):
        row = pavements[i]
        fid, spec, _, _ = row
        if spec.link:
            continue
        if road_fid is not None:
            if str(fid) != road_fid:
                continue
            matched = True
        else:
            if spec.cls not in ROAD_CLASSES:
                continue
            matched = exitsigns._way_id(fid) in ways
            if not spec.oneway and (not matched or spec.cls == 'motorway'):
                continue
        near = exitsigns._nearest(point, [row])
        if near is None or near[0] > 16.:
            continue
        direction = near[7] * spec.dir if spec.oneway else exitsigns._travel(near, axis)
        if dnp.dot(direction, axis) < .87:
            continue
        candidate = near, direction, row[3]
        if matched:
            exact.append(candidate)
        elif trace is not None and near[0] <= 2.5 and all(exitsigns._nearest(p, [row])[0] <= 2.5 for p in trace):
            aligned.append(candidate)
    if exact:
        return min(exact, key=lambda item: (item[0][0], str(item[0][1])))
    if len(aligned) == 1:
        return aligned[0]
    return None


def _facility_matches(frame, site, near, axis, left_hand):
    """A directional facility belongs on the driver's signed side, close to its recorded approach."""
    if site['kind'] not in FACILITIES:
        return True
    if site['kind'] == 'pull_over' and not any(
            source.get('tags', {}).get('highway') == 'emergency_bay' for source in site['source']):
        return False
    feature = site.get('feature_point')
    if feature is None:
        return False
    q, = exitsigns._xy(frame, [feature])
    if site['kind'] == 'escape_ramp':
        import furniture

        _, fid, spec, line, k, t, _, tangent = near
        junction = exitsigns._nearest(q, [(fid, spec, line, 0.)])
        if junction is None or junction[0] > 4.:
            return False
        j, u = junction[4:6]
        arc = furniture._arclen(line)
        start = arc[k] + t*(arc[k+1] - arc[k])
        end = arc[j] + u*(arc[j+1] - arc[j])
        # The surveyed feature is the shared split node. Compare road stations so a curve
        # before the ramp cannot put that node on the wrong side of the sign's tangent.
        return 0. < (end-start)*np.sign(dnp.dot(axis, tangent)) <= 900.
    delta = q - near[6]
    forward = dnp.dot(delta, axis)
    right = np.array([axis[1], -axis[0]]) * (-1. if left_hand else 1.)
    lateral = dnp.dot(delta, right)
    return 0. <= forward <= 900. and -2. <= lateral <= 180.


def _position(frame, site, box, elev, chunks, left_hand, occupied, pavement, barriers, match, footprints=None,
              region_at=None):
    import euguardrails
    import frmotorway_layout
    import frscenery_signs as art
    import frsignshoulder
    import furniture

    near, travel, road_width = match
    _, _, _, line, segment, t, _, tangent = near
    kind, legend = site['kind'], site.get('name', '')
    entering = site['region_codes'][-1] if region_at is not None else None
    detail, distance = site.get('detail', ''), site.get('distance_m')
    if kind in frmillau_signs.KINDS:
        width, height = frmillau_signs.size(kind, legend)
    else:
        width, height = art.size(kind, legend, detail=detail, distance_m=distance)
    if width <= 0. or height <= 0.:
        return None
    post_offsets = (0.,) if width <= 2. else (-.30, .30)
    polyline = line[:, :2]
    arc = furniture._arclen(line)
    seed = arc[segment] + t * (arc[segment + 1] - arc[segment])
    sign_dir = 1 if dnp.dot(travel, tangent) > 0 else -1
    offsets = (0.,) if distance is not None else RELOCATION_M
    if site.get('region_codes'):
        limit = site.get('max_advance_m', REGIONAL_OFFSETS_M[-1])
        offsets = tuple(d for d in REGIONAL_OFFSETS_M if d <= limit)
    elif kind == 'regional_welcome':
        offsets = tuple(d for d in offsets if d >= 0.)
    elif kind in FACILITIES:
        offsets = tuple(d for d in offsets if d <= 0.)
    side = -1 if left_hand else 1
    radius = width / 2. + .48
    for offset in offsets:
        at = seed + sign_dir * offset
        if not 0. <= at <= arc[-1]:
            continue
        points, tangents = furniture._at(polyline, np.array([at]))
        road, direction = points[0], tangents[0] * sign_dir
        if dnp.dot(travel, direction) < .82 or exitsigns._on_deck(road, chunks, 2.):
            continue
        if region_at is not None and region_at(road) != entering:
            continue
        across = np.array([direction[1], -direction[0]])
        edge = frmotorway_layout.lane_edge(near, road_width, across * side)
        for verge in (2.25, 1.35, .80, 3.5, 5.25, 7.25):
            centre = road + across * side * (edge + width / 2. + verge)
            if not (box[0] <= centre[0] < box[2] and box[1] <= centre[1] < box[3]):
                continue
            if not pavement.clear(centre, radius) or exitsigns._on_deck(centre, chunks, radius):
                continue
            if footprints is not None and not footprints.clear(centre, radius):
                continue
            if region_at is not None and region_at(centre) != entering:
                continue
            feet = [centre + across * width * fraction for fraction in post_offsets]
            if not all(barriers.clear(foot, .30) for foot in feet):
                continue
            support = frsignshoulder.supports(frame, elev, road, centre, direction, width, post_offsets)
            if support is None:
                continue
            ground, bases, bottom = support
            sign = dict(id=site['id'], kind=kind, legend=legend, detail=detail, distance_m=distance,
                        centre=(*map(float, centre), ground), travel=direction, road_point=road,
                        width=width, height=height, bottom=bottom, post_offsets=post_offsets, bases=bases)
            if euguardrails.country_at(frame, sign['centre']) == 'FR' and not any(
                    signlayout.overlap(sign, other, clearance=3.) for other in occupied):
                return sign
    return None


def _reviewed_crossing(name, near, travel, reviewed):
    """Keep a catalogued board on its directed approach when it covers the crossing."""
    fid, point = near[1], near[6]
    way = exitsigns._way_id(fid)
    right = np.array([travel[1], -travel[0]])
    for legend, other_fid, q, direction in reviewed:
        delta = q - point
        if name != legend or dnp.dot(direction, travel) < .87 or dnp.norm(delta) > REGIONAL_REVIEW_M:
            continue
        if fid == other_fid or (way is not None and way == exitsigns._way_id(other_fid)):
            return True
        if abs(dnp.dot(delta, right)) <= 4.:
            return True
    return False


def _river_priority(frame, sites):
    """Resolve duplicate river boards before terrain relocation and tile ownership."""
    from frdestinations import key

    def river_name(site):
        name = key(site.get('name', ''))
        first, _, last = name.partition(' ')
        return last if first in ('L', 'LE', 'LA', 'LES') and last else name

    def is_millau_tarn(site):
        # Both bridgehead plaques already carry Le Tarn. Only retire the separate
        # river board attached to this exact bridge, not other Tarn crossings.
        lon, lat = site.get('feature_point', site['point'])
        if river_name(site) != 'TARN' or not (44.068 <= lat <= 44.092 and 3.019 <= lon <= 3.027):
            return False
        import frmillau

        return any(frmillau.applies(source.get('feature', '')) for source in site.get('source', ()))

    rivers = [dict(site, ways=site.get('road_ids', ())) for site in sites
              if site['kind'] == 'river' and not is_millau_tarn(site)]
    preferred = inferredsigns.prioritized(
        frame, rivers, distance=RIVER_REVIEW_M, lateral=12.,
        family=river_name)
    return {site['id'] for site in preferred}


def _local_rivers(frame, box, context, chunks, md, left_hand, catalogued):
    import frrivercrossings

    records = [site for site in catalogued if 'feature_point' in site]
    points = exitsigns._xy(frame, [site['feature_point'] for site in records]) if records else ()
    selected = []
    for site in frrivercrossings.records(frame, box, context, chunks, md, left_hand):
        p, = exitsigns._xy(frame, [site['feature_point']])
        if not any(inferredsigns.directed_conflict(p, site['travel'], q, other['travel'], distance=28., lateral=9.)
                   for other, q in zip(records, points)):
            selected.append(site)
    return selected


def placements(frame, context, box, elev, chunks=(), left_hand=False, occupied=(), md=None, *, sites=None):
    """Share clearance decisions with neighboring tiles, then give each sign one owner."""
    from dem import DemUnavailable
    from frtollsites import _mapped_barriers, local_decks
    import revisit

    if sites is None:
        import frregionborders

        sites = records(frame, box)
        crossings = frregionborders.records(frame, box, context, left_hand)
        if crossings:
            sites = [site for site in sites if site['kind'] != 'regional_welcome']
            sites.extend(site for site in records(frame, box, HALO_M + REGIONAL_REVIEW_M)
                         if site['kind'] == 'regional_welcome')
            sites.extend(crossings)
        if chunks or any(site['kind'] == 'river' and site.get('inferred') for site in sites):
            from highwaysigns import _optional_french

            sites = [site for site in sites if site['kind'] != 'river']
            rivers = [site for site in records(frame, box, HALO_M + RIVER_REVIEW_M) if site['kind'] == 'river']
            sites.extend(rivers)
            sites.extend(_optional_french('mapped river crossings', _local_rivers, [],
                                          frame, box, context, chunks, md, left_hand, rivers))
    river_ids = _river_priority(frame, sites)
    ordered = sorted(sites, key=lambda row: (bool(row.get('inferred')), bool(row.get('region_codes')),
                                             row['kind'] not in FACILITIES,
                                             str(row['id'])))
    if not ordered:
        return []
    selected, seen, reviewed = [], set(), []
    extra = np.array([-1., -1., 1., 1.])
    area = np.asarray(box) + extra * HALO_M
    review_area = area + extra * REGIONAL_REVIEW_M
    footprints = None
    region_at = None
    if any(site.get('region_codes') for site in ordered):
        import frregionborders

        region_at = frregionborders.region_lookup(frame, box)
    for site in ordered:
        kind = site['kind']
        if (kind not in KINDS or site['id'] in seen or not site.get('source')
                or (kind == 'river' and site['id'] not in river_ids)
                or (kind in NAMED and not site.get('name'))):
            continue
        seen.add(site['id'])
        point, = exitsigns._xy(frame, [site['point']])
        axis = np.asarray(site['travel'], float)
        norm = float(dnp.norm(axis))
        generated = bool(site.get('region_codes'))
        site_area = review_area if kind == 'regional_welcome' and not generated else area
        if not .98 <= norm <= 1.02 or np.any(point < site_area[:2]) or np.any(point >= site_area[2:]):
            continue
        axis /= norm
        lon_lat = np.asarray([site['point']])
        pavements = context.pavements(frame, lon_lat, left_hand)
        match = _road(frame, site, point, axis, pavements)
        if match is None or not _facility_matches(frame, site, match[0], match[1], left_hand):
            continue
        if generated and _reviewed_crossing(site['name'], match[0], match[1], reviewed):
            continue
        nearby = (*chunks, *local_decks(frame, context, lon_lat))
        pavement = signplacement.Context(exitsigns._outlines(pavements))
        local_area = (*point, *point)
        reach = 155. if generated else 90.
        barriers = _mapped_barriers(md, frame, [point], search_box=np.asarray(local_area) + extra * reach)
        try:
            if generated and footprints is None and hasattr(md, 'cell'):
                import buildings

                footprints = signplacement.Context(buildings.near_rings(frame, SimpleNamespace(box=area), None,
                                                                        md, margin=8.))
            sign = _position(frame, site, site_area, elev, nearby, left_hand, (*occupied, *selected),
                             pavement, barriers, match, footprints if generated else None,
                             region_at if generated else None)
        except DemUnavailable:
            revisit.fault(here=True)
            continue
        if sign is not None:
            selected.append(sign)
            if kind == 'regional_welcome' and not generated:
                reviewed.append((site['name'], match[0][1], sign['road_point'], sign['travel']))
    return [sign for sign in selected if signlayout.owns(box, sign)]


def mesh(placed, origin):
    import frscenery_signs as art
    import signmesh as sm

    shape = sm.Mesh(origin)
    for sign in placed:
        if sign['kind'] in frmillau_signs.KINDS:
            frmillau_signs.draw(shape, sign)
            continue
        art.draw(shape, sign['kind'], sign['centre'], sign['travel'], legend=sign['legend'], detail=sign['detail'],
                 distance_m=sign['distance_m'], bottom=sign['bottom'], post_z=sign['bases'],
                 post_offsets=sign['post_offsets'])
    if not shape.t:
        return None
    return (np.asarray(shape.p), np.asarray(shape.t), np.asarray(shape.uv),
            getattr(shape, 'materials', sm.MATERIALS), np.asarray(shape.tm))

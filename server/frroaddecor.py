"""French motorway gantries, lane signals and variable-message signs."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from numbers import Real
from pathlib import Path
import unicodedata

import numpy as np

import dnp
import exitsigns
import frsigndecks
import inferredsigns
import signlayout
import signmesh as sm
import signplacement
import signshards
import throughsigns

DATA = Path(__file__).with_name('data') / 'fr_motorway_decor.json'
VMS_DATA = DATA.with_name('fr_vms_sites.json')
GANTRY_GAP_M = 36.
GANTRY_CONTEXT_M = GANTRY_GAP_M + 60.
INFERRED_GAP_M = 150.
INFERRED_LATERAL_M = 8.
INFERRED_APPROACH_M = 18.
SHARED_SPAN_M = 40.
DISPLAY_SEARCH_M = 144.
DISPLAY_SIGHT_M = 146.
HALO_M = DISPLAY_SEARCH_M + GANTRY_CONTEXT_M
DISPLAY_STATIONS = (0., -16., -32., -54., -78., -106., -144., 22., 42.)
LANE_STATIONS = (0., -12., 12., -24., 24., -40., 40.)
DISPLAY_ARM_M = 16.
DISPLAY_WIDTH_M = 5.40
DISPLAY_HEIGHT_M = 1.40
DISPLAY_COLUMNS = 7
DISPLAY_ROWS = 3
LED_AMBER = 'bne_fr_toll_amber'
LED_RED = 'bne_fr_toll_red'
LED_SEAM = 'bne_fr_toll_black_mark'
SCENERY_MESSAGES = (
    ('GARDEZ VOS', 'DISTANCES'),
    ('ATTACHEZ VOS', 'CEINTURES'),
    ('RESTEZ VIGILANTS',),
    ('PENSEZ A FAIRE', 'UNE PAUSE'),
)
SAFETY_MESSAGES = (
    *SCENERY_MESSAGES,
    ('RESPECTEZ LES', 'LIMITATIONS'),
    ('UNE PAUSE', 'TOUTES LES 2 H'),
)
TUNNEL_MESSAGES = (
    ('EN TUNNEL', 'ALLUMEZ VOS FEUX'),
    ('EN TUNNEL', 'GARDEZ VOS', 'DISTANCES'),
)
BRIDGE_MESSAGES = (
    ('PAR VENT FORT', 'REDUISEZ', 'VOTRE VITESSE'),
    ('GARDEZ VOS', 'DISTANCES'),
    ('PAR TEMPS DE PLUIE', 'LEVEZ LE PIED'),
)


@lru_cache(maxsize=1)
def _vms_catalogue():
    try:
        raw = VMS_DATA.read_bytes()
        data = json.loads(raw)
        if data['format'] == 1 and isinstance(data['sites'], list):
            required = {'id', 'point', 'way', 'travel'}
            sites = (row for row in data['sites'] if isinstance(row, dict) and required <= row.keys())
            return tuple(dict(row, display=True) for row in sites), hashlib.sha256(raw).hexdigest()[:16]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return (), None


@lru_cache(maxsize=1)
def version():
    import frspeedgantries

    try:
        data = DATA.read_bytes()
    except OSError:
        data = b''
    return (hashlib.sha256(b'fr-motorway-decor-13\0' + data).hexdigest()[:16], frspeedgantries.version(),
            _vms_catalogue()[1])


@lru_cache(maxsize=1)
def index():
    import frspeedgantries

    try:
        rows = json.loads(DATA.read_text(encoding='utf-8'))['gantries']
    except (OSError, ValueError, KeyError):
        rows = []
    mapped = {row['id']: row for row in rows}
    for row in _vms_catalogue()[0]:
        if (original := mapped.get(row['id'])) is not None:
            ways = sorted({original['way'], row['way'], *original.get('ways', ()), *row.get('ways', ())})
            message = row.get('message') or original.get('message')
            row = dict(original, **row)
            row.update(point=original['point'], way=original['way'], travel=original['travel'], ways=ways,
                       message=message)
        mapped[row['id']] = row
    by_tile = defaultdict(list)
    for row in [*mapped.values(), *frspeedgantries.rows()]:
        lon, lat = row['point']
        by_tile[signshards.tile(lat, lon)].append(row)
    return dict(by_tile)


def records(frame, box):
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.asarray([x0, x1, x0, x1]) + [-HALO_M, HALO_M, -HALO_M, HALO_M],
                                        np.asarray([y0, y0, y1, y1]) + [-HALO_M, -HALO_M, HALO_M, HALO_M], 0.)
    west, east, south, north = min(lon), max(lon), min(lat), max(lat)
    xa, ya = signshards.tile(north, west)
    xb, yb = signshards.tile(south, east)
    by_tile = index()
    return [row for x in range(xa, xb+1) for y in range(ya, yb+1) for row in by_tile.get((x, y), ())
            if west <= row['point'][0] <= east and south <= row['point'][1] <= north]


def competes(gantry, other):
    """Avoid a second span beside an existing support over the same roadway."""
    centre = np.asarray(gantry['centre'][:2])
    travel = np.asarray(gantry['travel'])
    right = np.array([travel[1], -travel[0]])
    delta = np.asarray(other['centre'][:2]) - centre
    if dnp.dot(delta, delta) > dnp.sq(GANTRY_CONTEXT_M):
        return False
    # A raised shoulder arm is also a guide in the driver's view.
    # Span-only competition previously missed these completely.
    if (other.get('fr_advance_arm') or (other.get('panels') and 'display' not in other) or other.get('interchange')) and 'travel' in other:
        if dnp.dot(travel, other['travel']) > .91:
            edge = max((abs(p.get('offset', 0.))+.5*p['width'] for p in other.get('panels', ())),
                       default=.5*other.get('width', 0.))
            lateral = dnp.dot(delta, right)
            span = gantry.get('span', gantry['poles'])
            if (min(span)-edge-2. < lateral < max(span)+edge+2.
                    and abs(dnp.dot(delta, travel)) < min(90., 55.+edge*4.)):
                return True
    if not other.get('poles'):
        return False
    forward = np.asarray(other['travel'])
    across = np.array([forward[1], -forward[0]])
    span = gantry.get('span', gantry['poles'])
    ends = delta + np.asarray(other.get('span', other['poles']))[:, None]*across
    stations = dnp.matmul(ends, travel)
    lanes = dnp.matmul(ends, right)
    gap = GANTRY_GAP_M if abs(dnp.dot(travel, forward)) >= .85 else 12.
    return (stations.min() < gap and stations.max() > -gap and
            lanes.min() < max(span)+.45 and lanes.max() > min(span)-.45)


def _preferred_rows(frame, rows):
    rows = tuple(rows)
    yield from (row for row in rows if not row.get('inferred'))
    inferred = sorted((row for row in rows if row.get('inferred')),
                      key=lambda row: (-row.get('inference_priority', 0), row['id']))
    if not inferred:
        return
    gap = dict(distance=INFERRED_GAP_M, lateral=INFERRED_LATERAL_M)
    displays = {row['id'] for row in inferredsigns.prioritized(
        frame, (row for row in rows if row.get('display')), **gap)}
    lanes = {row['id'] for row in inferredsigns.prioritized(
        frame, (row for row in rows if not row.get('display') or row.get('lane_control') or row.get('lane_speeds')),
        mapped_blocks=lambda row: row.get('support') not in ('pole', 'roadside'), **gap)}
    for row in inferred:
        display, lane = row['id'] in displays, row['id'] in lanes
        if not (display or lane):
            continue
        if row.get('display') and not display:
            row = dict(row, display=False)
        if not lane and (row.get('lane_control') or row.get('lane_speeds')):
            row = dict(row, lane_control=0, lane_speeds=())
        yield row


def _bridge_sightline(chunks, seed):
    """Protect the sight lines to displays mounted beside ground carriageways."""
    segments = []
    reach = DISPLAY_SIGHT_M + DISPLAY_SEARCH_M + 15.
    for chunk in chunks:
        if not chunk.get('deck'):
            continue
        line = np.asarray(chunk.get('n', ()), float)
        if len(line) >= 2:
            half_width = float(chunk.get('w', 0.)) / 2 + .7
            if np.all(line[:, :2].min(0)-half_width <= seed+reach) and np.all(line[:, :2].max(0)+half_width >= seed-reach):
                segments.append((half_width, line))
    return signplacement.pavement(segments) if segments else None


def _source_decks(frame, context, match):
    """All candidate clearances use the same mapped bridge set on either side of a tile seam."""
    around = getattr(context, 'around', None)
    if around is None:
        return None
    import roads

    _, _, near, travel, _ = match
    xy = near[6] + np.array([-(DISPLAY_SIGHT_M + DISPLAY_SEARCH_M), 0., DISPLAY_STATIONS[-1]])[:, None] * travel
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.)
    feats = around(np.column_stack((lon, lat)))
    if feats is None:
        return None
    cache_key = (frame.lat0, frame.lon0, frame.h0)
    cache = feats.__dict__.setdefault('_fr_display_decks', {})
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    decks = []
    for i, spec in enumerate(roads.bridge_specs(feats)):
        if spec is None:
            continue
        for ring in roads.bridge_parts(feats, i):
            if len(ring) >= 2:
                points = np.column_stack(frame.geodetic_to_enu(ring[:, 1], ring[:, 0], 0.))
                decks.append({'deck': True, 'n': points, 'w': spec.width})
    with context.lock:
        if len(cache) >= 4 and cache_key not in cache:
            cache.pop(next(iter(cache)), None)
        return cache.setdefault(cache_key, decks)


def _readable(sightline, match, destination=None):
    _, _, near, travel, width = match
    xy = near[6]
    right = np.array([travel[1], -travel[0]])
    eye = xy - DISPLAY_SIGHT_M * travel
    # Allow sight from either side of the approach as well as its centre.
    target = xy if destination is None else destination
    return all(sightline.visible(eye + right*width*offset, target, .18) for offset in (-.23, 0., .23))


def _message(row, *, on_bridge=False):
    """Keep source text, or assign fixed French safety advice to a message cabinet."""
    lines = row.get('message')
    if isinstance(lines, str):
        lines = lines.splitlines()
    if isinstance(lines, (list, tuple)):
        message = tuple(line[:18] for line in map(sm.clean, lines[:3]) if line)
        if message:
            return message
    if not row.get('display'):
        return ()
    messages = SAFETY_MESSAGES
    if row.get('tunnel_approach'):
        messages = TUNNEL_MESSAGES
    elif on_bridge:
        messages = BRIDGE_MESSAGES
    # A sign retains its message when placement shifts or tiles are rebuilt.
    bucket = hashlib.blake2s(str(row['id']).encode('ascii'), digest_size=2).digest()
    return messages[int.from_bytes(bucket, 'big') % len(messages)]


def _stations(seed, pavements, direction, ways, classes, offsets):
    yield seed
    if len(offsets) < 2:
        return
    _, fid, (_, _, spec, line, i, t, at, _), travel, width = seed
    lengths = dnp.norm(np.diff(line[:, :2], axis=0), axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    start = arc[i] + lengths[i]*t
    seen = {tuple(np.round(at, 3))}
    for offset in offsets[1:]:
        station = start + (spec.dir or 1)*offset
        if 0. <= station <= arc[-1]:
            j = min(len(lengths)-1, int(np.searchsorted(arc, station, side='right'))-1)
            if lengths[j] < 1e-6:
                continue
            frac = (station-arc[j])/lengths[j]
            delta = line[j+1, :2]-line[j, :2]
            point, tangent = line[j, :2]+frac*delta, delta/lengths[j]
            near = (0., fid, spec, line, j, frac, point, tangent)
            match = (0., fid, near, tangent*(spec.dir or 1), width)
        else:
            point = seed[2][6]+travel*offset
            match = throughsigns._candidate(pavements, point, direction, ways, exact=True, classes=classes)
        if match is None or match[0] > 10. or dnp.dot(match[3], travel) < .65:
            continue
        key = tuple(np.round(match[2][6], 3))
        if key not in seen:
            seen.add(key)
            yield match


def _cantilever(frame, row, match, pavements, box, elev, decks, mapped_point, left_hand):
    """A single clear shoulder footing can carry the board when two poles won't fit."""
    _, _, (_, _, _, line, _, _, at, _), travel, width = match
    if not (box[0] <= at[0] < box[2] and box[1] <= at[1] < box[3]):
        return None
    across = np.array([travel[1], -travel[0]])
    cross = exitsigns._outline(line, width)
    intervals = exitsigns._spans(cross, at, travel, across)
    lane = next(((lo, hi) for lo, hi in intervals if lo <= 0. <= hi), None)
    if lane is None:
        return None
    lateral = float(dnp.dot(mapped_point-at, across))
    side = -1 if left_hand else 1
    roadside = row.get('support') == 'roadside'
    if (roadside or row.get('support') == 'pole') and (lateral < lane[0]-.5 or lateral > lane[1]+.5):
        side = -1 if lateral < 0 else 1
    half = DISPLAY_WIDTH_M/2
    panel = dict(width=DISPLAY_WIDTH_M, height=DISPLAY_HEIGHT_M, offset=0.)
    if getattr(match[2][2], 'deck', False):
        support = frsigndecks.supports(match, decks, DISPLAY_HEIGHT_M+1., side=side)
        if support is None:
            return None
        poles, bases, z, bottom = support
        if roadside:
            centre = at + across*poles[0]
            return dict(id=row['id'], centre=[*map(float, centre), z], travel=travel.tolist(),
                        poles=[0.], bases=bases, bottom=bottom, span=(-half, half), fr_deck=True, roadside=True,
                        panels=[panel])
        return dict(id=row['id'], centre=[*map(float, at), z], travel=travel.tolist(),
                    poles=poles, bases=bases, bottom=bottom, cantilever=True,
                    span=(min(-half, poles[0]), max(half, poles[0])),
                    panels=[panel], fr_deck=True)
    polygons = exitsigns._outlines(pavements)
    edge = lane[1] if side > 0 else -lane[0]
    distances = (half+.85, half+1.8, half+3., 7.) if roadside else (1.5, 2.5, 3.5, 5., 7.)
    mapped_setback = abs(lateral)-edge
    if roadside and half+.5 <= mapped_setback <= 8.:
        distances = (mapped_setback, *distances)
    for distance in distances:
        foot = side*(edge+distance)
        if abs(foot) > DISPLAY_ARM_M:
            continue
        q = at + across*foot
        if not exitsigns._clear(q, .7, polygons) or exitsigns._on_deck(q, decks, .8):
            continue
        if roadside:
            footprint = q + np.linspace(-half, half, 7)[:, None]*across
            if any(not exitsigns._clear(p, .48, polygons) or exitsigns._on_deck(p, decks, .65)
                   for p in footprint):
                continue
            lat, lon, _ = frame.enu_to_geodetic(footprint[:, 0], footprint[:, 1], 0.)
            terrain = frame.geodetic_to_enu(lat, lon, elev(lat, lon))[2]
            base = float(terrain[len(terrain)//2])
            bottom = max(base+2.35, float(np.max(terrain))+.65)
            if np.isfinite(terrain).all() and bottom-base <= 6.:
                return dict(id=row['id'], centre=[*map(float, q), base], travel=travel.tolist(),
                            poles=[0.], bases=[base], bottom=bottom, span=(-half, half), roadside=True,
                            panels=[panel])
            continue
        span = (min(-half, foot), max(half, foot))
        road = throughsigns._span_road_z(frame, pavements, at, travel, span, elev, decks)
        if road is None:
            return None
        base = exitsigns._ground_z(frame, elev, q)
        datum = exitsigns._ground_z(frame, elev, at)
        bottom = max(road+6., base+.6)
        if np.isfinite([base, datum, bottom]).all() and bottom-base <= 12.:
            return dict(id=row['id'], centre=[*map(float, at), datum], travel=travel.tolist(),
                        poles=[foot], bases=[base], bottom=bottom, span=span, cantilever=True,
                        panels=[panel])
    return None


def lane_positions(match, count):
    spec = match[2][2]
    width = match[4]
    drive_width = min(width, spec.drive_width or count*3.55)
    paint_offset = spec.drive_offset if spec.paint_offset is None else spec.paint_offset
    half_shoulder = (width-drive_width)/2
    centre = float(np.clip(-(spec.dir or 1)*paint_offset, -half_shoulder, half_shoulder))
    return tuple(centre + (i+.5-count/2)*drive_width/count for i in range(count))


def _speed_kmh(value):
    if isinstance(value, Real) and not isinstance(value, bool) and 5 <= value <= 130:
        return int(round(value))
    return None


def lane_speeds(spec, count, values=(), *, inferred=False, tunnel_approach=False):
    """Fill lane-head readings from the matched carriageway and French class limits.

    An inferred site's candidate readings need to agree with the fitted road's
    mapped limit. A surveyed gantry can show a lower setting than the road limit.
    """
    if not count:
        return ()
    posted = _speed_kmh(spec.kmh)
    if spec.cls == 'motorway':
        fallback = posted or (110 if tunnel_approach else 130)
    elif spec.cls == 'trunk':
        fallback = posted or (90 if tunnel_approach else 110)
    else:
        fallback = posted or 80
    speeds = tuple(_speed_kmh(value) for value in values)
    if len(speeds) != count or (inferred and posted and any(v is not None and v != posted for v in speeds)):
        return (fallback,) * count
    return tuple(value or fallback for value in speeds)


def _verified_wide_span(pavements, match, poles):
    """A wider frame may clear a closely paired motorway, with no third road under it."""
    left, right = poles
    if right-left > SHARED_SPAN_M:
        return False
    _, fid, near, heading, _ = match
    at, spec = near[6], near[2]
    across = np.array([heading[1], -heading[0]])
    parent = fid.split('~lanes', 1)[0]
    outlines = exitsigns._outlines(pavements)
    opposite = []
    for i in exitsigns._near_rows(pavements, at, max(-left, right)):
        row = pavements[i]
        if row[0].split('~lanes', 1)[0] == parent:
            continue
        if any(lo < right and hi > left for lo, hi in exitsigns._spans(outlines[i], at, heading, across)):
            opposite.append(row)
    if len({row[0].split('~lanes', 1)[0] for row in opposite}) != 1:
        return False
    for row in opposite:
        other = row[1]
        if (other.cls != spec.cls or other.link or other.deck or not other.oneway or not other.dir
                or other.kind != 'paved' or not 2 <= (other.lanes or 0) <= 6):
            return False
    points = at + np.asarray([-INFERRED_APPROACH_M, 0., INFERRED_APPROACH_M])[:, None]*heading
    for point in points:
        nearest = exitsigns._nearest(point, opposite)
        if nearest is None:
            return False
        delta = nearest[6]-point
        if (dnp.dot(nearest[7]*nearest[2].dir, heading) > -.95 or abs(dnp.dot(delta, heading)) > 2.
                or not -26. <= dnp.dot(delta, across) <= -6.):
            return False
    return True


def plan(frame, row, context, box, elev, chunks=(), left_hand=False, *, occupied=(), lights=None):
    """Try clear stations on the mapped carriageway before dropping a display."""
    point = row['point']
    q, = exitsigns._xy(frame, [point])
    direction = np.asarray(row['travel'], float)
    ways = tuple(row.get('ways', (row['way'],)))
    classes = (exitsigns.MAIN_CLASSES + exitsigns.EXPRESSWAY_CLASSES
               if row.get('expressway') else exitsigns.MAIN_CLASSES)
    pavements = frsigndecks.pavements(context.pavements(frame, np.asarray([point]), left_hand), chunks)
    seed = throughsigns._candidate(pavements, q, direction, ways, exact=True, classes=classes)
    raw_speeds = row.get('lane_speeds')
    if not isinstance(raw_speeds, (list, tuple)):
        raw_speeds = ()
    controls = min(6, max(0, int(row.get('lane_control', len(raw_speeds)))))
    clearance = row.get('clearance_m')
    if not isinstance(clearance, (float, int)) or not 3. <= clearance <= 6.5:
        clearance = None
    display = bool(row.get('display')) and clearance is None
    inferred = bool(row.get('inferred'))
    support = row.get('support')
    single_carriageway = bool(row.get('single_carriageway'))
    offset = row.get('display_offset_m') if display and single_carriageway else None
    face_offset = float(offset) if isinstance(offset, Real) and np.isfinite(offset) else 0.
    lane_station = bool(controls or clearance is not None or support == 'box')
    local_search = lane_station or inferred or single_carriageway
    offsets = LANE_STATIONS if local_search else DISPLAY_STATIONS if display else (0.,)
    if seed is None or seed[0] > (9. if local_search else 24.):
        if len(offsets) < 2 or len(ways) < 2:
            return None
        # A VMS on a mapped bridge can lose the deck way from the generated ground ribbons.
        # Only adjacent, direction-verified source ways in the catalogue may rescue its station.
        seed = next((match for offset in offsets[1:]
                     if (match := throughsigns._candidate(pavements, q+direction*offset, direction, ways,
                                                        exact=True, classes=classes)) is not None
                     and match[0] <= 10.), None)
        if seed is None:
            return None
    elevated = getattr(seed[2][2], 'deck', False)
    if support == 'auto':
        support = ('hoop' if elevated else 'box') if controls else 'gantry'
    elif display and support is None and not controls and not row.get('heads'):
        _, _, near, heading, width = seed
        lateral = dnp.dot(q-near[6], (heading[1], -heading[0]))
        if abs(lateral) > width/2+1.:
            support = 'roadside'
    mapped_decks = _source_decks(frame, context, seed) if (display or lane_station) and not elevated else None
    decks = chunks if mapped_decks is None else mapped_decks
    sightline = _bridge_sightline(decks, seed[2][6]) if display and not lane_station and not elevated else None
    obj = dict(id=row['id'], through=dict(main_ids=ways, fr_bundled=True))
    panel = (dict(width=DISPLAY_WIDTH_M, height=DISPLAY_HEIGHT_M) if display else dict(width=3., height=1.2))
    count = int(row.get('heads', 0))
    mounts = ('span', 'cantilever') if display and not (lane_station or single_carriageway) and support != 'hoop' else ('span',)
    if display and support in ('pole', 'roadside'):
        mounts = ('cantilever',)
    if support == 'hoop' and not elevated:
        return None
    if inferred and row.get('allow_wide_span') and support == 'box' and not (elevated or left_hand):
        mounts += ('wide',)
    for mount in mounts:
        for match in _stations(seed, pavements, direction, ways, classes, offsets):
            at, heading = match[2][6], match[3]
            if dnp.norm(at-q) > (max(LANE_STATIONS) + 4. if local_search else DISPLAY_SEARCH_M):
                continue
            if support != 'roadside' and sightline is not None and not _readable(sightline, match):
                continue
            station_controls = controls
            _, _, spec, line, i, t, _, _ = match[2]
            if inferred:
                lanes = spec.lanes or 0
                if (not 2 <= lanes <= 6 or not spec.dir or spec.kind != 'paved'
                        or bool(spec.deck) != elevated or dnp.dot(heading, direction) < .90):
                    continue
                _, lengths, stations = exitsigns._station_data(line)
                station = stations[i] + lengths[i]*t
                if min(station, stations[-1]-station) < INFERRED_APPROACH_M:
                    continue
                if controls:
                    station_controls = lanes
            station_speeds = lane_speeds(spec, station_controls, raw_speeds, inferred=inferred,
                                        tunnel_approach=bool(row.get('tunnel_approach')))
            positions = lane_positions(match, station_controls or 2) if station_controls or clearance is not None else ()
            display_x = face_offset
            panels = [dict(panel, offset=display_x)]
            if lane_station:
                panels = [dict(width=3., height=2.9, offset=0.)]
                if station_controls:
                    panels = [dict(width=positions[-1]-positions[0]+1.15, height=2.9,
                                   offset=(positions[0]+positions[-1])/2)]
                if display:
                    if row.get('display_side') == 'right':
                        display_x = max(0., positions[-1] if positions else 0.) + .92 + DISPLAY_WIDTH_M/2
                    panels.append(dict(width=DISPLAY_WIDTH_M, height=2.9, offset=display_x))
                elif support == 'hoop' and not inferred and not any(speed is not None for speed in station_speeds):
                    panels.append(dict(width=6.50, height=2.9, offset=0.))
            left = min(p.get('offset', 0.)-p['width']/2 for p in panels)
            right = max(p.get('offset', 0.)+p['width']/2 for p in panels)
            face = dict(centre=at, travel=heading, poles=(left, right))
            if support != 'roadside' and any(competes(face, other) for other in occupied):
                continue
            if mount == 'cantilever':
                result = _cantilever(frame, dict(row, support=support), match, pavements, box, elev, decks, q,
                                     left_hand)
            else:
                result = throughsigns._assembly(frame, obj, pavements, at, heading, box, elev,
                                               decks, None, branch_panels=panels, match=match, check_span=True,
                                               panel_offsets=lane_station or bool(display_x),
                                               single_carriageway=(lane_station or single_carriageway) and mount != 'wide')
                if mount == 'wide' and result is not None:
                    if not _verified_wide_span(pavements, match, result['poles']):
                        continue
                    result['fr_shared_span'] = True
            if (result is None or not np.isfinite([*result['bases'], result['bottom']]).all()
                    or result['bottom'] - min(result['bases']) > 15.
                    or any(competes(result, other) for other in occupied)):
                continue
            if result.get('roadside') and sightline is not None:
                if not _readable(sightline, match, np.asarray(result['centre'][:2])):
                    continue
            heads = min(8, 2 + 2*count) if count > 0 and mount != 'cantilever' else 0
            message = _message(row, on_bridge=spec.deck) if display else ()
            result.update(display=display, heads=heads, road_width=match[4], message=message,
                          display_x=display_x, display_pictogram=row.get('display_pictogram'),
                          lane_control=station_controls, lane_positions=positions,
                          lane_speeds=station_speeds, support=support, hoop=support == 'hoop', clearance_m=clearance,
                          inferred=inferred)
            if lights is None or lights.clear(result, DISPLAY_WIDTH_M):
                return result
    return None


# Each row is a five-bit mask. Letter strokes and the accent-free roadway
# messages occupy the same face as their dark background.
DOTS = {
    'A': (14, 17, 17, 31, 17, 17, 17), 'B': (30, 17, 17, 30, 17, 17, 30),
    'C': (14, 17, 16, 16, 16, 17, 14), 'D': (28, 18, 17, 17, 17, 18, 28),
    'E': (31, 16, 16, 30, 16, 16, 31), 'F': (31, 16, 16, 30, 16, 16, 16),
    'G': (14, 17, 16, 23, 17, 17, 15), 'H': (17, 17, 17, 31, 17, 17, 17),
    'I': (31, 4, 4, 4, 4, 4, 31), 'J': (7, 2, 2, 2, 18, 18, 12),
    'K': (17, 18, 20, 24, 20, 18, 17), 'L': (16, 16, 16, 16, 16, 16, 31),
    'M': (17, 27, 21, 21, 17, 17, 17), 'N': (17, 17, 25, 21, 19, 17, 17),
    'O': (14, 17, 17, 17, 17, 17, 14), 'P': (30, 17, 17, 30, 16, 16, 16),
    'Q': (14, 17, 17, 17, 21, 18, 13), 'R': (30, 17, 17, 30, 20, 18, 17),
    'S': (15, 16, 16, 14, 1, 1, 30), 'T': (31, 4, 4, 4, 4, 4, 4),
    'U': (17, 17, 17, 17, 17, 17, 14), 'V': (17, 17, 17, 17, 17, 10, 4),
    'W': (17, 17, 17, 21, 21, 27, 17), 'X': (17, 17, 10, 4, 10, 17, 17),
    'Y': (17, 17, 10, 4, 4, 4, 4), 'Z': (31, 1, 2, 4, 8, 16, 31),
    '0': (14, 17, 19, 21, 25, 17, 14), '1': (4, 12, 4, 4, 4, 4, 14),
    '2': (14, 17, 1, 2, 4, 8, 31), '3': (30, 1, 1, 14, 1, 1, 30),
    '4': (2, 6, 10, 18, 31, 2, 2), '5': (31, 16, 16, 30, 1, 1, 30),
    '6': (14, 16, 16, 30, 17, 17, 14), '7': (31, 1, 2, 4, 8, 8, 8),
    '8': (14, 17, 17, 14, 17, 17, 14), '9': (14, 17, 17, 15, 1, 1, 14),
    '-': (0, 0, 0, 31, 0, 0, 0),
}


def _material(mesh, name):
    m = getattr(mesh, 'materials', sm.MATERIALS)
    if name not in m:
        m = mesh.materials = [*m, name]
    return m.index(name)


def _rectangle(mesh, material, x0, x1, z0, z1, y):
    if x0 < x1 and z0 < z1:
        mesh.face(material, ((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)))


def _pixels(message, width, height, centre):
    lines = [unicodedata.normalize('NFKD', line).encode('ascii', 'ignore').decode()[:18] for line in message[:3]]
    if not lines or not any(lines):
        return []
    columns = max(len(line) for line in lines)*6-1
    rows = len(lines)*9-2
    pitch = min(.067, (width-.18)/columns, (height-.18)/rows)
    radius = pitch*.32
    top = centre+(rows-1)*pitch/2
    dots = []
    for line, value in enumerate(lines):
        start = -(len(value)*6-2)*pitch/2
        for i, ch in enumerate(value):
            for r, bits in enumerate(DOTS.get(ch, ())):
                for c in range(5):
                    if bits & (16 >> c):
                        x, z = start + pitch*(6*i+c), top-pitch*(line*9+r)
                        dots.append((x-radius, x+radius, z-radius, z+radius))
    return dots


def _tile_face(mesh, dots, a, b, low, high, y):
    nearby = [p for p in dots if a < p[1] and p[0] < b and low < p[3] and p[2] < high]
    cuts = sorted({low, high, *(max(low, min(high, z)) for p in nearby for z in p[2:])})
    for z0, z1 in zip(cuts, cuts[1:]):
        left = a
        for x0, x1, material in sorted((max(a, p[0]), min(b, p[1]), p[4])
                                      for p in nearby if p[2] < z1 and p[3] > z0):
            _rectangle(mesh, sm.BLACK, left, x0, z0, z1, y)
            _rectangle(mesh, material, x0, x1, z0, z1, y)
            left = x1
        _rectangle(mesh, sm.BLACK, left, b, z0, z1, y)


def _crosswind_pixels(x, z, material):
    """Red triangle and windsock as dots on the cabinet's LED grid."""
    strokes = (((-10, -8), (0, 9), (10, -8), (-10, -8)),
               ((4, -6), (4, 1), (3, 1), (-6, -5), (-5, -6), (4, -1)),
               ((-3, -5), (-3, -3)), ((0, -3), (0, -1)))
    grid = set()
    for stroke in strokes:
        for (x0, z0), (x1, z1) in zip(stroke, stroke[1:]):
            steps = max(abs(x1-x0), abs(z1-z0))
            grid.update((round(x0 + (x1-x0)*i/steps), round(z0 + (z1-z0)*i/steps)) for i in range(steps+1))
    pitch, radius = .049, .019
    return [(x+dx*pitch-radius, x+dx*pitch+radius, z+dz*pitch-radius, z+dz*pitch+radius, material)
            for dx, dz in sorted(grid)]


def _display(mesh, deck, message, *, markers=False, offset=0., pictogram=None):
    """The cabinet's message and optional pictogram share one tiled LED face."""
    width, height = DISPLAY_WIDTH_M, DISPLAY_HEIGHT_M
    centre = deck+.79
    front, rear, bezel = -.653, -.335, .055
    x0, x1, z0, z1 = offset-width/2, offset+width/2, centre-height/2, centre+height/2
    face = ((x0, front, z0), (x1, front, z0), (x1, front, z1), (x0, front, z1))
    back = [(x, rear, z) for x, _, z in face]
    mesh.face(sm.BLACK, back[::-1])
    for i, point in enumerate(face):
        j = (i+1) % len(face)
        mesh.face(sm.BLACK, (point, back[i], back[j], face[j]))
    a, b, low, high = x0+bezel, x1-bezel, z0+bezel, z1-bezel
    for bounds in ((x0, x1, z0, low), (x0, x1, high, z1), (x0, a, low, high), (b, x1, low, high)):
        _rectangle(mesh, sm.BLACK, *bounds, front)
    lit = _material(mesh, LED_AMBER) if message else sm.BLACK
    seam = _material(mesh, LED_SEAM)
    text_left = a + 1.27 if pictogram == 'crosswind' else a
    text_centre = (text_left + b)/2
    dots = [(left+text_centre, right+text_centre, bottom, top, lit)
            for left, right, bottom, top in _pixels(message, b-text_left, high-low, centre)]
    if pictogram == 'crosswind':
        dots.extend(_crosswind_pixels(a+.65, centre-.02, _material(mesh, LED_RED)))
    widths = np.linspace(a, b, DISPLAY_COLUMNS+1)
    heights = np.linspace(low, high, DISPLAY_ROWS+1)
    for i, (left, right) in enumerate(zip(widths, widths[1:])):
        gap_x = .006 if i else 0.
        _rectangle(mesh, seam, left, left+gap_x, low, high, front)
        for j, (bottom, top) in enumerate(zip(heights, heights[1:])):
            gap_z = .006 if j else 0.
            _rectangle(mesh, seam, left+gap_x, right, bottom, bottom+gap_z, front)
            _tile_face(mesh, dots, left+gap_x, right, bottom+gap_z, top, front)
    for x in (offset-width*.32, offset+width*.32):
        mesh.box(sm.METAL, (x, -.342, deck+.32), (.082, .267, .31))
    if markers:
        for x in (x0+.20, x1-.20):
            points = [(x+.095*np.cos(a), front-.01, z1-.21+.095*np.sin(a)) for a in np.linspace(0., 2*np.pi, 13)[:-1]]
            mesh.face(lit, points)


def _speed_face(mesh, speed, x, z, front):
    """Individual emissive red ring elements and amber digit dots on an opaque cabinet."""
    red, amber = _material(mesh, LED_RED), _material(mesh, LED_AMBER)
    angles = np.linspace(0., 2*np.pi, 60, endpoint=False)
    half_step = .033
    for angle in angles:
        points = [(x+r*np.cos(a), front, z+r*np.sin(a))
                  for r, a in ((.470, angle-half_step), (.518, angle-half_step),
                               (.518, angle+half_step), (.470, angle+half_step))]
        mesh.face(red, points)
    for lo, hi, bottom, top in _pixels((str(speed),), .91, .59, z-.022):
        _rectangle(mesh, amber, x+lo, x+hi, bottom, top, front)


def draw_lane_controls(mesh, count, span_width, z, *, x=0., front=-.68, positions=(), speeds=(), tall=False,
                       lower=None):
    """Draw inactive or lit lane-control heads on their actual lane centres."""
    if not count:
        return
    if not positions:
        lane = span_width/count
        positions = tuple(x + lane*(i+.5-count/2) for i in range(count))
    for i, q in enumerate(positions):
        speed = speeds[i] if i < len(speeds) else None
        wide, high = (.55, .65) if tall or speed is not None else (.44, .42)
        carrier = z-.45 if tall else z+.50
        mesh.box(sm.METAL, (q, front+.18, carrier), (.068, .10, .24))
        mesh.box(sm.BLACK, (q, front+.08, z), (wide, .14, high))
        mesh.box(sm.BLACK, (q, front-.12, z+high+.002), (wide+.01, .20, .02))
        for side in (-1, 1):
            mesh.box(sm.BLACK, (q+side*(wide-.015), front-.075, z+.06), (.02, .16, high-.06))
        if speed is not None:
            _speed_face(mesh, speed, q, z, front-.065)
        if lower is not None:
            mesh.box(sm.METAL, (q, front+.16, lower+.26), (.055, .095, .15))
            mesh.box(sm.BLACK, (q, front-.012, lower), (.205, .165, .205))


def _hoop(mesh, left, right, bases, beam):
    radius = min(1.5, (right-left)/4.)
    points = [(left, bases[0]-.12)]
    points += [(left+radius+radius*np.cos(a), beam-radius+radius*np.sin(a))
               for a in np.linspace(np.pi, np.pi/2, 10)]
    points += [(right-radius+radius*np.cos(a), beam-radius+radius*np.sin(a))
               for a in np.linspace(np.pi/2, 0., 10)]
    points += [(right, bases[1]-.12)]
    path = np.asarray(points)
    tangents = path[np.r_[1:len(path), len(path)-1]] - path[np.r_[0, :len(path)-1]]
    normals = np.c_[-tangents[:, 1], tangents[:, 0]] / dnp.norm(tangents, axis=1)[:, None]
    angle = np.linspace(0., 2*np.pi, 12, endpoint=False)
    cross = path[:, None, :] + .135*np.cos(angle)[None, :, None]*normals[:, None, :]
    rings = np.stack([cross[:, :, 0], np.tile(.135*np.sin(angle), (len(path), 1)), cross[:, :, 1]], axis=2)
    for before, after in zip(rings, rings[1:]):
        for j in range(len(angle)):
            k = (j+1) % len(angle)
            mesh.face(sm.METAL, (before[j], before[k], after[k], after[j]))


def _box_gantry(mesh, left, right, bases, beam, mounted_on_deck):
    column = .15 if mounted_on_deck else .21
    shoe = .16 if mounted_on_deck else .31
    for x, base in zip((left, right), bases):
        mesh.box(sm.METAL, (x, 0., (base+beam)/2), (column, .22, (beam-base)/2))
        mesh.box(sm.METAL, (x, 0., base+.08), (shoe, .31, .08))
    mesh.box(sm.METAL, ((left+right)/2, 0., beam), ((right-left)/2+column, .21, .16))


def draw(mesh, gantry):
    """Build the selected frame and its static electronic equipment."""
    mesh.transform(gantry['centre'], gantry['travel'])
    left, right = gantry.get('span', gantry['poles'])
    span, middle = right-left, (left+right)/2
    datum = gantry['centre'][2]
    soffit = gantry['bottom'] - datum
    deck = soffit+.44
    if gantry.get('clearance_m') is not None:
        import fra40clearance

        fra40clearance.draw(mesh, gantry)
        return
    support = gantry.get('support')
    pictogram = gantry.get('display_pictogram')
    if support == 'box' or gantry.get('hoop'):
        hoop = gantry.get('hoop')
        controls = gantry.get('lane_control', 0)
        display_x = gantry.get('display_x', 0.)
        below_display = controls and gantry['display'] and display_x == 0.
        beam = soffit+(1.26 if below_display else 1.12)
        bases = [z-datum for z in gantry['bases']]
        if hoop:
            _hoop(mesh, left, right, bases, beam)
        else:
            _box_gantry(mesh, left, right, bases, beam, gantry.get('fr_deck'))
        speeds = gantry.get('lane_speeds', ())
        tall = not below_display and (not hoop or gantry.get('inferred') or any(speed is not None for speed in speeds))
        if controls:
            draw_lane_controls(mesh, controls, min(gantry['road_width'], controls*3.55),
                               beam+.53 if tall else beam-(.57 if below_display else .48), front=-.25,
                               positions=gantry.get('lane_positions', ()),
                               speeds=speeds, tall=tall, lower=beam-.43 if tall else None)
        if gantry['display']:
            _display(mesh, beam+.08, gantry.get('message', ()), offset=display_x, pictogram=pictogram)
        elif hoop and not tall:
            mesh.box(sm.BLACK, ((left+right)/2, .04, beam+.52), (3.25, .15, .415))
        return
    if gantry.get('roadside'):
        base = gantry['bases'][0] - datum
        top = deck+1.23
        mesh.box(sm.METAL, (0., .10, (base+top)/2), (.135, .17, (top-base)/2))
        mesh.box(sm.METAL, (0., .10, base+.12), (.16, .22, .12))
        mesh.box(sm.METAL, (0., -.20, deck+.34), (DISPLAY_WIDTH_M*.34, .15, .08))
        _display(mesh, deck, gantry['message'], markers=True, pictogram=pictogram)
        return
    for x, ground in zip(gantry['poles'], gantry['bases']):
        ground -= datum
        half = .15 if gantry.get('fr_deck') else .29
        mesh.box(sm.METAL, (x, 0., (ground-.42+deck)/2), (.15, .21, (deck-ground+.42)/2))
        mesh.box(sm.METAL, (x, 0., ground-.03), (half, .33, .18))
    if gantry.get('cantilever'):
        mesh.box(sm.METAL, (middle, -.17, deck-.185), (span/2+.15, .165, .255))
    else:
        for y in (-.39, .39):
            mesh.box(sm.METAL, (middle, y, soffit+.15), (span/2+.15, .079, .15))
        mesh.box(sm.METAL, (middle, 0., deck-.07), (span/2+.15, .48, .07))
        for y in (-.44, .44):
            for z in (.54, 1.06):
                mesh.box(sm.METAL, (middle, y, deck+z), (span/2+.13, .022, .022))
            for x in np.linspace(left, right, max(3, int(span/2.55)+1)):
                mesh.box(sm.METAL, (x, y, deck+.53), (.028, .027, .54))
    if gantry['display']:
        _display(mesh, deck, gantry.get('message', ()), offset=gantry.get('display_x', 0.), pictogram=pictogram)
    if controls := gantry.get('lane_control'):
        draw_lane_controls(mesh, controls, min(gantry['road_width'], controls*3.55), soffit+.82,
                           positions=gantry.get('lane_positions', ()), speeds=gantry.get('lane_speeds', ()))
    heads = gantry['heads']
    if heads:
        reach = min(span*.33, gantry['road_width']*.35)
        mounts = (0.,) if heads == 1 else np.linspace(-reach, reach, heads)
        for x in mounts:
            # Cameras on a separate line above the rail remain visible alongside a display.
            high = deck + (1.47 if gantry['display'] else 1.02)
            mesh.box(sm.METAL, (x, -.454, (deck+high)/2), (.033, .044, (high-deck)/2))
            mesh.box(sm.METAL, (x, -.54, high+.042), (.112, .184, .079))
            mesh.box(sm.BLACK, (x, -.727, high+.040), (.072, .012, .051))
            mesh.box(sm.METAL, (x, -.626, high+.132), (.116, .146, .014))


def build(frame, context, box, elev, chunks, left_hand, occupied, origin, rows, *, lights=None):
    import euguardrails

    mesh = sm.Mesh(origin)
    seen = list(occupied)
    area = (box[0]-HALO_M, box[1]-HALO_M, box[2]+HALO_M, box[3]+HALO_M)
    for row in _preferred_rows(frame, rows):
        gantry = plan(frame, row, context, area, elev, chunks, left_hand, occupied=seen, lights=lights)
        if gantry is None or euguardrails.country_at(frame, gantry['centre']) != 'FR':
            continue
        seen.append(gantry)
        if signlayout.owns(box, gantry):
            draw(mesh, gantry)
    return (np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv),
            getattr(mesh, 'materials', sm.MATERIALS), np.asarray(mesh.tm)) if mesh.t else None

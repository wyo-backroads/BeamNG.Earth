"""Mapped French motorway traffic-camera gantries and variable-message signs."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np

import dnp
import exitsigns
import frsigndecks
import signlayout
import signmesh as sm
import signplacement
import signshards
import throughsigns

DATA = Path(__file__).with_name('data') / 'fr_motorway_decor.json'
GANTRY_GAP_M = 36.
GANTRY_CONTEXT_M = GANTRY_GAP_M + 60.
DISPLAY_SEARCH_M = 144.
DISPLAY_SIGHT_M = 146.
HALO_M = DISPLAY_SEARCH_M + GANTRY_CONTEXT_M
DISPLAY_STATIONS = (0., -16., -32., -54., -78., -106., -144., 22., 42.)
DISPLAY_ARM_M = 16.
DISPLAY_WIDTH_M = 5.40
DISPLAY_HEIGHT_M = 1.40
DISPLAY_COLUMNS = 7
DISPLAY_ROWS = 3
SAFETY_MESSAGES = (('GARDEZ VOS', 'DISTANCES'), ('ATTACHEZ VOS', 'CEINTURES'), ('RESTEZ', 'VIGILANTS'))
LED_AMBER = 'bne_fr_toll_amber'
LED_SEAM = 'bne_fr_toll_black_mark'


@lru_cache(maxsize=1)
def version():
    try:
        data = DATA.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(b'fr-motorway-decor-4\0' + data).hexdigest()[:16]


@lru_cache(maxsize=1)
def index():
    try:
        rows = json.loads(DATA.read_text(encoding='utf-8'))['gantries']
    except (OSError, ValueError, KeyError):
        return {}
    by_tile = defaultdict(list)
    for row in rows:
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
    if dnp.dot(delta, delta) > dnp.sq(GANTRY_CONTEXT_M) or not other.get('poles'):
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


def _readable(sightline, match):
    _, _, near, travel, width = match
    xy = near[6]
    right = np.array([travel[1], -travel[0]])
    eye = xy - DISPLAY_SIGHT_M * travel
    # Allow sight from either side of the approach as well as its centre.
    return all(sightline.visible(eye + right*width*offset, xy, .18) for offset in (-.23, 0., .23))


def _message(row):
    lines = row.get('message')
    if lines is None:
        return SAFETY_MESSAGES[abs(int(row['id'])) % len(SAFETY_MESSAGES)]
    if isinstance(lines, str):
        lines = lines.splitlines()
    return tuple(line[:18] for line in map(sm.clean, lines[:3]) if line)


def _stations(seed, pavements, direction, ways, classes, display):
    yield seed
    if not display:
        return
    _, fid, (_, _, spec, line, i, t, at, _), travel, width = seed
    lengths = dnp.norm(np.diff(line[:, :2], axis=0), axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    start = arc[i] + lengths[i]*t
    seen = {tuple(np.round(at, 3))}
    for offset in DISPLAY_STATIONS[1:]:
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
    if row.get('support') == 'pole' and (lateral < lane[0]-.5 or lateral > lane[1]+.5):
        side = -1 if lateral < 0 else 1
    if getattr(match[2][2], 'deck', False):
        support = frsigndecks.supports(match, decks, DISPLAY_HEIGHT_M+1., side=side)
        if support is None:
            return None
        poles, bases, z, bottom = support
        half = DISPLAY_WIDTH_M/2
        if row.get('support') == 'roadside':
            centre = at + across*poles[0]
            return dict(id=row['id'], centre=[*map(float, centre), z], travel=travel.tolist(),
                        poles=[0.], bases=bases, bottom=bottom, span=(-half, half), fr_deck=True, roadside=True,
                        panels=[dict(width=DISPLAY_WIDTH_M, height=DISPLAY_HEIGHT_M, offset=0.)])
        return dict(id=row['id'], centre=[*map(float, at), z], travel=travel.tolist(),
                    poles=poles, bases=bases, bottom=bottom, cantilever=True,
                    span=(min(-half, poles[0]), max(half, poles[0])),
                    panels=[dict(width=DISPLAY_WIDTH_M, height=DISPLAY_HEIGHT_M, offset=0.)], fr_deck=True)
    polygons = exitsigns._outlines(pavements)
    edge = lane[1] if side > 0 else -lane[0]
    for distance in (1.5, 2.5, 3.5, 5., 7.):
        foot = side*(edge+distance)
        if abs(foot) > DISPLAY_ARM_M:
            break
        q = at + across*foot
        if not exitsigns._clear(q, .7, polygons) or exitsigns._on_deck(q, decks, .8):
            continue
        half = DISPLAY_WIDTH_M/2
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
                        panels=[dict(width=DISPLAY_WIDTH_M, height=DISPLAY_HEIGHT_M, offset=0.)])
    return None


def plan(frame, row, context, box, elev, chunks=(), left_hand=False, *, occupied=()):
    """Try clear stations on the mapped carriageway before dropping a display."""
    point = row['point']
    q, = exitsigns._xy(frame, [point])
    direction = np.asarray(row['travel'], float)
    ways = tuple(row.get('ways', (row['way'],)))
    classes = (exitsigns.MAIN_CLASSES + exitsigns.EXPRESSWAY_CLASSES
               if row.get('expressway') else exitsigns.MAIN_CLASSES)
    pavements = frsigndecks.pavements(context.pavements(frame, np.asarray([point]), left_hand), chunks)
    seed = throughsigns._candidate(pavements, q, direction, ways, exact=True, classes=classes)
    display = bool(row.get('display'))
    controls = min(6, max(0, int(row.get('lane_control', 0))))
    if seed is None or seed[0] > 24.:
        if not display or len(ways) < 2:
            return None
        # A VMS on a mapped bridge can lose the deck way from the generated ground ribbons.
        # Only adjacent, direction-verified source ways in the catalogue may rescue its station.
        seed = next((match for offset in DISPLAY_STATIONS[1:]
                     if (match := throughsigns._candidate(pavements, q+direction*offset, direction, ways,
                                                        exact=True, classes=classes)) is not None
                     and match[0] <= 10.), None)
        if seed is None:
            return None
    elevated = getattr(seed[2][2], 'deck', False)
    mapped_decks = _source_decks(frame, context, seed) if display and not elevated else None
    decks = chunks if mapped_decks is None else mapped_decks
    sightline = _bridge_sightline(decks, seed[2][6]) if display and not elevated else None
    obj = dict(id=row['id'], through=dict(main_ids=ways, fr_bundled=True))
    panel = (dict(width=DISPLAY_WIDTH_M, height=DISPLAY_HEIGHT_M) if display else dict(width=3., height=1.2))
    if controls:
        panel['height'] = max(panel['height'], 2.65)
    count = int(row.get('heads', 0))
    message = _message(row) if display else ()
    half = panel['width']/2
    mounts = (False, True) if display else (False,)
    if display and row.get('support') in ('pole', 'roadside'):
        mounts = (True,)
    if row.get('support') in ('hoop', 'roadside') and not elevated:
        return None
    for cantilever in mounts:
        for match in _stations(seed, pavements, direction, ways, classes, display):
            at, heading = match[2][6], match[3]
            if dnp.norm(at-q) > DISPLAY_SEARCH_M:
                continue
            if sightline is not None and not _readable(sightline, match):
                continue
            face = dict(centre=at, travel=heading, poles=(-half, half))
            if any(competes(face, other) for other in occupied):
                continue
            if cantilever:
                result = _cantilever(frame, row, match, pavements, box, elev, decks, q, left_hand)
            else:
                result = throughsigns._assembly(frame, obj, pavements, at, heading, box, elev,
                                               decks, None, branch_panels=[panel], match=match, check_span=True)
            if (result is None or not np.isfinite([*result['bases'], result['bottom']]).all()
                    or result['bottom'] - min(result['bases']) > 15.
                    or any(competes(result, other) for other in occupied)):
                continue
            heads = min(8, 2 + 2*count) if count > 0 and not cantilever else 0
            return dict(result, display=display, heads=heads, road_width=match[4], message=message,
                        lane_control=controls, hoop=row.get('support') == 'hoop')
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
    lines = [unicodedata.normalize('NFKD', line).encode('ascii', 'ignore').decode()[:18] for line in message[:2]]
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


def _tile_face(mesh, lit, dots, a, b, low, high, y):
    nearby = [p for p in dots if a < p[1] and p[0] < b and low < p[3] and p[2] < high]
    cuts = sorted({low, high, *(max(low, min(high, z)) for p in nearby for z in p[2:])})
    for z0, z1 in zip(cuts, cuts[1:]):
        left = a
        for x0, x1 in sorted((max(a, p[0]), min(b, p[1])) for p in nearby if p[2] < z1 and p[3] > z0):
            _rectangle(mesh, sm.BLACK, left, x0, z0, z1, y)
            _rectangle(mesh, lit, x0, x1, z0, z1, y)
            left = x1
        _rectangle(mesh, sm.BLACK, left, b, z0, z1, y)


def _display(mesh, deck, message, *, markers=False):
    """The same cabinet and mounting brackets fit every variable-message gantry."""
    width, height = DISPLAY_WIDTH_M, DISPLAY_HEIGHT_M
    centre = deck+.79
    front, rear, bezel = -.653, -.335, .055
    x0, x1, z0, z1 = -width/2, width/2, centre-height/2, centre+height/2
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
    dots = _pixels(message, b-a, high-low, centre)
    widths = np.linspace(a, b, DISPLAY_COLUMNS+1)
    heights = np.linspace(low, high, DISPLAY_ROWS+1)
    for i, (left, right) in enumerate(zip(widths, widths[1:])):
        offset = .006 if i else 0.
        _rectangle(mesh, seam, left, left+offset, low, high, front)
        for j, (bottom, top) in enumerate(zip(heights, heights[1:])):
            gap = .006 if j else 0.
            _rectangle(mesh, seam, left+offset, right, bottom, bottom+gap, front)
            _tile_face(mesh, lit, dots, left+offset, right, bottom+gap, top, front)
    for x in (-width*.32, width*.32):
        mesh.box(sm.METAL, (x, -.342, deck+.32), (.082, .139, .31))
    if markers:
        for x in (x0+.20, x1-.20):
            points = [(x+.095*np.cos(a), front-.01, z1-.21+.095*np.sin(a)) for a in np.linspace(0., 2*np.pi, 13)[:-1]]
            mesh.face(lit, points)


def draw_lane_controls(mesh, count, span_width, z, *, x=0., front=-.68):
    """Inactive lane-control faces with deep hoods, evenly positioned over the lanes."""
    lane = span_width/count
    for i in range(count):
        q = x + lane*(i+.5-count/2)
        mesh.box(sm.METAL, (q, front+.18, z+.50), (.068, .10, .22))
        mesh.box(sm.BLACK, (q, front+.08, z), (.44, .14, .42))
        mesh.box(sm.BLACK, (q, front-.12, z+.422), (.45, .20, .02))
        for side in (-1, 1):
            mesh.box(sm.BLACK, (q+side*.425, front-.075, z+.06), (.02, .16, .36))


def _hoop(mesh, left, right, bases, soffit, road_width, controls):
    radius = min(1.5, (right-left)/4.)
    beam = soffit+1.12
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
    mesh.box(sm.BLACK, ((left+right)/2, .04, beam+.52), (3.25, .15, .415))
    if controls:
        draw_lane_controls(mesh, controls, min(road_width, controls*3.55), beam-.48, front=-.25)


def draw(mesh, gantry):
    """A maintenance walkway with static camera units and a tiled LED panel."""
    mesh.transform(gantry['centre'], gantry['travel'])
    left, right = gantry.get('span', gantry['poles'])
    span, middle = right-left, (left+right)/2
    datum = gantry['centre'][2]
    soffit = gantry['bottom'] - datum
    deck = soffit+.44
    if gantry.get('hoop'):
        _hoop(mesh, left, right, [z-datum for z in gantry['bases']], soffit, gantry['road_width'], gantry['lane_control'])
        return
    if gantry.get('roadside'):
        base = gantry['bases'][0] - datum
        top = deck+1.23
        mesh.box(sm.METAL, (0., .10, (base+top)/2), (.135, .17, (top-base)/2))
        mesh.box(sm.METAL, (0., .10, base+.12), (.16, .22, .12))
        _display(mesh, deck, gantry['message'], markers=True)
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
        _display(mesh, deck, gantry.get('message', ()))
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


def build(frame, context, box, elev, chunks, left_hand, occupied, origin, rows):
    import euguardrails

    mesh = sm.Mesh(origin)
    seen = list(occupied)
    area = (box[0]-HALO_M, box[1]-HALO_M, box[2]+HALO_M, box[3]+HALO_M)
    for row in rows:
        gantry = plan(frame, row, context, area, elev, chunks, left_hand, occupied=seen)
        if gantry is None or euguardrails.country_at(frame, gantry['centre']) != 'FR':
            continue
        seen.append(gantry)
        if signlayout.owns(box, gantry):
            draw(mesh, gantry)
    return (np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv),
            getattr(mesh, 'materials', sm.MATERIALS), np.asarray(mesh.tm)) if mesh.t else None

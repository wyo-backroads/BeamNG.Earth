"""Original Millau Viaduct structure, registered to its two solved A75 carriageways.

The concession specification defines the 204 + 6 × 342 + 204 m spans and 20 km plan radius:
https://www.legifrance.gouv.fr/loda/id/JORFTEXT000000224773/
Detailed steel and concrete dimensions follow the designers' paper and the steel supplier's drawings:
https://doczz.net/doc/8542001/the-design-and-the-construction-of-the-millau-viaduct
https://www.dillinger.de/app/uploads/2024/03/20160215023853-dh_gro__e_viadukt_von_millau.pdf
The abutment centre positions are averaged from OpenStreetMap ways 4296812 and 4296813, © OpenStreetMap contributors.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

import geotiles


ABUTMENTS = np.array(((44.09102025, 3.02115215), (44.06897190, 3.02460170)))
CARRIAGEWAYS = ('4296812', '4296813')
FEATURE_IDS = ('227e5200-de35-438b-8e72-00c530aa60a1', '62d20ba1-3841-4b19-b14a-8f509b62ad40')
# The seven `support` members of OSM bridge relation 1558973 are also tagged building=yes.
PYLON_WAYS = frozenset(f'w{way}' for way in range(239183201, 239183208))
PROFILE_FILE = Path(__file__).with_name('data') / 'fr_millau_profile.npz'
PROFILE_ANCHOR = (44.080, 3.022)
PAVEMENT_WIDTHS = (10.487761510128735, 10.427265879599585)
# Overture 2026-11-18.0 retains the predecessor OSM way ids inside each merged carriageway.
SOURCE_WAYS = {
    '4296812': '4296812', '472304180': '4296812', '227e5200-de35-438b-8e72-00c530aa60a1': '4296812',
    '4296813': '4296813', '4296811': '4296813', '62d20ba1-3841-4b19-b14a-8f509b62ad40': '4296813',
}
FEATURE_FOR_WAY = dict(zip(CARRIAGEWAYS, FEATURE_IDS))
LENGTH = 2460.
CURVE_RADIUS = 20000.
PIER_STATIONS = np.arange(7) * 342. + 204.
PIER_HEIGHTS = (94.5, 244.96, 221.05, 144.21, 136.42, 111.94, 77.56)
DECK_WIDTH = 32.05
DECK_DEPTH = 4.20
DECK_SKIN_DEPTH = .42
PAINT_LIFT = .008               # Thin render overlay above the painted asphalt, with unchanged collision.
PYLON_HEIGHT = 87.
PYLON_JUNCTION = 38.
PYLON_WIDTH = 3.50
CABLE_SPACING = 12.51
CABLE_LANDINGS = 21. + np.arange(11) * CABLE_SPACING
CABLE_HEIGHTS = np.linspace(41.486, 70., len(CABLE_LANDINGS))
PANEL_LENGTH = 12.
APPROACH_MATCH_M = 6.
APPROACH_RUN_M = 170.
APPROACH_CACHE_M = 370.
CONCRETE = 'bne_bridge_concrete'
WHITE_STEEL = 'bne_steel_white'

# Cross-sections seen from above, with cut corners on the piers and a smaller bevel on the steel masts.
CHAMFER = np.array(((-.68, -1.), (.68, -1.), (1., -.68), (1., .68),
                    (.68, 1.), (-.68, 1.), (-1., .68), (-1., -.68)))
BEVEL = CHAMFER.copy()
BEVEL[np.abs(BEVEL) < 1.] = np.sign(BEVEL[np.abs(BEVEL) < 1.]) * .86
HEX = np.c_[np.cos(np.arange(6) * math.pi / 3), np.sin(np.arange(6) * math.pi / 3)]
GIRDER_CAP = np.array(((0, 1, 5), (1, 2, 4), (1, 4, 5), (2, 3, 4)))


def _way(fid):
    base = str(fid).split('~', 1)[0].split('.', 1)[0].split('@', 1)[0].removeprefix('way/').removeprefix('w')
    return SOURCE_WAYS.get(base)


def applies(fid):
    """Whether a chunk belongs to either of the site's two A75 carriageways."""
    return _way(fid) is not None


def source_feature(fid):
    """Canonical parent GERS id for an Overture, OSM, or lane-section identifier."""
    return FEATURE_FOR_WAY.get(_way(fid))


def paint_mesh(frame, chunks, deck, origin):
    """Fit full-width markings to the native slab, including pavement that crosses a tile's box."""
    from frsurfaces import MILLAU_ASPHALT
    import fast
    import roadmesh

    marks = [c for c in chunks if c.get("millau_mark")]
    if not marks or deck is None or MILLAU_ASPHALT not in deck[3]:
        return None
    ink = roadmesh.build(frame, marks, None, origin)
    if ink is None:
        return None
    fast.require(geotiles.NEED_CONTENT, "clip_tris_convex")
    p, t, uv, mats, idx = ink
    # Use the native paved top triangles only. Girders and under-deck streets can overlap in plan.
    top = deck[0][deck[1][deck[4] == deck[3].index(MILLAU_ASPHALT)]]
    ink_xy = p[t, :2]
    lo, hi = ink_xy.min(axis=1), ink_xy.max(axis=1)
    vertices, texture, faces, materials = [], [], [], []
    count = 0
    for face in top:
        xy = face[:, :2]
        near = np.flatnonzero(np.all((hi >= xy.min(axis=0)) & (lo <= xy.max(axis=0)), axis=1))
        if not len(near):
            continue
        a, b = face[1:] - face[0]
        det = a[0] * b[1] - a[1] * b[0]
        if det <= 1e-9:
            continue
        fit, tex, tri, owners = fast._ef.clip_tris_convex(p, uv, np.ascontiguousarray(t[near]), xy.copy())
        if not len(tri):
            continue
        d = fit[:, :2] - xy[0]
        f = (d[:, 0] * b[1] - d[:, 1] * b[0]) / det
        g = (a[0] * d[:, 1] - a[1] * d[:, 0]) / det
        # The clipper can return the unused original vertices as well as the intersection.
        used, sub = np.unique(tri, return_inverse=True)
        fit[:, 2] = face[0, 2] + f * a[2] + g * b[2] + PAINT_LIFT
        vertices.append(fit[used])
        texture.append(tex[used])
        faces.append(sub.reshape(-1, 3) + count)
        materials.append(idx[near[owners]])
        count += len(used)
    if not count:
        return None
    p, uv, t = roadmesh._shared(np.concatenate(vertices), np.concatenate(texture), np.concatenate(faces))
    valid = (t[:, 0] != t[:, 1]) & (t[:, 0] != t[:, 2]) & (t[:, 1] != t[:, 2])
    if not valid.any():
        return None
    return p, t[valid], uv, mats, np.concatenate(materials)[valid]


def place_paint(mesh, tile_frame, frame, tile_origin, origin, deck_part):
    """A geotile's render-only paint rides the same rigid placement and exact shear as its deck."""
    import roads

    pivot = float(deck_part["pivot"])
    r, t, c = geotiles.placement(tile_frame, frame, (0., 0., pivot))
    p = mesh[0] + tile_origin
    placed = p @ r.T + t
    if roads.geo_exact_auto(tile_frame, frame, {"deck": deck_part}):
        placed += np.outer(p[:, 2] - pivot, c)
    return placed - origin, *mesh[1:]


@lru_cache(maxsize=256)
def _chord(frame):
    x, y, _ = frame.geodetic_to_enu(*ABUTMENTS.T, 0.)
    ends = np.column_stack((x, y))
    delta = ends[1] - ends[0]
    length = float(np.linalg.norm(delta))
    return ends, delta / length, length


def bounds(frame):
    """World box covering the entire structure and its roadside approaches."""
    ends, _, _ = _chord(frame)
    lo, hi = ends.min(0) - 55., ends.max(0) + 55.
    return (*lo, *hi)


def near(frame, box):
    if abs(float(frame.lat0) - 44.080) > 3. or abs(float(frame.lon0) - 3.022) > 3.:
        return False
    x0, y0, x1, y1 = bounds(frame)
    return box[0] <= x1 and box[2] >= x0 and box[1] <= y1 and box[3] >= y0


def cache_parts(frame, box):
    x0, y0, x1, y1 = box
    pad = APPROACH_CACHE_M
    return ('millau-bridge-v4', 'millau-pavement-v1') if near(frame, (x0 - pad, y0 - pad, x1 + pad, y1 + pad)) else ()


def approach_cache_parts(key):
    """Keep earlier ground approaches out of the plan cache near the abutments."""
    import mapcells

    west, south, east, north = mapcells.CellKey(*key).bounds()
    if west <= 3.030 and east >= 3.016 and south <= 44.095 and north >= 44.065:
        return ('millau-approaches-v1',)
    return ()


@dataclass(frozen=True)
class DeckAxis:
    north: np.ndarray
    along: np.ndarray
    length: float

    def station(self, xy):
        """Translate chord coordinates to nominal station on the surveyed circular alignment."""
        x = (xy - self.north) @ self.along
        span = math.asin(self.length / (2 * CURVE_RADIUS))
        a = np.arcsin(np.clip((x - self.length / 2) / CURVE_RADIUS, -1., 1.))
        return (a / span + 1.) * LENGTH / 2


def _axis(frame):
    ends, along, length = _chord(frame)
    return DeckAxis(ends[0], along, length)


def _interpolate(station, s, p):
    """Sample a centreline, extending its end alignment across small mapped abutment offsets."""
    station = np.asarray(station)
    rows = np.stack([np.interp(station, s, col) for col in p.T], axis=-1)
    for k, reach in ((0, np.minimum(station - s[0], 0.)), (-1, np.maximum(station - s[-1], 0.))):
        j = min(len(s) - 1, int(np.searchsorted(s, s[0] + 3.))) if k == 0 else max(
            0, int(np.searchsorted(s, s[-1] - 3.)) - 1)
        rows += reach[..., None] * ((p[j] - p[k]) / (s[j] - s[k]))
    return rows


@lru_cache(maxsize=1)
def _recorded_profiles():
    with np.load(PROFILE_FILE, allow_pickle=False) as archive:
        if int(archive['format_version']) != 1:
            raise ValueError('unrecognized Millau road profile version')
        profiles = tuple(np.ascontiguousarray(archive[direction], dtype=np.float64) for direction in ('sb', 'nb'))
    for points in profiles:
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError('invalid Millau road profile')
        points.setflags(write=False)
    return geotiles.WorldFrame(*PROFILE_ANCHOR), profiles


@lru_cache(maxsize=32)
def _canonical_profiles(frame):
    source, paths = _recorded_profiles()
    axis = _axis(frame)
    profiles = []
    for direction, (points, width) in enumerate(zip(paths, PAVEMENT_WIDTHS)):
        world = geotiles.world_map(source, frame, points)
        if direction:
            world = world[::-1].copy()
        station = axis.station(world[:, :2])
        if np.any(np.diff(station) <= 0.):
            raise ValueError('unordered Millau road profile')
        for row in (station, world):
            row.setflags(write=False)
        profiles.append((station, world, np.full(len(station), width)))
    return tuple(profiles)


@dataclass(frozen=True)
class MillauModel:
    box: tuple
    axis: DeckAxis
    profiles: tuple
    ground_fn: object

    def parts(self):
        """Complete road profiles in driving order, whether or not both source roads are loaded."""
        import roads

        for direction, (fid, (_, xyz, width)) in enumerate(zip(FEATURE_IDS, self.profiles)):
            rows = xyz[::-1].copy() if direction else xyz.copy()
            spec = roads.Spec(float(width[0]), 'paved', False, 'motorway', True, dir=1, kmh=110.,
                              median=14., lanes=2, surf='asphalt', parking=False, france=True)
            yield fid, spec, rows[:, :2], rows[:, 2], float(ABUTMENTS[0, 1])

    def decks(self):
        """Complete bridge parts as roads._deck_chunks takes them."""
        return [(fid, spec, np.c_[xy, z], lon) for fid, spec, xy, z, lon in self.parts()]

    def _sides(self, station):
        return tuple(_interpolate(station, s, p) for s, p, _ in self.profiles)

    def _sample(self, station):
        a, b = self._sides(station)
        return (a + b) / 2., np.stack((a[..., 2], b[..., 2]), axis=-1)

    def _sample_tangent(self, station):
        p, _ = self._sample(station)
        before, _ = self._sample(station - 3.)
        after, _ = self._sample(station + 3.)
        d = after[..., :2] - before[..., :2]
        tangent = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return p, tangent

    def _pylon_width(self, station, point, direction):
        """Clear both mapped traffic envelopes at the pylon's feet, including wider lane sections."""
        offsets = np.array([-8.1, -5.65, -3.2, 3.2, 5.65, 8.1])
        points = point[:2] + offsets[:, None] * direction
        across = np.array([-direction[1], direction[0]])
        samples = station + offsets
        clearance = []
        for xyz, (s, _, pavement) in zip(self._sides(samples), self.profiles):
            half = np.interp(samples, s, pavement) / 2.
            clearance.append(float(np.min(abs((xyz[:, :2] - points) @ across) - half)))
        return float(np.clip(2. * (min(clearance) - .1), .4, PYLON_WIDTH))

    def replaces_chunk(self, fid, xy):
        """A parent Overture feature can also cover other bridge parts on the motorway."""
        if not applies(fid) or len(xy) == 0:
            return False
        points = np.asarray(xy)[:, :2]
        station = self.axis.station(points)
        inside = (-8. <= station) & (station <= LENGTH + 8.)
        if not inside.any():
            return False
        deck, _ = self._sample(station[inside])
        return bool(np.any(np.linalg.norm(points[inside] - deck[:, :2], axis=1) < DECK_WIDTH / 2 + 4.))

    def _on_deck(self, p, ztol):
        q = np.asarray(p)
        station = float(self.axis.station(q[:2]))
        if station < -8. or station > LENGTH + 8.:
            return False
        deck, _ = self._sample(station)
        return float(np.linalg.norm(q[:2] - deck[:2])) < DECK_WIDTH / 2 + 5. and abs(q[2] - deck[2]) < ztol

    def keep_pier(self, pier):
        """Retain a generated pier unless its head supports the replaced deck."""
        return not self._on_deck((pier[0], pier[1], pier[4]), 30.)

    def keep_beam(self, beam):
        """Retain a generated beam unless it belongs to the replaced deck's structure."""
        return not self._on_deck((np.asarray(beam[0])[:3] + np.asarray(beam[1])[:3]) / 2., 105.)

    def geometry(self, owns=None):
        """Per-material absolute (positions, triangles, UVs). Each piece has one tile owner."""
        if owns is None:
            def owns(x, y):
                return geotiles.box_owns(self.box, x, y)

        concrete, steel = [], []
        rows = np.linspace(0., LENGTH, int(math.ceil(LENGTH / PANEL_LENGTH)) + 1)
        deck, tangent = self._sample_tangent(rows)
        _, heights = self._sample(rows)
        for k in range(len(rows) - 1):
            if owns(*map(float, (deck[k, :2] + deck[k + 1, :2]) / 2.)):
                rings = _box_girder(deck[k:k+2], tangent[k:k+2], heights[k:k+2])
                steel.append(_loft(rings, (k == 0, k == len(rows) - 2), v0=rows[k], cap_faces=GIRDER_CAP))

        piers, axes = self._sample_tangent(PIER_STATIONS)
        cable_decks, _ = self._sample(PIER_STATIONS[:, None, None] + np.array([-1., 1.])[:, None] * CABLE_LANDINGS)
        for k, (point, direction) in enumerate(zip(piers, axes)):
            if owns(*map(float, point[:2])):
                concrete.extend(_pier(point, direction, self.ground_fn, PIER_HEIGHTS[k]))
                foot_width = self._pylon_width(PIER_STATIONS[k], point, direction)
                steel.extend(_pylon(point, direction, foot_width))
            for i, sign in enumerate((-1., 1.)):
                for height, landing in zip(CABLE_HEIGHTS, cable_decks[k, i]):
                    top = point + np.r_[direction * sign * _mast_half_length(height) * .94, height]
                    foot = landing - [0., 0., .35]
                    if owns(*map(float, (top[:2] + foot[:2]) / 2.)):
                        steel.append(_stay(top, foot, radius=.14))
        for material, parts in ((CONCRETE, concrete), (WHITE_STEEL, steel)):
            if parts:
                yield material, _join(parts)


def canonical(frame, box, ground_fn=None):
    """The persistent site model, independent of the available road features."""
    if not near(frame, box):
        return None
    return MillauModel(box, _axis(frame), _canonical_profiles(frame), ground_fn)


def is_span(fid, xy, frame):
    """Locate a legacy Millau bridge part even when its complete chain is unavailable."""
    if not applies(fid) or len(xy) == 0:
        return False
    a = np.asarray(xy)[:, :2]
    lo, hi = a.min(axis=0), a.max(axis=0)
    model = canonical(frame, (*lo, *hi))
    return model is not None and model.replaces_chunk(fid, a)


def pin_approaches(frame, plans, road_lift):
    """Match the ground collider and pavement to the four stored Millau abutments."""
    import frportalprofiles

    pinned = 0
    for fid, plan in plans:
        feature = source_feature(str(fid).split(':', 1)[0])
        if feature is None or len(plan.xy) < 4:
            continue
        station, points, _ = _canonical_profiles(frame)[FEATURE_IDS.index(feature)]
        xy = np.asarray(plan.xy, dtype=np.float64)[:, :2]
        length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        for end in (0, -1):
            head = points[end]
            far = (int(np.searchsorted(station, station[0] + 15.)) if end == 0
                   else int(np.searchsorted(station, station[-1] - 15.)) - 1)
            outward = head - points[far]
            outward_m = float(np.linalg.norm(outward[:2]))
            direction = outward[:2] / outward_m
            # Terrain plans store geographic elevations, even in a distant planning frame.
            head_height, inland_height = geotiles.world_to_geodetic(frame, points[[end, far]])[2]
            grade = float((head_height - inland_height) / outward_m)
            d = xy[[0, -1]] - head[:2]
            nearest = np.linalg.norm(d, axis=1)
            j = int(np.argmin(nearest))
            if nearest[j] > APPROACH_MATCH_M:
                continue
            start = 0 if j == 0 else -1
            inland = xy[1 if start == 0 else -2] - xy[start]
            if float(inland @ direction) < .55 * float(np.linalg.norm(inland)):
                continue
            elevation = float(head_height + (d[j] @ direction) * grade) - road_lift
            reach = min(length * .90, max(APPROACH_RUN_M, 32. * abs(elevation - plan.z[start])))
            corrected = frportalprofiles.ease(xy, plan.z, (start, elevation, grade), reach)
            if corrected is plan.z:
                continue
            plan.z[:] = corrected
            pinned += 1
    return pinned


def _join(parts):
    vertices, triangles, uv = zip(*parts)
    offsets = np.cumsum([0] + [len(p) for p in vertices[:-1]])
    return np.concatenate(vertices), np.concatenate([t + i for t, i in zip(triangles, offsets)]), np.concatenate(uv)


def _loft(rings, caps=(True, True), repeat=4., v0=0., cap_faces=None):
    """Loft matching CCW rings with separate UVs on each hard corner."""
    n, corners, _ = rings.shape
    centres = rings.mean(axis=1)
    v = (np.r_[0., np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))] + v0) / repeat
    # Pair each point with the succeeding corner to build one side strip per edge.
    strips = np.stack((rings, np.roll(rings, -1, axis=1)), axis=2).transpose(1, 0, 2, 3)
    vertices = strips.reshape(-1, 3)
    widths = np.linalg.norm(strips[:, :, 1] - strips[:, :, 0], axis=-1) / repeat
    uvs = np.stack((np.stack((np.zeros_like(widths), widths), axis=-1),
                    np.broadcast_to(v[None, :, None], (corners, n, 2))), axis=-1).reshape(-1, 2)
    i = np.arange(corners)[:, None] * (2 * n) + 2 * np.arange(n - 1)[None, :]
    faces = np.stack((i, i + 1, i + 3, i, i + 3, i + 2), axis=-1).reshape(-1, 3)
    out = [(vertices, faces, uvs)]
    for k, cap in zip((0, -1), caps):
        if cap:
            points = rings[k]
            faces = cap_faces
            if faces is None:
                i = np.arange(1, len(points) - 1)
                faces = np.c_[np.zeros(len(i), dtype=int), i, i + 1]
            if k == 0:
                faces = faces[:, ::-1]
            u = points[1] - points[0]
            u /= np.linalg.norm(u)
            s = np.cross(u, points[-1] - points[0])
            w = np.cross(s / np.linalg.norm(s), u)
            out.append((points, faces, ((points - points[0]) @ np.column_stack((u, w))) / repeat))
    return _join(out)


def _box_girder(points, axes, heights):
    """The single trapezoidal steel deck beneath both paved carriageways."""
    lateral = np.c_[-axes[:, 1], axes[:, 0]]
    half = DECK_WIDTH / 2
    offsets = np.array([-half, -2., 2., half, 1.2, -1.2])
    xy = points[:, None, :2] + lateral[:, None, :] * offsets[None, :, None]
    # The lower central box carries the shared pylon. Hold the pavement elevation on each side,
    # including in installs with independently graded carriageways.
    west, east = (heights - .35).T
    bottom = heights.mean(axis=1) - DECK_DEPTH
    z = np.c_[west, bottom, bottom, east, east, west]
    return np.concatenate((xy, z[:, :, None]), axis=-1)


def _column(point, along, rows, section=CHAMFER):
    """Build a tapered column from (elevation, axis offset, length, width) cross-sections."""
    z, offset, length, width = np.asarray(rows).T
    across = np.array([-along[1], along[0]])
    x = offset[:, None] + section[None, :, 0] * (length[:, None] / 2.)
    y = section[None, :, 1] * (width[:, None] / 2.)
    xy = point[None, None, :2] + x[:, :, None] * along + y[:, :, None] * across
    return _loft(np.concatenate((xy, np.broadcast_to(z[:, None, None], (*xy.shape[:2], 1))), axis=-1))


def _pier(at, along, ground_fn, nominal_height):
    # Set the foundation beneath the lowest point of the footprint, including on its downhill face.
    cross = np.array([-along[1], along[0]])
    width = min(27., 10. + nominal_height * .073)
    footprint = np.vstack((at[:2], at[:2] + (8.6 * CHAMFER[:, :1]) * along +
                            (width * .5 * CHAMFER[:, 1:]) * cross))
    ground = np.asarray(ground_fn(footprint), float) if ground_fn is not None else np.empty(0)
    finite = ground[np.isfinite(ground)]
    head = at[2] - DECK_DEPTH + .10
    surveyed_foot = head - nominal_height - 2.
    foot = min(surveyed_foot, float(finite.min()) - 1.5) if len(finite) else surveyed_foot
    split = head - min(90., (head - foot) * .88)
    split_width = 10. + (width - 10.) * (head - split) / (head - foot)
    yield _column(at, along, ((foot, 0., 17.2, width), (split, 0., 17.2, split_width)))
    for sign in (-1., 1.):
        mid = (head + split) / 2.
        yield _column(at, along, ((split - .15, sign * 4.30, 8.6, split_width),
                                  (mid, sign * 4.98, 6.3, (split_width + 10.) / 2.),
                                  (head, sign * 5.65, 5., 10.)))


def _mast_half_length(h):
    return float(np.interp(h, (PYLON_JUNCTION, PYLON_HEIGHT), (9.70 / 2., 2.40 / 2.)))


def _pylon(at, along, foot_width):
    for sign in (-1., 1.):
        yield _column(at, along, ((at[2] - .12, sign * 5.65, 4.75, foot_width),
                                  (at[2] + 5.25, sign * 5.2, 4.75, foot_width),
                                  (at[2] + PYLON_JUNCTION + .12, sign * 2.41, 4.75, PYLON_WIDTH)), BEVEL)
    yield _column(at, along, ((at[2] + PYLON_JUNCTION, 0., 9.70, PYLON_WIDTH),
                              (at[2] + PYLON_HEIGHT, 0., 2.40, PYLON_WIDTH)), BEVEL)


def _stay(top, foot, radius):
    direction = top - foot
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0], 0.])
    normal /= np.linalg.norm(normal)
    second = np.cross(direction, normal)
    section = radius * (HEX[:, :1] * normal + HEX[:, 1:] * second)
    return _loft(np.stack((foot + section, top + section)), repeat=2.)

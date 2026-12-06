"""Ground French roadside signs on the same graded surface as the carriageway."""
from concurrent.futures import CancelledError

import numpy as np

import dnp


PAVEMENT_CLEARANCE_M = 2.65
GROUND_CLEARANCE_M = 1.95
MAX_POST_M = 4.35
WALL_MEMO_AREAS = 6
WALL_MEMO_SAMPLES = 16384
ROCK_CUT_PROBE_M = (0.75, 1.75, 3.0)


def supports(frame, elev, road, centre, travel, width, offsets, *, clearance=GROUND_CLEARANCE_M,
             road_clearance=PAVEMENT_CLEARANCE_M):
    """Return ground datum, post elevations and panel bottom for a buildable roadside site."""
    road, centre, travel = map(np.asarray, (road, centre, travel))
    across = np.array([travel[1], -travel[0]])
    feet = centre + width * np.asarray(offsets)[:, None] * across
    count = len(feet)
    delta = feet-road
    near_foot = feet[np.argmin((delta*delta).sum(axis=1))]
    shoulder = road + np.array([.55, .78])[:, None] * (near_foot-road)
    points = np.vstack((road, centre, feet, feet-.50*travel, feet+.50*travel, shoulder))
    lat, lon, _ = frame.enu_to_geodetic(points[:, 0], points[:, 1], 0.)
    height = np.asarray(elev(lat, lon), float)
    z = np.asarray(frame.geodetic_to_enu(lat, lon, np.broadcast_to(height, lat.shape))[2], float)
    if not np.isfinite(z).all():
        return None
    road_z, datum = z[:2]
    bases, behind, ahead = z[2:-2].reshape(3, count)
    if (min(datum, *bases, *z[-2:]) < road_z-2.35 or max(datum, *bases, *z[-2:]) > road_z+1.85
            or np.any(np.maximum(abs(behind-bases), abs(ahead-bases)) > .57)
            or np.ptp(bases) > 1.7):
        return None
    bottom = max(float(bases.max())+clearance, road_z+road_clearance)
    if bottom-min(bases) > MAX_POST_M or bottom-road_z > 4.35:
        return None
    from roads import CLIFF_WALLS_ON

    if CLIFF_WALLS_ON:
        # Motorway signs stream separately from the rock instances. Keep the
        # uphill panel edge clear of the steep cut that those instances dress.
        outward = across if dnp.dot(centre-road, across) >= 0. else -across
        edge = centre + outward * width/2
        cut = (edge + np.asarray(ROCK_CUT_PROBE_M)[:, None] * outward
               + np.array([-.65, 0., .65])[:, None, None] * travel)
        slope = _heights(frame, elev, cut.reshape(-1, 2)).reshape(3, -1)
        if not np.isfinite(slope).all() or np.any(slope > datum + np.array([1.85, 2.5, 3.5])):
            return None
    return float(datum), bases, float(bottom)


def _heights(frame, elev, points):
    lat, lon, _ = frame.enu_to_geodetic(points[:, 0], points[:, 1], 0.)
    return np.asarray(frame.geodetic_to_enu(lat, lon, elev(lat, lon))[2], float)


def _unobstructed(eye, target, faces):
    """Check the ray at the height where it crosses each opaque wall panel."""
    a, b, low, high = faces
    v = target[:2]-eye[:2]
    edge = b-a
    delta = a-eye[:2]
    denominator = v[0]*edge[:, 1]-v[1]*edge[:, 0]
    active = abs(denominator) > 1.e-9
    denom = np.where(active, denominator, 1.)
    t = (delta[:, 0]*edge[:, 1]-delta[:, 1]*edge[:, 0])/denom
    u = (delta[:, 0]*v[1]-delta[:, 1]*v[0])/denom
    z = eye[2]+t*(target[2]-eye[2])
    if low.ndim == 2:
        station = np.clip(u, 0., 1.)
        low = low[:, 0]+station*(low[:, 1]-low[:, 0])
        high = high[:, 0]+station*(high[:, 1]-high[:, 0])
    return not np.any(active & (t >= 0.) & (t <= 1.) & (u >= -.025) & (u <= 1.025)
                      & (z >= low-.15) & (z <= high+.14))


class NoiseSight:
    """A sign tile's lazy view of the same mapped walls used by the road renderer."""

    def __init__(self, frame, elev, md, decks=()):
        self.frame = frame
        self.elev = elev
        self.md = md
        self.decks = decks
        self._areas = {}
        self._cells = {}

    def _infra(self, key):
        if key not in self._cells:
            try:
                feats = self.md.cell(key, layers=('infrastructure',), kind='demand').layers.get('infrastructure')
            except CancelledError:
                raise
            except Exception:
                import revisit
                revisit.fault(here=True)
                feats = None
            self._cells[key] = feats
        return self._cells[key]

    def _walls(self, key, pavements):
        import euguardrails
        import fences
        import mapcells

        x, y = np.asarray(key)*128.
        box = (x-110., y-110., x+238., y+238.)
        x0, y0, x1, y1 = box
        lat, lon, _ = self.frame.enu_to_geodetic(np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), 0.)
        nearby = {}
        for cell in mapcells.cells_for_points(lat, lon, pad_lat=.00005, pad_lon=.00005):
            feats = self._infra(cell)
            if feats is None or not len(feats):
                continue
            boxes = feats.boxes(self.frame)
            hits = (boxes[:, 0] < x1) & (boxes[:, 2] > x0) & (boxes[:, 1] < y1) & (boxes[:, 3] > y0)
            if any(fences.kind_of(feats, i) == fences.G_WALL for i in np.flatnonzero(hits)):
                nearby[cell] = feats
        if not nearby:
            return ()

        plans = getattr(pavements, 'plans', None)
        if plans is None:
            return self._render_walls(box, nearby, pavements, self.elev)

        # Neighbouring sign tiles often inspect exactly the same wall area. The
        # source pavement context is stable and owns the small memo.
        site = (key, self.frame.lat0, self.frame.lon0, self.frame.h0, euguardrails.enabled())
        source = tuple(nearby.items())
        ribbons = [(float(deck.get('w', 0.)), np.asarray(deck.get('n', ()), float)) for deck in self.decks]
        decks = tuple((width, line.shape, line.tobytes()) for width, line in ribbons)
        with pavements.gore_lock:
            walls = plans.setdefault('fr-noise-sight', {})
            saved = walls.get(site)
        if saved is not None:
            cells, old_decks, probes, faces = saved
            if (decks == old_decks and len(cells) == len(source)
                    and all(cell == prev and feats is old for (cell, feats), (prev, old) in zip(source, cells))
                    and all(np.array_equal(self.elev(lat, lon), z, equal_nan=True) for lat, lon, z in probes)):
                return faces

        # Different tiles can have different elevation callbacks. Before reusing
        # faces, replay the exact DEM inputs used to fit and ground those faces.
        probes = []
        samples = 0

        def remember(lat, lon):
            nonlocal samples
            z = self.elev(lat, lon)
            samples += np.size(lat)
            if samples <= WALL_MEMO_SAMPLES:
                probes.append((np.array(lat, copy=True), np.array(lon, copy=True), np.array(z, copy=True)))
            return z

        faces = self._render_walls(box, nearby, pavements, remember)
        if samples <= WALL_MEMO_SAMPLES:
            with pavements.gore_lock:
                if site not in walls and len(walls) >= WALL_MEMO_AREAS:
                    walls.pop(next(iter(walls)))
                walls[site] = (source, decks, probes, faces)
        return faces

    def _render_walls(self, box, nearby, pavements, elev):
        import fences
        import grading
        import roads

        x0, y0, x1, y1 = box
        paths = []
        for fid, spec, line, width in pavements:
            if not (line[:, 0].min() < x1 and line[:, 0].max() > x0 and line[:, 1].min() < y1 and line[:, 1].max() > y0):
                continue
            for part in roads.clip_polyline(line[:, :2], *box):
                path, _ = grading.resample(part, 12.)
                paths.append((fid, spec._replace(width=width), np.column_stack((path, _heights(self.frame, elev, path)))))
        rows = fences.rows(self.frame, nearby.get, box, elev, decks=self.decks, roads=paths,
                           french=True, noise_only=True)
        faces = [fences.noise_face(row, endpoint_heights=True) for row in rows]
        if not faces:
            return ()
        endpoints, low, high = map(np.asarray, zip(*faces))
        return endpoints[:, 0], endpoints[:, 1], low, high

    def clear(self, sign, pavements):
        import exitsigns
        import furniture

        road = np.asarray(sign['road_point'])
        key = tuple(np.floor(road/128.).astype(int))
        if key not in self._areas:
            self._areas[key] = self._walls(key, pavements)
        faces = self._areas[key]
        if not faces:
            return True
        travel = np.asarray(sign['travel'])
        rows = [pavements[i] for i in exitsigns._near_rows(pavements, road, 4.)]
        near = exitsigns._nearest(road, rows)
        if near is None or near[0] > 4.:
            return False
        _, _, _, line, k, t, _, tangent = near
        line = line[:, :2]
        arc = furniture._arclen(line)
        station = arc[k]+t*(arc[k+1]-arc[k])
        direction = 1. if dnp.dot(tangent, travel) >= 0. else -1.
        points = []
        for distance in (45., 85., 26.):
            at = station-direction*distance
            if 0. <= at <= arc[-1]:
                points.append(furniture._at(line, np.array([at]))[0][0])
        # Source lines are often split right next to the sign. Keep a near sight
        # ray on the approach when the matched road piece starts at the station.
        eyes = np.asarray(points) if points else np.array([road])
        zs = _heights(self.frame, self.elev, eyes)+1.24
        right = np.array([travel[1], -travel[0]])
        mid = np.asarray(sign['centre'][:2])
        checks = [np.r_[mid+side*right*sign['width'], sign['bottom']+min(.37, sign['height']*.25)]
                  for side in (-.35, .35)]
        return any(all(_unobstructed(np.r_[q, z], target, faces) for target in checks) for q, z in zip(eyes, zs))

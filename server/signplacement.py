"""Building-aware sign positions and sight lines, using rendered wall footprints.

No runtime network beyond the map cells already used by a road tile. Unknown
facades never become wall mounts. All coordinates are in the tile's ENU frame.
"""

from dataclasses import dataclass
import math
import numpy as np
import dnp


def ring_of(points):
    p = np.asarray(points, float)
    if p.ndim != 2 or len(p) < 3 or p.shape[1] < 2:
        return None
    p = p[:, :2]
    if not np.isfinite(p).all():
        return None
    if len(p) > 1:
        p = p[dnp.norm(p - np.roll(p, 1, axis=0), axis=1) > 1e-6]
    if len(p) < 3:
        return None
    area = float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)))
    if abs(area) < 1e-5:
        return None
    return p if area > 0 else p[::-1]


def inside(p, ring):
    a = ring
    b = np.roll(ring, -1, axis=0)
    dy = b[:, 1] - a[:, 1]
    crossings = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    x = a[:, 0] + (p[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(abs(dy) > 1e-12, dy, 1.0)
    return bool(np.count_nonzero(crossings & (x > p[0])) % 2)


def distance(p, ring):
    a = ring
    d = np.roll(ring, -1, axis=0) - a
    t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    return float(dnp.norm(p - a - t[:, None] * d, axis=1).min())


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _segment_clears(a, b, ring, pad):
    if inside(a, ring) or inside(b, ring):
        return False
    v = b - a
    e = np.roll(ring, -1, axis=0) - ring
    den = cross(v, e)
    active = abs(den) > 1e-10
    t = cross(ring - a, e) / np.where(active, den, 1.0)
    u = cross(ring - a, v) / np.where(active, den, 1.0)
    if (active & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)).any():
        return False
    # Includes collinear grazing and very close wall edges.
    along = np.clip(((ring - a) * v).sum(1) / max(float(dnp.matmul(v, v)), 1e-12), 0, 1)
    edge_to_ray = float(dnp.norm(ring - a - along[:, None] * v, axis=1).min())
    return not min(distance(a, ring), distance(b, ring), edge_to_ray) < pad


def _outline_clears(footprint, edges, ring, pad):
    """Check a pair once instead of querying and projecting each side separately."""
    if inside(ring[0], footprint):
        return False
    if len(footprint) * len(ring) > 4096:
        # Keep the working arrays bounded for large, irregular map outlines.
        return all(_segment_clears(a, b, ring, pad) for a, b in zip(footprint, np.roll(footprint, -1, axis=0)))
    end = np.roll(ring, -1, axis=0)
    across = end[None, :, :] - ring[None, :, :]
    along = edges[:, None, :]
    delta = ring[None, :, :] - footprint[:, None, :]
    den = cross(along, across)
    active = np.abs(den) > 1e-10
    den = np.where(active, den, 1.0)
    t = cross(delta, across) / den
    u = cross(delta, along) / den
    if (active & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)).any():
        return False
    dy = across[0, :, 1]
    ordinate = footprint[:, None, 1]
    crosses = (ring[None, :, 1] > ordinate) != (end[None, :, 1] > ordinate)
    x = ring[None, :, 0] - delta[:, :, 1] * across[0, :, 0] / np.where(abs(dy) > 1e-12, dy, 1.0)
    if (np.count_nonzero(crosses & (x > footprint[:, None, 0]), axis=1) % 2).any():
        return False
    if pad == 0.0:
        return True
    # Every vertex against the other polygon's segments also covers collinear grazing.
    on_footprint = np.clip((delta * along).sum(2) / np.maximum((along * along).sum(2), 1e-12), 0, 1)
    if dnp.norm(delta - on_footprint[:, :, None] * along, axis=2).min() < pad:
        return False
    on_ring = np.clip((-delta * across).sum(2) / np.maximum((across * across).sum(2), 1e-12), 0, 1)
    return bool(dnp.norm(-delta - on_ring[:, :, None] * across, axis=2).min() >= pad)


@dataclass
class Wall:
    ring: np.ndarray
    bottom: float
    height: float
    floor_h: float
    key: str = ""


class Context:
    def __init__(self, rings=(), walls=(), ground=None, get_footprints=None):
        self.ground = ground
        self._get_footprints = get_footprints
        self._rocks = None
        if get_footprints is None:
            self._set_footprints(rings, walls)

    def add_rocks(self, rows):
        """Add the footprints of the same rock instances the tile will draw."""
        footprints = rock_footprints(rows)
        if footprints:
            self._rocks = Context([*(self._rocks.rings if self._rocks is not None else ()), *footprints])

    def _set_footprints(self, rings, walls):
        if hasattr(rings, 'lo') and hasattr(rings, 'hi'):
            # A raw outline's box still contains its normalized ring. Roads can
            # supply thousands of immutable, already indexed outlines here.
            self._rings, self.lo, self.hi = rings, rings.lo, rings.hi
            self._normalized = {}
        else:
            self._store_rings([r for p in rings if (r := ring_of(p)) is not None])
        self._walls = list(walls)
        self.wall_lo = np.asarray([w.ring.min(0) for w in self._walls]).reshape(-1, 2)
        self.wall_hi = np.asarray([w.ring.max(0) for w in self._walls]).reshape(-1, 2)

    def _store_rings(self, rings):
        self._rings = rings
        self.lo = np.asarray([r.min(0) for r in rings]).reshape(-1, 2)
        self.hi = np.asarray([r.max(0) for r in rings]).reshape(-1, 2)
        self._normalized = None

    def _load_footprints(self):
        if self._get_footprints is not None:
            self._set_footprints(*self._get_footprints())
            self._get_footprints = None

    @property
    def walls(self):
        self._load_footprints()
        return self._walls

    @property
    def rings(self):
        """The normalized list used by callers that inspect individual footprints."""
        self._load_footprints()
        if self._normalized is not None:
            self._store_rings([r for i in range(len(self._rings)) if (r := self._ring(i)) is not None])
        return self._rings

    def _near_bounds(self, lo, hi):
        self._load_footprints()
        return np.flatnonzero((self.lo[:, 0] <= hi[0]) & (self.lo[:, 1] <= hi[1])
                              & (self.hi[:, 0] >= lo[0]) & (self.hi[:, 1] >= lo[1]))

    def _near(self, lo, hi):
        self.rings  # Restore the public list's indices when source rings were deferred.
        return self._near_bounds(lo, hi)

    def _ring(self, i):
        if self._normalized is None:
            return self._rings[i]
        if i not in self._normalized:
            self._normalized[i] = ring_of(self._rings[i])
        return self._normalized[i]

    def clear(self, point, pad=0.15):
        p = np.asarray(point)[:2]
        if self._rocks is not None and not self._rocks.clear(p, pad):
            return False
        for i in self._near_bounds(p - pad, p + pad):
            r = self._ring(i)
            if r is not None and (inside(p, r) or distance(p, r) < pad):
                return False
        return True

    def clear_polygon(self, footprint, pad=0.15, *, omit=None):
        """Check the complete footprint, optionally skipping one source outline by index."""
        footprint = ring_of(footprint)
        if footprint is None:
            return False
        if self._rocks is not None and not self._rocks.clear_polygon(footprint, pad):
            return False
        near = self._near_bounds(footprint.min(0) - pad, footprint.max(0) + pad)
        if omit is not None:
            near = near[near != omit]
        if not len(near):
            return True
        ends = np.roll(footprint, -1, axis=0)
        if pad < 0.0:
            if any(inside(r[0], footprint) for i in near if (r := self._ring(i)) is not None):
                return False
            return all(self.visible(a, b, pad, omit=omit) for a, b in zip(footprint, ends))
        edges = ends - footprint
        return all(_outline_clears(footprint, edges, r, pad) for i in near if (r := self._ring(i)) is not None)

    def visible(self, eye, target, pad=0.06, *, omit=None):
        a = np.asarray(eye)[:2]
        b = np.asarray(target)[:2]
        if self._rocks is not None and not self._rocks.visible(a, b, pad):
            return False
        lo = np.minimum(a, b) - pad
        hi = np.maximum(a, b) + pad
        for i in self._near_bounds(lo, hi):
            if i == omit:
                continue
            r = self._ring(i)
            if r is not None and not _segment_clears(a, b, r, pad):
                return False
        return True

    def post(self, q, front, width, eyes):
        probes = span(q, front, width)
        return self.visible(probes[0], probes[-1], 0.16) and all(
            self.visible(eye, p) for eye in eyes for p in probes
        )

    def z(self, q, default):
        if self.ground is None:
            return float(default)
        return float(np.asarray(self.ground(np.array([q[0]]), np.array([q[1]]))).ravel()[0])

    def mounts(self, c, u, width, height, line=None):
        """Sorted blank upper-ground-floor strips on known rendered facades."""
        import furniture as f

        c = np.asarray(c)[:2]
        u = np.asarray(u)[:2]
        found = []
        walls = self.walls
        near = np.flatnonzero(
            np.all(self.wall_lo <= c + 25.0, axis=1) & np.all(self.wall_hi >= c - 25.0, axis=1)
        )
        for idx in near:
            wall = walls[idx]
            if wall.floor_h < 2.85 or wall.height < 2.85:
                continue
            # Above the first row of windows/trim, below the next floor's band.
            z = wall.bottom + 2.40 + height / 2
            if z + height / 2 > wall.bottom + min(wall.floor_h - 0.10, wall.height - 0.20):
                continue
            for i, a in enumerate(wall.ring):
                e = wall.ring[(i + 1) % len(wall.ring)] - a
                length = dnp.norm(e)
                if length < width + 0.8:
                    continue
                d = e / length
                out = np.array([d[1], -d[0]])
                for s in (width / 2 + 0.40, length - width / 2 - 0.40):
                    p = a + d * s + out * 0.034
                    along = float(dnp.matmul(p - c, u))
                    if not -3.0 < along < 24.0 or dnp.norm(p - c) > 25.0:
                        continue
                    if line is not None:
                        station = float(f._project(line, p[None, :])[0])
                        if station > 24.0:
                            continue
                        eyes, _ = f._at(
                            line, np.array([max(3.0, station), station + 9.0, station - 9.0])
                        )
                        eyes = eyes[:, :2]
                    else:
                        road = c + u * max(3.0, along)
                        eyes = [road, road + u * 9, road - u * 9]
                    view = eyes[0] - p
                    if float(dnp.matmul(view, out)) < 0.8:
                        continue
                    probes = [p + d * v for v in (-width / 2, 0.0, width / 2)]
                    if not self.visible(probes[0], probes[-1], 0.025):
                        continue
                    # Roadside sight line plus at least one driving approach.
                    seen = [all(self.visible(eye, q, 0.02) for q in probes) for eye in eyes]
                    if not seen[0] or sum(seen) < 2:
                        continue
                    found.append((float(dnp.norm(p - c)), wall.key, i, s, np.r_[p, z], out))
        return sorted(found, key=lambda v: v[:4])


def span(q, front, width):
    q = np.asarray(q)[:2]
    front = np.asarray(front)[:2]
    axis = np.array([front[1], -front[0]])
    return [q + axis * s for s in (-width / 2, 0.0, width / 2)]


def rock_footprints(rows):
    """Conservative projected bounds for the generated cliff and boulder models."""
    from roads import CLIFF_SHAPES, CLIFF_TALL_M

    result = []
    for group, x, y, _z, yaw, scale, height, *_ in rows:
        if group == 'cliff':
            source_h, _, front, width, depth = CLIFF_SHAPES[int(height >= CLIFF_TALL_M)]
            sc = scale * height / source_h
            half, near, far = width * sc / 2, -front * sc, (depth - front) * sc
        elif group == 'slope_rock' or group.startswith('talus_'):
            # Include shapes with wide pivots and the extra projection of a tilted instance.
            half = scale * height * (1.05 if group == 'slope_rock' else 2.25)
            near, far = -half, half
        else:
            continue
        angle = math.radians(yaw)
        c, s = math.cos(angle), math.sin(angle)
        axes = np.array([[c, s], [-s, c]])
        margin = .25
        half += margin
        corners = np.array([[-half, near-margin], [half, near-margin], [half, far+margin], [-half, far+margin]])
        result.append(corners @ axes + [x, y])
    return result


def pavement(lines, rings=()):
    """Use rendered ribbon widths and mitres. Half-widths can vary by deck segment."""
    import signroads

    outlines = []
    for half, line in lines:
        if len(line) < 2:
            continue
        width = 2 * np.asarray(half)
        if width.ndim:
            # Each join must cover the wider of its two adjacent segments.
            width = np.concatenate((width[:1], np.maximum(width[:-1], width[1:]), width[-1:]))
        outlines.append(signroads.polygon(np.asarray(line), width))
    return Context([*outlines, *rings])


def road_pavement(chunks, roads, drives=(), *, ground_only=False, pads=()):
    """Motor pavement from the rendered ribbons, filled junctions and driveways."""
    import roadmesh
    import roads as roadsmod

    materials = {roadsmod.LOOK[k]['m'] for k in ('paved', 'cobble')} | {roadsmod.CONCRETE['m']}
    nonmotor = ('footway', 'pedestrian', 'cycleway', 'path', 'steps', 'bridleway', 'track')
    other = {ident for ident, spec, _, _ in roads if spec.cls in nonmotor}
    ribbons, rings = [], list(pads)
    for chunk in chunks:
        if (chunk.get('m') not in materials or chunk.get('fid') in other or chunk.get('rs_hide')
                or chunk.get('rs_mark') or chunk.get('tunnel')
                or ground_only and (chunk.get('deck') or 'deck_z' in chunk)):
            continue
        if len(chunk.get('poly', ())) >= 3:
            rings.append(chunk['poly'])
        elif 'T' in chunk and len(chunk.get('xy', ())):
            rings.extend(np.asarray(chunk['xy'])[np.asarray(chunk['T'], dtype=int)])
        elif len(chunk.get('n', ())) >= 2:
            ribbons.append(chunk)
    for chunk in drives:
        if len(chunk.get('poly', ())) >= 3:
            rings.append(chunk['poly'])
        elif len(chunk.get('n', ())) >= 2:
            ribbons.append(chunk)
    for left, right, *_ in roadmesh.ribbons(ribbons):
        rings.append(np.vstack((left, right[::-1])))
    return pavement([(spec.width / 2, p) for ident, spec, p, _ in roads
                     if ident not in other and spec.kind in ('paved', 'cobble') and len(p) >= 2], rings)


def arm_line(lines, arm):
    """Polyline leading out of the junction on this exact feature part."""
    fid, _, u, c, start, *_ = arm
    for p in lines.get(fid, ()):
        line = p if start else p[::-1]
        if dnp.norm(line[0, :2] - c[:2]) > 1e-5:
            continue
        d = line[1, :2] - line[0, :2]
        norm = dnp.norm(d)
        if norm > 1e-5 and float(dnp.matmul(d, u)) / norm > 0.999:
            return line
    return None


def for_tile(frame, tx, ty, md, items, skip=frozenset()):
    # A motorway or rural tile may never need to look up any building outlines.
    return Context(get_footprints=lambda: _tile_footprints(frame, tx, ty, md, items, skip))


def _tile_footprints(frame, tx, ty, md, items, skip):
    import buildings
    import roads

    x0, y0, _, _ = roads.tile_bbox(tx, ty)
    rings = buildings.near_rings(frame, tx, ty, md, margin=56.0, skip=skip)
    cover = []
    walls = []
    drawn = set()
    key = lambda r: tuple(sorted(map(tuple, np.round(r, 2))))
    for spec, gmin, gmax in items or ():
        if (spec.min_h or 0.0) > 0.5 or spec.ship or spec.deck:
            continue
        raw = ring_of(spec.ring + [x0, y0])
        if raw is not None:
            drawn.add(key(raw))
        r = ring_of(buildings.drawn_ring(spec) + [x0, y0])
        if r is None:
            continue
        cover.append(r)
        # Projecting balconies/timber braces are not represented by a plain wall.
        if (
            spec.shop
            or spec.plain
            or spec.wall
            or spec.porch
            or spec.portal
            or (
                spec.fr_house
                and (
                    spec.fr_house.get("balcony")
                    or spec.fr_house.get("family") in {"chalet", "timber", "basque_frame"}
                )
            )
        ):
            continue
        base = buildings.base_z(spec, gmin, gmax) + (spec.min_h or 0.0)
        walls.append(Wall(r, float(base), float(spec.height), float(spec.floor_h), str(spec.seed)))
    # Nearby pitched houses may occupy their enclosing box. The actual drawn
    # footprint always wins when we have the matching local building plan.
    for r in rings:
        r = ring_of(r)
        if r is None or key(r) in drawn:
            continue
        c, u, L, W = buildings.oriented_box(r)
        v = np.array([-u[1], u[0]])
        cover.append(
            np.array([c - u * L - v * W, c + u * L - v * W, c + u * L + v * W, c - u * L + v * W])
        )
    return cover, walls

"""Bake French field relief into the terrain heights that are already streamed and cached."""
import math
import time

import numpy as np

import fast
import geodesy
import heightmap
import revisit
import surface


ROAD_HALO_M = 80.
RELIEF_SQUARE_M = 2.


def _coords(frame, xs, ys):
    if type(frame) is geodesy.EnuFrame:
        return fast._ef.block_coordinates(xs, ys, frame.origin, frame.rot)
    lat, lon, _ = frame.enu_to_geodetic(xs, ys[:, None], 0.)
    return np.broadcast_arrays(lat, lon)


class FieldHeights:
    """Read a block's existing cached scenery once, then change only newly sampled terrain chunks."""

    def __init__(self, frame, surveys, cx, cy, size):
        self.frame, self.surveys, self.size = frame, surveys, size
        self.x0 = heightmap.lattice_index(cx, size) * heightmap.SQUARE
        self.y0 = heightmap.lattice_index(cy, size) * heightmap.SQUARE
        self.read = None
        self.incomplete = set()
        self.waiting = set()
        self.seconds = 0.

    def _inputs(self):
        if self.read is not None:
            return self.read
        edge = self.size * heightmap.SQUARE + ROAD_HALO_M
        x = self.x0 + np.array([-ROAD_HALO_M, edge])
        y = self.y0 + np.array([-ROAD_HALO_M, edge])
        lat, lon = _coords(self.frame, x, y)
        with revisit.scope() as reads:
            land = self.surveys.lots(lat, lon, waiting=self.waiting)
            fields = any(f is not None and len(f) and f.attrs.get('class') is not None
                         and 'farmland' in f.attrs['class'] for f in land)
            roads, complete = self.surveys.roads(lat, lon, waiting=self.waiting) if fields else ([], True)
        self.read = land, [layer for layer in roads if layer is not None], fields, reads.complete and complete and not self.waiting
        return self.read

    def _patch(self, x0, y0, size, land, roads):
        import farmrelief
        import farmrelief_mask

        stride = int(RELIEF_SQUARE_M / heightmap.SQUARE)
        halo = int(math.ceil(farmrelief.FADE_M / RELIEF_SQUARE_M)) + 1
        count = math.ceil(size / stride) + (stride - 1)
        shift = (np.arange(count + 2 * halo, dtype=np.float64) - halo) * RELIEF_SQUARE_M
        lat, lon = _coords(self.frame, x0 + shift, y0 + shift)
        waiting = set()
        classes, complete = self.surveys.classes(lat, lon, waiting=waiting)
        if waiting or not complete:
            self.waiting.update(waiting)
            return None, False
        origin = x0 + shift[0], y0 + shift[0]
        blocked = farmrelief_mask.blocked(self.frame, lat, lon, self.surveys.md, origin=origin,
                                          square=RELIEF_SQUARE_M, classes=classes, land=land, road_layers=roads)
        if blocked is None:
            return None, False
        offset = farmrelief.offset(self.frame, lat, lon, land, classes, blocked, origin=origin, square=RELIEF_SQUARE_M)
        if offset is None:
            return None, True
        patch = offset[halo:halo + count, halo:halo + count]
        if stride == 1:
            return patch, True
        # The same globally aligned samples are shared by high and low terrain detail. Reuse them on the 1 m grid.
        interp = np.empty((count, size), np.float32)
        interp[:, ::2] = patch[:, :math.ceil(size / 2)]
        interp[:, 1::2] = .5 * (patch[:, :size//2] + patch[:, 1:size//2 + 1])
        out = np.empty((size, size), np.float32)
        out[::2] = interp[:math.ceil(size / 2)]
        out[1::2] = .5 * (interp[:size//2] + interp[1:size//2 + 1])
        return out, True

    def _retry(self, x, y, size):
        # A temporarily flat patch stays playable. Its memory chunks can be retried once the side data arrives.
        step = heightmap.CHUNK * heightmap.SQUARE
        self.incomplete.update((i, j) for i in range(math.floor(x / step), math.ceil((x + size * heightmap.SQUARE) / step))
                               for j in range(math.floor(y / step), math.ceil((y + size * heightmap.SQUARE) / step)))
        revisit.fault(here=True)

    def add(self, lat, lon, z):
        started = time.perf_counter()
        try:
            land, roads, fields, ready = self._inputs()
            if not fields and ready:
                return z
            if lat.ndim == 2:
                # A cold block makes one rectangular elevation request.
                if lat.shape != (self.size, self.size):
                    return z
                if ready:
                    bump, ready = self._patch(self.x0, self.y0, self.size, land, roads)
                    if bump is not None:
                        return z + bump
                if not ready:
                    self._retry(self.x0, self.y0, self.size)
                return z
            # The native chunk builder asks for missing chunks in complete, row-major groups.
            side = heightmap.CHUNK
            if lat.size % (side * side):
                return z
            count = side * side
            x, y, _ = self.frame.geodetic_to_enu(lat[::count], lon[::count], 0.)
            span = side * heightmap.SQUARE
            x, y = np.rint(x / span) * span, np.rint(y / span) * span
            result = z
            for i, (cx, cy) in enumerate(zip(x, y)):
                if not ready:
                    self._retry(cx, cy, side)
                    continue
                bump, kept = self._patch(cx, cy, side, land, roads)
                if not kept:
                    self._retry(cx, cy, side)
                elif bump is not None:
                    if result is z:
                        result = z.copy()
                    result[i*count:(i+1)*count] += bump.ravel()
            return result
        finally:
            self.seconds += time.perf_counter() - started


def for_block(frame, surveys, cx, cy, size):
    if surveys is None:
        return None
    import franceroads

    if not franceroads.ON:
        return None
    lat, lon, _ = frame.enu_to_geodetic(cx, cy, 0.)
    return FieldHeights(frame, surveys, cx, cy, size) if surface.french_field_style(float(lat), float(lon)) else None

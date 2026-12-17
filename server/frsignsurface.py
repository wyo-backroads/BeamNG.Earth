"""Extra ground clearance for French guides at a welded merge, fork or lane transition.

A welded pavement can extend outside both source-road ribbons. Its outline is an
obstacle only. Keeping it out of the road list preserves source IDs, lane votes and
the choice of approach in adjacent sign tiles.
"""
from collections import OrderedDict
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import threading

import numpy as np

import exitsigns
import mapcells
import pools
import revisit
import roadsurf3


CELL_M = 512.
MARGIN_M = 80.  # larger than the widest shared gantry and its footing search
MAX_CELLS = 24
_tile_reads = ContextVar("sign_surface_reads", default=None)


def _repeat(status):
    short, lidar, until = status
    if short:
        revisit.fault(here=True)
    if lidar:
        revisit.fault(lidar=True)
    if until is not None:
        revisit.expires(until)


@contextmanager
def sign_tile():
    """One tile must see one answer for an unresolved merge, even across
    different candidate footings. The next tile can retry immediately."""
    token = _tile_reads.set((OrderedDict(), {}))
    try:
        yield
    finally:
        _tile_reads.reset(token)


class Ground:
    """Lazy outline-only queries shared by signs using the same road source."""
    def __init__(self, cell, urban, widths):
        self.cell, self.urban, self.widths = cell, urban, widths
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        self.warned = False

    def boundaries(self, frame, left_hand, point):
        x, y = (float(v)//CELL_M * CELL_M for v in point[:2])
        key = (frame.lat0, frame.lon0, frame.h0, left_hand, x, y)
        pending, snapshot = _tile_reads.get() or (None, {})
        if pending is not None and (self, key) in pending:
            result, status = pending[self, key]
            _repeat(status)
            return result
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        box = (x-MARGIN_M, y-MARGIN_M, x+CELL_M+MARGIN_M, y+CELL_M+MARGIN_M)

        def road_cell(k):
            import mapdata

            layer = self.cell(k)
            if layer is None or not mapdata._lane_context_whole(layer):
                revisit.fault(here=True)
            return layer

        with revisit.scope(local=True) as read:
            # Adjacent sign stations need overlapping home graphs. Borrow the
            # renderer's snapshot only inside this tile and carry its faults on
            # every reuse. Never put outputs derived from short graphs in the LRU.
            if snapshot.get("source") != (self, key[:4]):
                snapshot.clear()
                snapshot.update(source=(self, key[:4]), memo={})
            if "status" in snapshot:
                _repeat(snapshot["status"])
            try:
                got = roadsurf3.tile_surface(frame, box, road_cell, self.urban, self.widths, left_hand,
                                             country="FR", outlines_only=True, build_memo=snapshot["memo"])
            except (CancelledError, MemoryError, pools.Abandoned, mapcells.CellBudgetExceeded):
                raise
            except Exception as exc:
                # A remote branch missing during streaming must not take the known approach
                # and its guides with it. The ordinary source ribbons remain available.
                revisit.fault(here=True)
                if not self.warned:
                    self.warned = True
                    logging.getLogger("earthd.signs").warning("Sign pavement using source widths: %s", exc)
                got = None
            status = read.n, read.lidar, read.until
            snapshot["status"] = status
            if (len(snapshot["memo"].get("event_windows", ())) >= MAX_CELLS or
                    len(snapshot["memo"].get("features", ())) >= 64):
                snapshot.clear()
        polys = []
        for ring in (got or {}).get("outlines", ()):
            if len(ring) < 3 or not np.isfinite(ring).all():
                continue
            if np.any(ring.max(axis=0) < box[:2]) or np.any(ring.min(axis=0) > box[2:]):
                continue
            polys.append(ring.copy() if np.array_equal(ring[0], ring[-1]) else np.vstack((ring, ring[0])))
        result = tuple(polys)
        if read.inputs_complete:
            with self.lock:
                self.cache[key] = result
                while len(self.cache) > MAX_CELLS:
                    self.cache.popitem(last=False)
        elif pending is not None:
            pending[self, key] = result, status
            if len(pending) > MAX_CELLS:
                pending.popitem(last=False)
        return result


def outlines(rows, at):
    """Keep indices for all ordinary roads. Append only nearby welded pavement for clearance."""
    base = exitsigns._outlines(rows)
    lookup = getattr(rows, 'welded', None)
    if lookup is None:
        return base
    extra = lookup(at)
    if not extra:
        return base
    import signroads

    result = signroads.Outlines(extra)
    # A source neighbourhood can have thousands of local streets. Reuse their
    # prepared bounds rather than reducing every polygon again at each station.
    result[:0] = base
    result.lo = np.concatenate([base.lo, result.lo])
    result.hi = np.concatenate([base.hi, result.hi])
    return result


def deck_section(vertices, triangles, point, travel, level):
    """Cut the drawn deck tops at a sign station. Keep only the connected carriageway
    containing the matched approach. Overpasses and separated twins do not widen it."""
    tri = np.asarray(vertices, float)[np.asarray(triangles, np.int64)]
    if not len(tri):
        return None
    import dnp

    delta = tri[:, :, :2] - point
    along = (delta * travel).sum(axis=2)
    crossing = (along.min(axis=1) <= 0.) & (along.max(axis=1) > 0.)
    if not crossing.any():
        return None
    xyz = tri[crossing]
    s = along[crossing]
    t = np.roll(s, -1, axis=1)
    cut = (s > 0.) != (t > 0.)
    start, end = xyz[cut], np.roll(xyz, -1, axis=1)[cut]
    section = start + ((s[cut] / (s[cut] - t[cut]))[:, None]) * (end - start)
    offsets = dnp.matmul(section[:, :2] - point, np.array([travel[1], -travel[0]]))
    lines = []
    for a, b in np.c_[offsets, section[:, 2]].reshape(-1, 2, 2):
        if a[0] > b[0]:
            a, b = b, a
        if b[0] - a[0] > 1e-6 and max(abs(a[1]-level), abs(b[1]-level)) < 1.5:
            lines.append((a[0], b[0], a[1], b[1]))
    span = None
    for lo, hi, z0, z1 in sorted(lines):
        if span is None or lo > span[1] + .02:
            if span is not None and span[0] <= 0. <= span[1]:
                break
            span = [lo, hi, z0, z1, max(z0, z1)]
        else:
            if hi > span[1]:
                span[1], span[3] = hi, z1
            span[4] = max(span[4], z0, z1)
    if span is not None and span[0] < 0. < span[1]:
        return tuple(map(float, span))
    return None


class Deck:
    """A sign build's on-demand deck top, borrowed from the same kernel as the deck seat."""
    def __init__(self, frame, view):
        self.frame, self.view = frame, view
        self.cache = OrderedDict()

    def section(self, fid, at, travel, z):
        import roadsys

        feature = roadsys.feature(fid)
        x, y = (float(v)//128. * 128. for v in at[:2])
        key = feature, x, y
        if key not in self.cache:
            # Keep a full gantry's reach outside the quantised station box.
            box = (x-MARGIN_M, y-MARGIN_M, x+128.+MARGIN_M, y+128.+MARGIN_M)
            try:
                top = roadsys.deck_tops(self.frame, box, self.view, 'FR', box, [feature])
            except (CancelledError, MemoryError, pools.Abandoned, mapcells.CellBudgetExceeded):
                raise
            except Exception:
                # Existing solved profiles are the fallback when a neighbor is unavailable.
                revisit.fault(here=True)
                return None
            if top[0] != 'ok':
                if top[0] != 'none':
                    revisit.fault(here=True)
                return None
            self.cache[key] = top[1:3]
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        return deck_section(*self.cache[key], at, travel, z)

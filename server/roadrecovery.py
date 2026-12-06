"""Let optional scene layers fail independently of a road geotile's geometry."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
import logging


log = logging.getLogger('earthd.roads')
_current = ContextVar('road_detail_recovery', default=None)


@contextmanager
def scope(key):
    """Record omitted layers for this geotile alone, including in pre-cache jobs."""
    omitted = []
    token = _current.set((key, omitted))
    try:
        yield omitted
    finally:
        _current.reset(token)


def detail(layer, build, *args, fallback=None, recovery_tile=None, **kwargs):
    """Run a replaceable detail batch. A standalone batch may supply its tile for recovery."""
    import fast
    import pools
    import revisit

    try:
        return build(*args, **kwargs)
    except (CancelledError, pools.Abandoned, revisit.StaleMiss, fast.NativeMissing, MemoryError, SystemError):
        raise
    except Exception as exc:
        active = _current.get()
        if active is None and recovery_tile is None:
            raise
        key, omitted = active if active is not None else (recovery_tile, [])
        revisit.fault(here=True)
        if layer not in omitted:
            omitted.append(layer)
            log.warning('road geotile %s: omitted %s after %s: %s', key, layer, type(exc).__name__, exc)
        return fallback

"""Road-relative panel requests shared by country sign planners.

The directed path is in metres, in the order seen by the driver. A positive
side is on the driver's right. Station and allowed travel are arc lengths on
that path. M1 references the nominal station, M2 describes a fixed extent.
No placement changes the path or the underlying lane plan.
"""
from dataclasses import dataclass, KW_ONLY

import numpy as np


@dataclass(frozen=True, eq=False)
class Event:
    key: str
    code: str
    line: np.ndarray
    station: float
    width: float
    source: str
    _: KW_ONLY
    side: int = 1
    value: object = None
    plate: tuple | None = None
    lower: str | None = None
    fast: bool = False
    shift: float = 0.
    group: str = ''


def stack(sizes, gap):
    """Nominal envelope and centres, top panel first."""
    import fast
    return fast._ef.sign_stack(list(sizes), gap)


def stations(event, sight):
    """Sample the approach, retaining true distance to a fixed event."""
    import fast
    metric = event.plate and event.plate[0] in ('M1', 'M2')
    return fast._ef.sign_stations(np.ascontiguousarray(event.line, np.float64),
                                  event.station, event.shift, float(event.plate[1]) if metric else 0.,
                                  bool(metric and event.plate[0] == 'M2'), sight)


def metric_text(metres):
    """French-style SI label. Round locally, after siting, to the nearest metre."""
    m = int(float(metres) + .5)
    if m < 1:
        raise ValueError("positive distance required")
    if m < 1000:
        return f'{m} m'
    # Do not turn a station moved by a few metres into a spurious tenth of a km.
    return ('%.2f' % (m/1000.)).rstrip('0').rstrip('.').replace('.', ',') + ' km'


def mount(event, poses, width, clearance, mesh, supports, *, margin, setbacks):
    """Fit one board on its original verge using the same barriers and
    footprints as the other road details. Lock ownership before trying
    alternatives. A fallback cannot silently migrate into the next tile.
    """
    import geotiles
    if not poses or event.side not in (-1, 1) or event.width <= 0.:
        return None
    offset = event.width*.5 + width*.5 + margin
    for i, (s, distance, x, y, height, u, v, x1, y1, x2, y2) in enumerate(poses):
        road = np.array((x, y))
        travel = np.array((u, v))
        right = np.array((v, -u))*event.side
        if i == 0 and not geotiles.box_owns(clearance.box, *(road + right * offset)):
            return None
        if not np.isfinite(height):
            height = clearance.obstacles.z(road, np.nan)
        if not np.isfinite(height):
            continue
        eyes = np.array([[x1, y1], [x2, y2]])
        for extra in setbacks:
            q = road + right*(offset+extra)
            if mesh.excluded(q, width) or not clearance.face(q, height, travel, width, eyes):
                continue
            bases = supports(road, height, q, travel, width)
            if bases is not None:
                return (q, travel, s, distance, bases)
    return None

"""French approach signs from directed, public parking access evidence.

The builder walks OSM node IDs, not centre-to-centre distances. This pass
binds the small set of local stations to the actual rendered road and its
permitted direction. Entrance boards and ticket machines stay with the
existing parking kit. Explicit sign pins always have first claim.
"""
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import frlocaldirections
import frparkingkit
import frregulatorysigns
import frrestrictionevents as controls
import furniture
from signpanels import Event


DATA = Path(__file__).with_name('data') / 'fr_parking_approaches.json.gz'
LOCAL = frozenset(('unclassified', 'service', 'residential', 'living_street'))


@lru_cache(maxsize=1)
def version():
    try:
        digest = hashlib.sha256(DATA.read_bytes()).hexdigest()[:16]
    except OSError:
        digest = 'missing'
    return 'fr-parking-approaches-1:' + digest


@lru_cache(maxsize=1)
def _index():
    try:
        catalogue = json.loads(gzip.decompress(DATA.read_bytes()))
    except (ValueError, OSError, EOFError):
        return {}
    if catalogue.get('format') != 1:
        return {}
    by_way = defaultdict(list)
    for row in catalogue['approaches']:
        by_way[row[4]].append(row)
    for row in catalogue.get('restrictions', ()):
        by_way[row[4]].append([*row, 0, True, None, None, ()])
    return by_way


def plans(frame, roads, box, *, way_ids, mapped_sites=(), records=()):
    """One event per approach, on the driver's right. Never copy a
    prohibition to another road, the exit, or the rest of a parking area.
    """
    by_way, found = _index(), defaultdict(list)
    for fid, spec, line, _ in roads:
        way = way_ids.get(fid)
        if (way not in by_way or spec.cls not in LOCAL or spec.kind not in ('paved', 'cobble')
                or getattr(spec, 'link', False) or len(line) < 2):
            continue
        p = np.asarray(line, float)[:, :3]
        length = float(furniture._arclen(p)[-1])
        if length >= 3.:
            found[way].append(controls.Road(str(fid), spec, p, length))
    if not found:
        return []
    rows = [r for way in sorted(found) for r in by_way[way]]
    lon, lat = np.asarray([r[:4] for r in rows], float).reshape(-1, 2).T / 1.e7
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    xy = np.column_stack((x, y)).reshape(-1, 2, 2)
    events = []
    for (point, ray), (x, y, _, _, way, cm, restricted, lot, aisle, _route) in zip(xy, rows):
        if not frlocaldirections._near_box(box, point, 18.):
            continue
        hit = controls._match(found[way], point, ray-point, outgoing=True)
        if hit is None:
            continue
        road, direction, s, _ = hit
        if not cm:
            events.append(Event(f'pedestrians/{way}/{x},{y}', 'B9A', road.directed(direction), s,
                                road.spec.width, f'OSM foot=no w{way}'))
            continue
        source = 'OSM parking w%d via w%d' % (lot, aisle)
        if restricted:
            source += ' + foot=no w%d' % way
        events.append(Event(f'parking/{way}/{aisle}/{lot}/{x},{y}', 'C1A', road.directed(direction), s,
                            road.spec.width, source, plate=('M1', cm/100.),
                            lower='B9A' if restricted else None, shift=0. if restricted else 6.))
    if not events:
        return []
    pins = frregulatorysigns.nearby(frame, box, 35.)
    # A pre-existing paid, disc or garage indication must not gain a
    # second, plain P at its own position. The parking kit performs the
    # reciprocal check for entrance markers drawn later in blockworker.
    occupied = [dict(r, codes=('C1A',)) for r in records
                if (r.get('kind') in ('parking', 'parking_entrance') or
                    frparkingkit.PARKING_CODES.intersection(r.get('codes') or (r.get('code'),)))]
    return controls._combine(events, (*records, *occupied), (*pins, *mapped_sites))

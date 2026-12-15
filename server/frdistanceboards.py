"""Estimated French motorway distance boards from a small, offline routing index."""
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import dnp


DATA = Path(__file__).with_name('data') / 'fr_distance_boards.json.gz'
SPACING_M = 20000.
GRID = 10
STATION_OFFSETS_M = (0., -20., 20., -40., 40., -60., 60.)
HALO_M = 45. + max(STATION_OFFSETS_M)  # A shifted station and its shoulder can span tiles.
MEASURED_GAP_M = 4500.


def _cell(lon, lat):
    return math.floor(lon * GRID), math.floor(lat * GRID)


class Index:
    def __init__(self, rows):
        self.cells = defaultdict(list)
        for row in rows:
            self.cells[_cell(*row['point'])].append(row)

    def query(self, west, south, east, north):
        x0, y0 = _cell(west, south)
        x1, y1 = _cell(east, north)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                for row in self.cells.get((x, y), ()):
                    lon, lat = row['point']
                    if west <= lon <= east and south <= lat <= north:
                        yield row


@lru_cache(maxsize=1)
def _load():
    try:
        raw = DATA.read_bytes()
        package = json.loads(gzip.decompress(raw))
        if package['format'] == 2 and package['spacing_m'] == SPACING_M:
            if not package.get('policy_revision') or not isinstance(package['stations'], list):
                raise ValueError('Missing route policy')
            package['stations'] = [r for r in package['stations'] if isinstance(r, dict) and not r.get('exclude')]
            for row in package['stations']:
                names, distances = row['label']['names'], row['label']['distances']
                if not names or len(names) != len(distances) or len(row.get('evidence', ())) != len(names):
                    raise ValueError('Incomplete station metadata')
            return ('fr-distance:' + hashlib.sha256(raw).hexdigest(), Index(package['stations']))
    except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError):
        pass
    return None, Index(())


def version():
    return _load()[0]


def _measured_near(frame, point, travel, ways, objects):
    import exitsigns
    import frhighwaysigns

    for obj in objects:
        station = obj.get('through')
        if not station or ways.isdisjoint(station['main_ids']):
            continue
        label = frhighwaysigns.full_label(station['label'])
        if not label.get('distances') or label.get('fr_estimated_distances'):
            continue
        q = exitsigns._xy(frame, [station['point']])[0]
        if dnp.norm(q - point) <= MEASURED_GAP_M:
            other_path = exitsigns._xy(frame, station['approach'])
            other = exitsigns._nearest(q, [('', None, other_path, 0.)])
            if other is not None and dnp.dot(travel, other[7]) > .85:
                return True
    return False


def _match(pavements, row, point, source, near):
    import exitsigns
    import throughsigns

    cls = row['class']
    travel = near[7]
    found = throughsigns._candidate(pavements, point, travel, row['main_ids'], exact=True, classes=(cls,))
    if found and found[0] <= 8.:
        return found
    # Rendered map snapshots can retain an older OSM way ID after a split.
    # Match an unambiguous main carriageway tightly over an interval, rather
    # than taking the nearest road at one point or transferring onto a ramp.
    if cls not in exitsigns.MAIN_CLASSES:
        return None
    arc = np.r_[0., np.cumsum(dnp.norm(np.diff(source, axis=0), axis=1))]
    segment, fraction = near[4:6]
    station = arc[segment] + fraction * (arc[segment + 1] - arc[segment])
    lo, hi = max(0., station - 25.), min(float(arc[-1]), station + 25.)
    if min(station - lo, hi - station) < 12.:
        return None
    offsets = np.linspace(lo, hi, 5)
    samples = np.column_stack([dnp.interp(offsets, arc, source[:, i]) for i in range(2)])
    choices = []
    for i in exitsigns._near_rows(pavements, point, 3.):
        pavement = pavements[i]
        fid, spec, _, width = pavement
        if spec.cls != cls or spec.link or not (spec.oneway and spec.dir):
            continue
        at = exitsigns._nearest(point, [pavement])
        if at is not None and at[0] <= 2. and dnp.dot(at[7] * spec.dir, travel) >= .96:
            choices.append((pavement, (at[0], fid, at, at[7] * spec.dir, width)))
    if len(choices) != 1:
        return None
    pavement, fitted = choices[0]
    if any(exitsigns._nearest(p, [pavement])[0] > 2. for p in samples):
        return None
    return fitted


def place(frame, objects, context, box, elev, chunks, left_hand, occupied):
    """Place fallback faces after primary signs so measured faces and supports always win."""
    import euguardrails
    import exitsigns
    import frmotorway_layout
    import frsigndecks
    import signlayout

    x0, y0, x1, y1 = box
    x = np.array([x0 - HALO_M, x0 - HALO_M, x1 + HALO_M, x1 + HALO_M])
    y = np.array([y0 - HALO_M, y1 + HALO_M, y0 - HALO_M, y1 + HALO_M])
    lat, lon, _ = frame.enu_to_geodetic(x, y, 0.)
    out = []
    for row in _load()[1].query(float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())):
        approach = exitsigns._xy(frame, row['approach'])
        q = exitsigns._xy(frame, [row['point']])[0]
        near = exitsigns._nearest(q, [('', None, approach, 0.)])
        if near is None or _measured_near(frame, q, near[7], set(row['main_ids']), objects):
            continue
        pavements = frsigndecks.pavements(context.pavements(frame, row['approach'], left_hand), chunks)
        obj = {'id': row['id'], 'through': row}
        geometry = exitsigns._station_data(approach)
        arc = geometry[2]
        i, t = near[4:6]
        station = arc[i] + (arc[i+1] - arc[i]) * t
        # Pick one location before checking tile ownership, so the fallback cannot duplicate at a tile seam.
        area = (q[0] - HALO_M, q[1] - HALO_M, q[0] + HALO_M, q[1] + HALO_M)
        for offset in STATION_OFFSETS_M:
            if not (0. <= station + offset <= arc[-1]):
                continue
            if offset:
                point, _, _ = exitsigns._station(approach, station + offset, geometry)
                on_source = exitsigns._nearest(point, [('', None, approach, 0.)])
            else:
                point, on_source = q, near
            found = _match(pavements, row, point, approach, on_source)
            if found is None:
                continue
            if row['class'] != 'motorway' and not frmotorway_layout.divided_expressway(
                    pavements, found, mapped=row['class'] in exitsigns.EXPRESSWAY_CLASSES):
                continue
            metres = row['label'].get('fr_route_m')
            if metres:
                from frroadmesh import distance_label
                label = dict(row['label'], distances=[distance_label(m-offset, estimated=True) for m in metres])
                obj = dict(obj, through=dict(row, label=label))
            sign = frmotorway_layout.confirmation(frame, obj, pavements, point, found[3], area, elev, chunks, found=found)
            if sign is None or euguardrails.country_at(frame, sign['centre']) != 'FR':
                continue
            if signlayout.owns(box, sign) and not any(signlayout.overlap(sign, other) for other in (*occupied, *out)):
                sign['fr_routing'] = row.get('evidence', [])
                out.append(sign)
            break
    return out

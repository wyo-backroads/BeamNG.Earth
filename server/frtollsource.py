"""Bundled French OSM toll-booth and free-flow points for public motor vehicles."""
from collections import defaultdict
from functools import lru_cache
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import signshards


DATA = Path(__file__).with_name('data') / 'fr_toll_crossings.json.gz'
GANTRIES = DATA.with_name('fr_toll_gantries.json.gz')
HISTORY = DATA.with_name('fr_toll_history.json.gz')
ROAD_CLASSES = frozenset(('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified',
                          'residential', 'living_street', 'service', 'unknown'))
PRIVATE = frozenset(('no', 'private', 'customers', 'permit', 'delivery'))

# Only exact versions of OSM building passages under independently verified
# open canopies, indexed in the same z14 cells as the road-facts cache.
PASSAGES = DATA.with_name('fr_toll_passages.csv')


def _passages(path=PASSAGES):
    try:
        payload = path.read_bytes()
        rows = list(csv.DictReader(payload.decode('utf-8').splitlines()))
        cells = frozenset(f'14/{int(row["cell_x"]) + dx}/{int(row["cell_y"]) + dy}'
                          for row in rows for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        return frozenset(row['passage'] for row in rows), cells, hashlib.sha256(payload).hexdigest()[:16]
    except (OSError, ValueError, KeyError, csv.Error):
        return frozenset(), frozenset(), None


OPEN_CANOPY_WAYS, OPEN_CANOPY_CELLS, OPEN_CANOPY_VERSION = _passages()


def open_canopy_cell(cell):
    return cell is not None and cell[0] in OPEN_CANOPY_CELLS


def open_canopy_spans(feats):
    """Reviewed OSM spans within merged roads, without reclassifying other tunnels."""
    cell = feats.__dict__.get('_bnge_cell')
    if cell is not None and not open_canopy_cell(cell):
        return {}
    spans = defaultdict(list)
    sources = feats.rules.get('src_ways')
    if sources is not None:
        for i, way, start, end in zip(sources.feature, sources.value, sources.start, sources.end):
            if way in OPEN_CANOPY_WAYS:
                spans[int(i)].append((float(start), float(end)))
    records = feats.attrs.get('src_record')
    if records is not None:
        for i, way in enumerate(records):
            if way in OPEN_CANOPY_WAYS and (sources is None or not len(sources.rows(i))):
                spans[i].append((0., 1.))
    for parts in spans.values():
        parts.sort()
    return spans


def without_open_canopy_tunnels(rows, spans):
    """Retain a range unless its whole tunnel extent is verified as open canopy."""
    features, starts, ends, kinds = rows
    keep = None
    for i in np.flatnonzero(kinds == 2):
        after = starts[i]
        for start, end in spans.get(features[i], ()):
            if start > after + 1e-7:
                break
            after = max(after, end)
            if after >= ends[i] - 1e-7:
                if keep is None:
                    keep = np.ones(len(kinds), bool)
                keep[i] = False
                break
    return rows if keep is None else tuple(col[keep] for col in rows)


def status(tags):
    """Physical structure and operation are distinct. Only a current inventory
    record can supply the active default. Lifecycle evidence takes precedence.
    """
    if tags.get('status') in ('unknown', 'demolished', 'inactive'):
        return tags['status']
    for state, prefixes in (('demolished', ('demolished', 'razed', 'removed', 'destroyed')),
                            ('inactive', ('disused', 'abandoned', 'decommissioned', 'former', 'was'))):
        for key in prefixes:
            if (str(tags.get(key, '')).lower() in ('yes', 'true', '1') or
                    any(tags.get(f'{key}:{k}') in ('toll_booth', 'toll_plaza', 'toll_gantry')
                        for k in ('barrier', 'highway', 'amenity'))):
                return state
    if str(tags.get('toll', '')).lower() == 'no':
        return 'inactive'
    if (tags.get('construction') not in (None, 'no', '') or tags.get('proposed') not in (None, 'no', '')
            or tags.get('toll') == 'unknown'):
        return 'unknown'
    return 'active'


def public(tags):
    access = next((str(tags[k]).lower() for k in ('motorcar', 'motor_vehicle', 'vehicle', 'access') if tags.get(k)), '')
    return access not in PRIVATE and status(tags) == 'active'


@lru_cache(maxsize=3)
def _load(path=DATA):
    try:
        data = path.read_bytes()
        coverage = json.loads(gzip.decompress(data))
        if coverage['format'] == 1:
            bins = defaultdict(list)
            for row in coverage['crossings']:
                _, lon, lat, _ = row
                bins[signshards.tile(lat, lon)].append(row)
            return hashlib.sha256(data).hexdigest()[:16], dict(bins)
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        pass
    return None, {}


def version():
    return _load()[0]


def gantry_version():
    return _load(GANTRIES)[0]


def history(frame, box):
    """Former and unresolved objects, never a source of active instructions.

    Leave present physical structures with the ordinary building owner. A
    historical point or a demolished footprint cannot generate new geometry.
    """
    return _query(frame, box, _load(HISTORY)[1], 'toll_history')


def inventory(frame, box):
    """All three layers for diagnostics, independent of active placement."""
    return nodes(frame, box) + gantries(frame, box) + history(frame, box)


def gantries(frame, box):
    """Electronic charging points must never activate conventional booths or roof ownership."""
    return [r for r in _query(frame, box, _load(GANTRIES)[1], 'toll_gantry') if public(r[3])]


def nodes(frame, box):
    return [r for r in _query(frame, box, _load()[1], 'toll_booth') if public(r[3])]


def _query(frame, box, bins, kind):
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), 0.)
    west, east, south, north = min(lon), max(lon), min(lat), max(lat)
    xa, ya = signshards.tile(north, west)
    xb, yb = signshards.tile(south, east)
    rows = [r for x in range(xa, xb+1) for y in range(ya, yb+1) for r in bins.get((x, y), ())
            if west <= r[1] <= east and south <= r[2] <= north]
    if not rows:
        return []
    east, north, _ = frame.geodetic_to_enu(np.array([r[2] for r in rows]), np.array([r[1] for r in rows]), 0.)
    return [(float(x), float(y), kind, dict(info), str(ident))
            for x, y, (ident, _, _, info) in zip(east, north, rows) if x0 <= x <= x1 and y0 <= y <= y1]

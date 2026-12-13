"""Bounded spatial lookup of the offline French motorway fork catalogue."""
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

DATA = Path(__file__).with_name('data') / 'fr_decisions.zip'
FORMAT = 1
CELL_DEG = .5
MAX_ARCHIVE = 16 << 20
MAX_CELL = 4 << 20


def key(lon, lat):
    return math.floor(lon / CELL_DEG), math.floor(lat / CELL_DEG)


@lru_cache(maxsize=1)
def _archive(path):
    """Keep only compressed data and its index between visits, without an open file descriptor."""
    try:
        with path.open('rb') as f:
            raw = f.read(MAX_ARCHIVE + 1)
        if len(raw) <= MAX_ARCHIVE:
            z = zipfile.ZipFile(io.BytesIO(raw))
            meta = json.loads(z.comment)
            if meta['format'] == FORMAT and meta['cell_deg'] == CELL_DEG:
                return hashlib.sha256(raw).hexdigest()[:20], z
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile):
        pass
    return None, None


def version():
    return _archive(DATA)[0]


@lru_cache(maxsize=4)
def _cell(z, name):
    member = z.getinfo(name)
    if member.file_size > MAX_CELL:
        raise ValueError('Oversized motorway decision cell')
    return json.loads(z.read(member))


def query(bounds):
    """Decisions whose actual split lies in (west, south, east, north). Rows are shared and read-only."""
    _, z = _archive(DATA)
    if z is None:
        return
    west, south, east, north = bounds
    x0, y0 = key(west, south)
    x1, y1 = key(east, north)
    for x in range(x0, x1+1):
        for y in range(y0, y1+1):
            name = f'{x}_{y}.json'
            if name not in z.NameToInfo:
                continue
            for row in _cell(z, name):
                lon, lat = row['approach'][-1]
                if west <= lon <= east and south <= lat <= north:
                    yield row

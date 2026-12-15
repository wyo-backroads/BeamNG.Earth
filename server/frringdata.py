"""Offline priority approaches used only when a regional cell cannot load."""
from functools import lru_cache
import io
import json
from pathlib import Path
import zipfile


DATA = Path(__file__).with_name('data') / 'fr_ring_directions.zip'
CELL = 2500000


@lru_cache(maxsize=1)
def _archive(path):
    try:
        with path.open('rb') as stream:
            raw = stream.read((32 << 20) + 1)
        if len(raw) <= 32 << 20:
            z = zipfile.ZipFile(io.BytesIO(raw))
            meta = json.loads(z.comment)
            if meta['format'] == 1 and meta['cell'] == CELL:
                return z
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile):
        pass
    return None


@lru_cache(maxsize=4)
def cell(x, y):
    archive = _archive(DATA)
    if archive is not None:
        try:
            member = archive.getinfo(f'{x}_{y}.json')
            if member.file_size <= 4 << 20:
                return json.loads(archive.read(member))
        except (KeyError, ValueError, OSError, zipfile.BadZipFile):
            pass
    return ()

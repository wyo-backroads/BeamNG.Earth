"""Overhead speed sign candidates on documented French regulation corridors."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path


DATA = Path(__file__).with_name('data') / 'fr_speed_gantry_sites.json'


@lru_cache(maxsize=1)
def _load():
    try:
        raw = DATA.read_bytes()
        document = json.loads(raw)
        if document['format'] == 1 and isinstance(document['sites'], list):
            sites = tuple(dict(row, inferred=True) for row in document['sites'])
            return sites, hashlib.sha256(raw).hexdigest()[:16]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return (), None


def rows():
    return _load()[0]


def version():
    return _load()[1]

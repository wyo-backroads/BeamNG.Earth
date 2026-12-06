"""Explicit S itinerary legends from mapped, directed French road approaches."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import frsubstitution


DATA = Path(__file__).with_name('data') / 'fr_detour_ways.json'


@lru_cache(maxsize=1)
def _load():
    try:
        raw = DATA.read_bytes()
        index = json.loads(raw)
        if index['format'] != 1:
            return None, {}
        ways = {(way, direction): tuple(dict.fromkeys(code for label in values for code in frsubstitution.tokens(label)))
                for way, direction, values in index['ways'] if direction in (-1, 1)}
        return hashlib.sha256(raw).hexdigest()[:20], ways
    except (OSError, ValueError, KeyError, TypeError):
        return None, {}


def refs(way, direction):
    """Mapped supplemental S refs for this exact OSM way and traversal direction."""
    return _load()[1].get((way, direction), ())


def signature():
    return _load()[0]

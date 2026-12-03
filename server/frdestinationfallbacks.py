"""Spatial lookup for the offline French destination indexes."""
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

from frdistanceboards import Index


DATA = Path(__file__).with_name('data')
FILES = {'exit': 'fr_exit_fallbacks.json.gz', 'through': 'fr_through_fallbacks.json.gz'}


@lru_cache(maxsize=len(FILES))
def _load(kind):
    key = 'exits' if kind == 'exit' else kind
    try:
        raw = (DATA / FILES[kind]).read_bytes()
        package = json.loads(gzip.decompress(raw))
        if package['format'] == 1:
            rows = ({'point': (obj['lon'], obj['lat']), 'object': obj} for obj in package[key]
                    if isinstance(obj, dict) and isinstance(obj.get(kind), dict))
            return hashlib.sha256(raw).hexdigest()[:20], Index(rows)
    except (OSError, EOFError, KeyError, TypeError, ValueError):
        pass
    return None, Index(())


def version():
    return tuple(_load(kind)[0] for kind in FILES)


def query(bounds):
    for kind in FILES:
        for row in _load(kind)[1].query(*bounds):
            yield row['object']

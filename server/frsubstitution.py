"""Mapped French S itinerary text from directed sign legends."""

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re


DATA = Path(__file__).with_name('data') / 'fr_substitution_refs.json'
CODE = r'S *[0-9]{1,3}'
ROW = re.compile(rf'{CODE}(?:(?: +| *[-,;/–—] *){CODE})*')
DESTINATION_FIELDS = ('destination:ref', 'destination:ref:to', 'destination', 'destination:street')
LABEL_FIELDS = ('label', 'through_label', 'fr_through_label')
SOURCE_KEYS = tuple(field+lane+direction for field in DESTINATION_FIELDS
                    for lane in ('', ':lanes') for direction in ('', ':forward', ':backward'))
MATCH_M = 15.


def tokens(value):
    """Recognize complete alternate-route rows, including bracketed list items."""
    if not isinstance(value, str):
        return ()
    row = ' '.join(value.upper().split())
    if row.startswith('[') and row.endswith(']'):
        row = row[1:-1].strip()
    if not ROW.fullmatch(row):
        return ()
    return tuple(code.replace(' ', '') for code in re.findall(CODE, row))


def _tokens(value):
    return tuple(code for part in str(value or '').split(';') for code in tokens(part))


def source_refs(tags, direction):
    """Collect explicitly signed references for one direction on one way.

    A lane-only reference must apply to every lane of the sign's approach.
    The road's own ref, exit number and detour relation do not locate a sign.
    """
    if direction not in (1, -1):
        return ()
    suffix = ':forward' if direction > 0 else ':backward'
    refs = []
    for key in DESTINATION_FIELDS:
        value = tags.get(key+suffix, tags.get(key))
        if value and '|' not in value:
            refs.extend(_tokens(value))
        lanes = tags.get(key+':lanes'+suffix, tags.get(key+':lanes'))
        if lanes:
            sets = [_tokens(text) for text in lanes.split('|')]
            refs.extend(ref for ref in sets[0] if all(ref in lane for lane in sets[1:]))
    return tuple(dict.fromkeys(refs))


def with_source(label, tags, direction):
    if label is None or direction not in (1, -1):
        return label
    refs = source_refs(tags, direction)
    suffix = ':forward' if direction > 0 else ':backward'
    lane_only = any(_tokens(part) for key in DESTINATION_FIELDS
                    for part in str(tags.get(key+':lanes'+suffix, tags.get(key+':lanes', ''))).split('|'))
    if refs or lane_only:
        return dict(label, fr_itineraries=list(refs))
    return label


def common_refs(ways, source):
    """Require the same explicit reference on each source way of a packed station."""
    if not ways or any(way not in source for way in ways):
        return ()
    found = [source[way] for way in ways]
    return tuple(ref for ref in found[0] if all(ref in other for other in found[1:]))


def label_signature(label):
    """The existing approved legend, independent of whitespace and S pills."""
    def plain(field):
        return tuple(' '.join(value.casefold().split()) for value in label.get(field, ())
                     if isinstance(value, str) and not tokens(value))
    return ' '.join(str(label.get('ref', '')).casefold().split()), plain('names'), plain('routes')


def _stored_signature(row):
    ref, names, routes = row['legend']
    return ref, tuple(names), tuple(routes)


@lru_cache(maxsize=1)
def _load():
    try:
        raw = DATA.read_bytes()
        doc = json.loads(raw)
        if doc['format'] == 1:
            rows = defaultdict(list)
            for record in doc['records']:
                if record['kind'] in ('exit', 'through') and record['field'] in LABEL_FIELDS:
                    rows[record['id']].append(record)
            return hashlib.sha256(raw).hexdigest()[:20], dict(rows)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None, {}


def version():
    return _load()[0]


def _applies(obj, extra, label, known):
    if (not isinstance(label, dict) or 'fr_itineraries' in label or 'fr_itinerary' in label
            or label.get('fr_blocks') or label_signature(label) != _stored_signature(known)):
        return False
    kind, field = known['kind'], known['field']
    ways = set(known['ways'])
    if kind == 'exit' and field == 'label':
        correct_way = extra.get('ramp_id') in ways
    elif kind == 'exit' and field == 'fr_through_label':
        correct_way = extra.get('fr_continuation_id') in ways
    elif kind == 'exit' and extra.get('main_id') is not None:
        correct_way = extra['main_id'] in ways
    else:
        correct_way = bool(ways.intersection(extra.get('main_ids', ())))
    if not correct_way:
        return False
    lon, lat = known['point']
    dx = (obj.get('lon', float('inf')) - lon) * 111320. * math.cos(math.radians(lat))
    dy = (obj.get('lat', float('inf')) - lat) * 110540.
    return math.hypot(dx, dy) <= MATCH_M


def enrich(objects):
    """Fill the missing metadata of exact stations in older packed indexes."""
    _, records = _load()
    out = []
    for obj in objects:
        for known in records.get(obj.get('id'), ()):
            kind, field = known['kind'], known['field']
            extra = obj.get(kind, {})
            if extra.get('fr_reference') or extra.get('fr_mapped_fallback'):
                continue
            label = extra.get(field)
            if _applies(obj, extra, label, known):
                obj = dict(obj, **{kind: dict(extra, **{field: dict(label, fr_itineraries=known['refs'])})})
        out.append(obj)
    return out

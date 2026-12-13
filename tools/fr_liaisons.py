"""France's offline signing policy for *already reachable*, directed candidates.

An itinerary is secondary ranking evidence. It never establishes a movement,
an observed legend, lane allocation, toll state or a register colour.
"""
from collections import defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re

from frdestinations import key

DATA = Path(__file__).resolve().parents[1] / 'server/data/fr_liaisons_2025.json.gz'
FORMAT = 1
ROAD = re.compile(r'[ANDMT][0-9]+(?:BIS|TER|[A-Z][0-9]?)?')


def ref(value):
    return ''.join(str(value).upper().split())


def runs(itinerary):
    """Consecutive roads. Never join across an unrecognised street or consume a junction annotation."""
    run = []
    for word in itinerary.split():
        route = ref(word)
        if ROAD.fullmatch(route):
            if not run or route != run[-1]:
                run.append(route)
        elif run:
            yield run
            run = []
    if run:
        yield run


def usable(row):
    # Keep all rows in the offline inventory. Only apply ordinary itineraries
    # and unqualified toll-route itineraries. Truncated, conditional and derived
    # rows need proof of an applicable sub-section which a bare ref cannot give.
    note = row['note'].lower()
    return (bool(row['origin'] and row['destination'] and row['runs'])
            and not any(c in row['itinerary'] for c in '()[]Δπ')
            and row['itinerary'].split()[0] not in ('D', 'r')
            and (not note or re.fullmatch(r'liaison à péage(?: à partir .*)?', note) is not None))


@lru_cache(maxsize=1)
def catalogue():
    with gzip.open(DATA, 'rb') as f:
        data = f.read((4 << 20) + 1)
    if len(data) > 4 << 20:
        raise ValueError('Oversized SDNSD table')
    doc = json.loads(data)
    if doc['format'] != FORMAT:
        raise ValueError('Rebuild the SDNSD index')
    return doc


@lru_cache(maxsize=1)
def _index():
    index = defaultdict(list)
    for row in catalogue()['links']:
        if usable(row):
            for run in row['runs']:
                for i, road in enumerate(run):
                    index[key(row['destination']), road].append((run[i:], row))
    return index


def support(name, refs, origin=None):
    """Return evidence for an ordered route sequence on the proven path to name.

    Matching a single major ref gives corridor membership only. The caller
    must independently distinguish the two directions. Local D/M numbers
    repeat across departments and need an identified origin.
    """
    seq = []
    for value in ([refs] if isinstance(refs, str) else refs):
        road = ref(value)
        if not ROAD.fullmatch(road):
            return None
        if not seq or seq[-1] != road:
            seq.append(road)
    if not seq or (not origin and seq[0][0] in 'DM'):
        return None
    candidates = []
    for run, row in _index().get((key(name), seq[0]), ()):
        if run[:len(seq)] != seq or (origin and key(origin) != key(row['origin'])):
            continue
        candidates.append((len(run), row['record'], row))
    if not candidates:
        return None
    # Prefer the itinerary with fewest onward transitions and a stable source
    # order. Multiple rows from the same table never become independent votes.
    row = min(candidates, key=lambda c: c[:2])[2]
    return dict(source='SDNSD', revision=catalogue()['revision'], record=row['record'],
                origin=row['origin'], destination=row['destination'], itinerary=row['itinerary'],
                matched_refs=seq, reason='official corridor membership on independently established movement')


def scheme_support(name, route, exit_number, from_control, toward_control):
    """SDSDI amendments require the exact road, interchange and named travel sense."""
    if not all((name, route, exit_number, from_control, toward_control)):
        return None
    for amendment in catalogue()['schemes']:
        for item in amendment['movements']:
            if (ref(route) == amendment['route'] and str(exit_number) == item['exit']
                    and key(from_control) == key(item['from']) and key(toward_control) == key(item['toward'])
                    and key(name) == key(item['legend'])):
                return dict(source='SDSDI', revision=amendment['date'], record=amendment['record'],
                            reason=item['scope'], **item)
    return None

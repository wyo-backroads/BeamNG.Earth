"""Mapped route refs and explicit expressway tags for French roundabout approaches."""

from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

import frdetourways
import frrouterefs


DATA = Path(__file__).with_name('data') / 'fr_roundabout_expressways.json.gz'
REVIEWED = DATA.with_name('fr_roundabout_reviewed_refs.json')
LINKS = DATA.with_name('fr_roundabout_link_routes.json.gz')
SECTION = re.compile(r'(.+)~lanes(\d+)-(\d+)')
YES = {'yes', 'true', '1'}
DESTINATION_FIELDS = ('destination:ref', 'destination:ref:to')
DESTINATION_KEYS = tuple(field+lane+direction for field in DESTINATION_FIELDS
                         for lane in ('', ':lanes') for direction in ('', ':forward', ':backward'))
DESTINATION_ATTRS = tuple((key, 'osm_'+key.replace(':', '_')) for key in DESTINATION_KEYS)
ROUNDABOUT_NAME_CLASSES = {'primary', 'secondary', 'tertiary', 'unclassified', 'residential'}
RESTRICTED_ACCESS = {'no', 'private', 'customers', 'delivery', 'destination', 'permit', 'agricultural', 'forestry'}


@lru_cache(maxsize=1)
def expressways():
    """Exact OSM way IDs with a positive motorroad or expressway tag in the pinned snapshot."""
    try:
        with gzip.open(DATA, 'rt', encoding='utf-8') as stream:
            source = json.load(stream)
        if source.get('format') == 1:
            return {int(way): (ref, name) for way, ref, name in source['ways']}
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        pass
    return {}


@lru_cache(maxsize=1)
def reviewed_refs():
    """Exact source refs missing from the public Overture route membership layer."""
    try:
        data = json.loads(REVIEWED.read_text(encoding='utf-8'))
        if data.get('format') == 1:
            return {int(row['way']): row['ref'] for row in data['ways']}
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return {}


@lru_cache(maxsize=1)
def link_routes():
    """Exact one-way links that connect to a unique higher-class route in mapped topology."""
    try:
        with gzip.open(LINKS, 'rt', encoding='utf-8') as stream:
            source = json.load(stream)
        if source.get('format') == 1:
            return {int(link_id): (kind, ref, name, int(main_id), destinations)
                    for link_id, kind, ref, name, main_id, destinations in source['links']}
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        pass
    return {}


@lru_cache(maxsize=1)
def signature():
    digest = hashlib.sha256()
    digest.update((frdetourways.signature() or '').encode('ascii'))
    for path in (DATA, REVIEWED, LINKS):
        digest.update(path.name.encode('utf-8'))
        try:
            digest.update(path.read_bytes())
        except OSError:
            continue
    return digest.hexdigest()[:16]


def _memberships(layers, parents):
    from dirsigns import parse_routes

    result = defaultdict(list)
    for layer in layers:
        text = layer.attrs.get('routes_txt') if layer is not None else None
        if text is None:
            continue
        for fid, value in zip(layer.ids, text):
            ident = str(fid)
            if ident in parents:
                result[ident].extend(row for row in parse_routes(value) if row not in result[ident])
    return result


def _refs(rows, first, last):
    """Only route memberships covering this road (or its lane section) can label it."""
    spans = defaultdict(list)
    for _network, ref, begin, end in rows:
        if math.isfinite(begin) and math.isfinite(end) and begin < end:
            spans[ref].append((begin, end))
    result = []
    for ref, coverage in spans.items():
        upto = first
        for a, b in sorted(coverage):
            if a > upto + 1e-5:
                break
            upto = max(upto, b)
            if upto >= last - 1e-5:
                result.append(ref)
                break
    return result


def _value(fields, row, key):
    col = fields.attrs.get(key)
    if col is None or col[row] is None:
        return ''
    value = str(col[row]).strip()
    return value if value.lower() not in ('nan', 'none', 'null') else ''


def destination_refs(tags, direction):
    """Route labels on a directed sign, with lane-only refs read from shared lanes."""
    if direction not in (-1, 1):
        return ()
    suffix = ':forward' if direction > 0 else ':backward'
    refs = []
    for field in DESTINATION_FIELDS:
        direct = tags.get(field+suffix, tags.get(field, ''))
        if direct and '|' not in direct:
            refs.extend(frrouterefs.compact(direct))
        lanes = tags.get(field+':lanes'+suffix, tags.get(field+':lanes', ''))
        if lanes:
            groups = [frrouterefs.compact(value) for value in lanes.split('|')]
            refs.extend(ref for ref in groups[0] if all(ref in group for group in groups[1:]))
    return tuple(dict.fromkeys(refs))


def motorway_destinations(tags, oneway, direction):
    """A motorway sign on a city street needs an exact directed 'to' route ref."""
    field = 'destination:ref:to'
    explicit = {}
    for sense, suffix in ((1, ':forward'), (-1, ':backward')):
        if oneway and sense != direction:
            continue
        keys = (field + suffix, field + ':lanes' + suffix)
        if oneway:
            keys += (field, field + ':lanes')
        if refs := tuple(ref for ref in destination_refs({k: tags[k] for k in keys if k in tags}, sense)
                         if ref.startswith('A')):
            explicit[sense] = refs
    return explicit


def with_destination_refs(label, tags, direction):
    posted = destination_refs(tags, direction)
    current = frrouterefs.compact((label or {}).get('routes', ()))
    if any(ref not in current for ref in posted):
        return dict(label or {'ref': '', 'names': [], 'routes': []}, fr_posted_route_refs=list(posted))
    return label


def _road_access(features, i):
    for key in ('motorcar', 'motor_vehicle', 'vehicle', 'access'):
        if value := _value(features, i, f'osm_{key}') or _value(features, i, key):
            return value.lower()
    return ''


def _directed_guidance(f, i, spec):
    """Keep lane order in the driving direction. Unqualified two-way tags are ambiguous."""
    result = {}
    for sense, suffix in ((1, '_forward'), (-1, '_backward')):
        one = getattr(spec, 'oneway', False)
        if one and getattr(spec, 'dir', 0) != sense:
            continue
        hints = {}
        for key in ('turn_lanes', 'destination_lanes', 'destination'):
            value = _value(f, i, 'osm_' + key + suffix) or (one and _value(f, i, 'osm_' + key))
            if value:
                hints[key] = value
        if hints:
            result[sense] = hints
    return result


def collect(sources, ids, way_ids, layers=(), *, roundabout_names=False):
    """Per feature ref string, verified expressway flag and optional mapped name."""
    wanted = {}
    for ident in sorted(ids):
        if ident not in sources:
            continue
        section = SECTION.fullmatch(ident)
        if section:
            parent, a, b = section.groups()
            wanted[ident] = parent, int(a)/1e9, int(b)/1e9
        else:
            wanted[ident] = ident, 0., 1.
    memberships = _memberships(layers, {row[0] for row in wanted.values()})
    mapped_expressways = expressways()
    result = {}
    for fid, (parent, first, last) in wanted.items():
        f, i, spec = sources[fid]
        way = way_ids.get(fid)
        known = mapped_expressways.get(way)
        flags = [_value(f, i, key).lower() for key in ('osm_motorroad', 'osm_expressway', 'motorroad', 'expressway')]
        flagged = any(value in YES for value in flags) if any(flags) else known is not None
        refs = (_value(f, i, 'osm_ref') or _value(f, i, 'ref')).split(';')
        refs += _refs(memberships.get(parent, ()), first, last)
        if not any(refs):
            fallback = known[0] if known and known[0] else reviewed_refs().get(way, '')
            refs = fallback.split(';')
        refs = dict.fromkeys(ref.strip() for ref in refs if ref.strip())
        name = _value(f, i, 'name') or (known[1] if known else '')
        route = {'ref': ';'.join(refs), 'expressway': flagged, 'name': name}
        if roundabout_names:
            if spec.cls not in ('motorway', 'service') and (guidance := _directed_guidance(f, i, spec)):
                route['guidance'] = guidance
            if _road_access(f, i) in RESTRICTED_ACCESS:
                route['roundabout_restricted'] = True
            elif name and spec.cls in ROUNDABOUT_NAME_CLASSES and not spec.link:
                route['roundabout_exit_name'] = name
        keys = {key: value for key, attr in DESTINATION_ATTRS if attr in f.attrs or key in f.attrs
                if (value := _value(f, i, attr) or _value(f, i, key))}
        live = {sense: found for sense in (1, -1) if keys and (found := destination_refs(keys, sense))}
        posted = dict(live)
        for sense in (1, -1):
            if way is not None and not any(ref.startswith('S') for ref in live.get(sense, ())):
                if supplemental := frdetourways.refs(way, sense):
                    posted[sense] = (*live.get(sense, ()), *supplemental)
        if posted:
            route['destination_refs_by_dir'] = posted
        if keys and (motorways := motorway_destinations(keys, getattr(spec, 'oneway', False), getattr(spec, 'dir', 1))):
            route['motorway_destinations'] = motorways
        if way is not None and spec.link and getattr(spec, 'oneway', False):
            linked = link_routes().get(way)
            if linked:
                kind, number, destination_name, main_way, mapped_destinations = linked
                route['linked_route'] = {'kind': kind, 'ref': number, 'name': destination_name, 'way': main_way}
                sense = getattr(spec, 'dir', 1)
                signed = live.get(sense or 1, ())
                destinations = keys.get('destination:ref') if not signed else ';'.join(signed)
                if signed == frrouterefs.compact(keys.get('destination:ref', '')):
                    destinations = keys.get('destination:ref')
                destinations = destinations or mapped_destinations
                if destinations:
                    route['destination_ref'] = destinations
        keep_name = name and (spec.cls == 'secondary' or 'roundabout_exit_name' in route)
        if (refs or flagged or 'linked_route' in route or 'destination_refs_by_dir' in route or keep_name
                or route.get('roundabout_restricted') or 'guidance' in route
                or (spec.cls == 'motorway' and not spec.link)):
            result[fid] = route
    return result

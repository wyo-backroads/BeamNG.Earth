"""Extract Overture destination evidence for offline, OSM-routed sign builders.

Only the raw transport reader is shared with gameplay. The rendered road
layer omits turns and destination rules and is not a routing graph.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
import dmath as math

FORMAT = 1
CARS = {'vehicle', 'motor_vehicle', 'car'}
STEP = {'forward': 1, 'backward': -1}
SOURCE = 'Overture Maps Foundation, © OpenStreetMap contributors, ODbL 1.0'


def _metres(a, b):
    return ((b[0]-a[0])*111320.*math.cos(math.radians(a[1])), (b[1]-a[1])*110540.)


def _sources(record, kind, at=0., step=1):
    """Only the OSM feature on the relevant side of a possibly interior connector."""
    for src in record.get('sources') or ():
        if src.get('property') or src.get('dataset') != 'OpenStreetMap':
            continue
        ident = re.fullmatch(kind + r'(\d+)(?:@\d+)?', src.get('record_id') or '')
        lo, hi = src.get('between') or (0., 1.)
        if ident and (lo <= at < hi if step > 0 else lo < at <= hi):
            yield int(ident[1])


def _scope(rule, at, step, heading):
    when = rule.get('when') or {}
    lo, hi = rule.get('between') or (0., 1.)
    return ((lo <= at < hi if step > 0 else lo < at <= hi)
            and when.get('heading') in (None, heading)
            and (not when.get('mode') or not CARS.isdisjoint(when['mode'])))


def _side(segment, connector, heading, entering):
    """Match the exact connector ID first. Geometry is a direction check only."""
    ids = [c['at'] for c in segment.get('connectors') or () if c['connector_id'] == connector['id']]
    if len(ids) != 1 or heading not in STEP:
        return
    at, step = ids[0], STEP[heading] * (-1 if entering else 1)
    ways = set(_sources(segment, 'w', at, step))
    if len(ways) != 1:
        return
    # Keep uncertain restrictions out of permanent general-traffic guidance.
    for rule in segment.get('access_restrictions') or ():
        if _scope(rule, at, step, heading):
            when = rule.get('when') or {}
            if rule['access_type'] == 'denied' or when.get('using') or when.get('recognized'):
                return
    point = connector['ll'][0]
    line = segment['ll']
    i = min(range(len(line)), key=lambda k: math.hypot(*_metres(point, line[k])))
    if math.hypot(*_metres(point, line[i])) > 4. or not 0 <= i+step < len(line):
        return
    return ways.pop(), line[i+step], at


def _turn_forbidden(incoming, at, heading, connector, outgoing, final):
    for turn in incoming.get('prohibited_transitions') or ():
        seq = turn.get('sequence') or ()
        if not seq or not _scope(turn, at, -STEP[heading], heading):
            continue
        if seq[0]['connector_id'] == connector and seq[0]['segment_id'] == outgoing:
            # A rule can prohibit a sequence. We have no evidence of the
            # later steps here, so abstain if the first step matches.
            if len(seq) > 1 or turn.get('final_heading') == final:
                return True
    return False


def _map(incoming, rule, segments, connectors):
    cid, final = rule.get('from_connector_id'), rule.get('final_heading')
    if not cid or rule.get('to_connector_id') != cid:
        return [], 'non_adjacent_transition'
    connector = connectors.get(cid)
    outgoing = segments.get(rule.get('to_segment_id'))
    if not outgoing or not connector:
        return [], 'outside_extract'
    nodes = set(_sources(connector, 'n'))
    if len(nodes) != 1:
        return [], 'ambiguous_node'
    node = nodes.pop()
    target = _side(outgoing, connector, final, False)
    if target is None:
        return [], 'invalid_exit_or_access'
    matches = []
    failure = 'invalid_entry_or_access'
    scope = (rule.get('when') or {}).get('heading')
    for heading in (scope,) if scope is not None else STEP:
        source = _side(incoming, connector, heading, True)
        if source is None or (incoming['id'] == outgoing['id'] and heading != final):
            continue
        if _turn_forbidden(incoming, source[2], heading, cid, outgoing['id'], final):
            failure = 'prohibited_transition'
            continue
        labels = rule.get('labels') or []
        names = [r['value'] for r in labels if r['type'] in ('unknown', 'street', 'country')]
        refs = [r['value'] for r in labels if r['type'] == 'route_ref']
        toward_refs = [r['value'] for r in labels if r['type'] == 'toward_route_ref']
        matches.append(dict(rule, heading=heading, from_segment_id=incoming['id'], incoming=source[0],
                            node=node, outgoing=target[0], before=source[1], at=connector['ll'][0], after=target[1],
                            names=names, refs=refs, toward_refs=toward_refs, labels=labels, symbols=rule.get('symbols') or [],
                            interior=0 < source[2] < 1 or 0 < target[2] < 1,
                            sources=dict(incoming=incoming['sources'], outgoing=outgoing['sources'],
                                         connector=connector['sources'])))
    return matches, 'matched' if matches else failure


def collect(segments, connectors, release):
    counts = Counter()
    records, rejected = [], []
    for ident, incoming in sorted(segments.items()):
        for ordinal, rule in enumerate(incoming.get('destinations') or ()):
            matches, reason = _map(incoming, rule, segments, connectors)
            counts[reason] += 1
            if not matches:
                rejected.append(dict(from_segment_id=ident, ordinal=ordinal, rule=rule, reason=reason))
            records.extend(dict(m, ordinal=ordinal) for m in matches)
    return dict(format=FORMAT, release=release, source=SOURCE, segments=len(segments),
                counts=dict(counts), records=records, rejected=rejected)


def index(data):
    if data['format'] != FORMAT:
        raise ValueError('Unsupported Overture destination index')
    ix = defaultdict(list)
    for r in data['records']:
        ix[r['incoming'], r['node'], r['outgoing']].append(dict(r, release=data['release']))
    return dict(ix)


def load_index(path):
    return index(json.loads(Path(path).read_text(encoding='utf8'))) if path else {}


def _agrees(anchor, tangent, candidate):
    x, y = _metres(anchor, tangent)
    u, v = _metres(anchor, candidate)
    return x*u + y*v > 0.


def match(ix, incoming_way, node, outgoing_way, before=None, at=None, after=None):
    """Return ordered original rules for an already legal directed OSM turn.

    Interior connectors need both headings checked against the caller's
    triplet. Never extend the branch or infer a route from these records.
    """
    result = []
    for r in (ix or {}).get((int(incoming_way), int(node), int(outgoing_way)), ()):
        if before is None or at is None or after is None:
            if r['interior'] or any(x is not None for x in (before, at, after)):
                continue
        elif (math.hypot(*_metres(at, r['at'])) > 4. or not _agrees(at, r['before'], before)
              or not _agrees(at, r['after'], after)):
            continue
        result.append(r)
    return result


def read_areas(cache, release, bounds, fetch):
    """Reuse the project's immutable STAC index, range cache and feature deduplication."""
    import netfetch
    import overture

    columns = 'connectors, destinations, prohibited_transitions, access_restrictions'
    spec = dict(theme='transportation', type='segment', clip=False, cols='class, subtype',
                extra=columns, where="subtype = 'road'")

    class EvidenceReader(overture.Reader):
        def _run(self, con, proto, paths, layer, spec, bounds, rows, files=None, kind='demand'):
            feats, sources = super()._run(con, proto, paths, layer, spec, bounds, rows, files, kind)
            fields = 'sources' if layer == 'connectors' else 'sources, ' + columns
            for i, row in enumerate(con.execute(f'SELECT {fields} FROM t ORDER BY fi').fetchall()):
                fid = str(feats.ids[i])
                self.table[fid] = dict(zip(fields.split(', '), row), id=fid, ll=feats.parts(i)[0][0].tolist())
            return feats, sources

        def read(self, area, layer, projection=None):
            self.table = {}
            self.query(layer, area, projection=projection)
            return self.table

    if not overture.overturepick.valid(release):
        raise ValueError('Invalid Overture release id')
    reader = EvidenceReader(str(cache/'mapdata'/'raw'), netfetch.Fetcher(offline=not fetch), release)
    try:
        # Fetch complete features per box. Deduplicate by the original
        # source rule ordinal. A border observation may lack the target
        # segment, so a complete observation wins across boxes.
        areas = sorted(set(map(tuple, bounds)))
        seen, selected, rejected = set(), {}, {}
        for box in areas:
            area = SimpleNamespace(bounds=lambda box=box: box)
            roads = reader.read(area, 'overture_destinations', spec)
            seen.update(roads)
            if not any(r['destinations'] for r in roads.values()):
                continue
            sample = collect(roads, reader.read(area, 'connectors'), release)
            for r in sample['records']:
                selected[r['from_segment_id'], r['ordinal'], r['heading']] = r
            for r in sample['rejected']:
                rejected[r['from_segment_id'], r['ordinal']] = r
            del roads
        return _merge(areas, release, len(seen), selected, rejected)
    finally:
        reader.close()


def _merge(areas, release, segments, selected, rejected):
    accepted = {(ident, ordinal) for ident, ordinal, _ in selected}
    failed = [rejected[k] for k in sorted(rejected) if k not in accepted]
    counts = Counter(r['reason'] for r in failed)
    counts['matched'] = len(accepted)
    return dict(format=FORMAT, release=release, source=SOURCE, segments=segments, boxes=areas,
                counts=dict(counts), records=[selected[k] for k in sorted(selected)], rejected=failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--release', required=True)
    parser.add_argument('--fetch', action='store_true')
    parser.add_argument('--bbox', nargs=4, type=float, required=True, action='append',
                        metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'), help='Repeat for additional regions')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    for w, s, e, n in args.bbox:
        if not -180 <= w < e <= 180 or not -85 <= s < n <= 85:
            parser.error('Invalid bounds')
    data = read_areas(args.cache, args.release, args.bbox, args.fetch)
    args.out.write_bytes((json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                     separators=(',', ':'))+'\n').encode('utf8'))
    print(data['release'], data['segments'], data['counts'])


if __name__ == '__main__':
    main()

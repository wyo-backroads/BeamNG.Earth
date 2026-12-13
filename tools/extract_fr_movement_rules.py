"""Offline passenger-car checks for the directed French sign network.

Supply the trusted ways pickle created locally by build_sign_tags, a Geofabrik
France PBF, its dated source URL and --out rules.json.gz. This pass streams the
PBF once. It never adds roads to the graph. When the restrictions snapshot is
newer, retain ordered shape densification but withhold changed topology and
travel direction. All movements still use the original graph coordinates.

With PYTHONPATH=server:tools and the locally produced ways input, run

python tools/extract_fr_movement_rules.py --ways ways.pickle --pbf france-261212.osm.pbf \
    --source https://download.geofabrik.de/europe/france/france-261212.osm.pbf --out rules.json.gz

Use a full national extract for national results. Ways absent from the supplied
extract cannot be validated, so the output marks them missing even if a wider
input graph contains them. This is a developer build step with no runtime I/O.
"""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json
from pathlib import Path
import pickle

from exitsigns import _direction
from extract_fr_direction_network import BARRIERS, PUBLIC, RESTRICTED, is_public

FORMAT = 1
MODES = ('motorcar', 'motor_vehicle', 'vehicle')
ACCESS = MODES + ('access',)
BLOCKS = BARRIERS | {'chain', 'jersey_barrier', 'log', 'sliding_gate', 'spikes', 'swing_gate'}
RESTRICTION = ('restriction', *(f'restriction:{k}' for k in MODES))
SIGNS = ('destination_sign', 'destinationsign')


def _access(tags, side=''):
    if side:
        if any(f'{key}:{side}:conditional' in tags for key in ACCESS):
            return False
        tags = {key: tags.get(f'{key}:{side}', tags.get(key, '')) for key in ACCESS
                if key in tags or f'{key}:{side}' in tags}
    value = next((tags[k] for k in ACCESS if k in tags), '')
    return is_public(tags) and value not in {'emergency', 'use_sidepath'}


def _reject(old, actual, nodes, inserted):
    old_nodes, original = old
    if original.get('highway') != actual.get('highway'):
        return 'geometry_changed'
    if inserted:
        # Only new interior shape samples may differ. Every old vertex,
        # including the exact start and end, must remain in travel order.
        if (nodes[0] != old_nodes[0] or nodes[-1] != old_nodes[-1]
                or tuple(n for n in nodes if n not in inserted) != old_nodes
                or len(nodes) != len(old_nodes) + len(inserted)):
            return 'geometry_changed'
    elif old_nodes != tuple(nodes):
        return 'geometry_changed'
    direction = _direction(original)
    if (_direction(actual) != direction or actual.get('oneway') in ('reversible', 'alternating')
            or any(k.startswith('oneway') and k.endswith(':conditional') for k in actual)):
        return 'direction_changed'
    for mode in MODES:
        key = 'oneway:' + mode
        if key in actual:
            if _direction({'oneway': actual[key]}) not in (0, direction):
                return 'vehicle_direction'
            break
    # The small two-way feeder set may be approached from either end.
    # Withhold the entire feeder when either traversal would be restricted.
    if (not _access(actual) or (direction <= 0 and not _access(actual, 'backward'))
            or (direction >= 0 and not _access(actual, 'forward'))):
        return 'vehicle_access'
    if actual.get('service') in {'driveway', 'drive-through', 'parking_aisle', 'emergency_access'}:
        return 'service_access'


def _restriction(tags):
    if {v.strip() for v in tags.get('except', '').split(';')} & set(MODES):
        return ''
    # A permanent board must also guide safely while a conditional ban is active.
    for key in (*RESTRICTION[1:], RESTRICTION[0]):
        for suffix in (':conditional', ''):
            if key + suffix in tags:
                value = tags[key + suffix].split('@', 1)[0].strip()
                return value if value.startswith(('only_', 'no_')) else ''
    return ''


def _members(members, typ, role):
    return [ref for kind, ref, name in members if kind == typ and name == role]


def collect(graph, events, source):
    """Reconcile OSM identities, requiring exact graph topology for all supplementary tags."""
    roads = {int(w): (tuple(map(int, nodes)), tags) for w, nodes, tags in graph}
    vertices = {n for path, _ in roads.values() for n in path}
    # A higher id is only a conservative prefilter. Reject any added point
    # that is shared, gated or involved in a source turn or sign relation.
    prior_max = max(vertices, default=0)
    inserted_ways, references, related = {}, Counter(), set()
    ways, barred, blocked, found = {}, set(), {}, set()
    changes = {}
    restrictions, signs, via_points = [], [], {}
    for kind, ident, tags, *data in events:
        if kind == 'n':
            if ((ident in vertices or ident > prior_max)
                    and (not _access(tags) or tags.get('barrier') in BLOCKS and
                         not any(tags.get(k) in PUBLIC for k in ACCESS))):
                barred.add(ident)
        elif kind == 'w' and ident in roads:
            found.add(ident)
            inserted = {n for n in data[0] if n > prior_max}
            references.update(inserted)
            reason = _reject(roads[ident], tags, data[0], inserted)
            if reason:
                blocked[str(ident)] = reason
                continue
            if inserted:
                inserted_ways[ident] = inserted
            supplementary = {k: v for k, v in tags.items()
                             if k == 'destination' or k.startswith('destination:')
                             or k in {'maxspeed', 'maxspeed:forward', 'maxspeed:backward'}}
            # Older passes carried a subset of the tags, so new keys are
            # supplementary evidence. Preserve conflicts and removals.
            changed = {k: [v, tags.get(k)] for k, v in roads[ident][1].items()
                       if (k == 'destination' or k.startswith('destination:')) and tags.get(k) != v}
            if changed:
                changes[str(ident)] = changed
            if supplementary:
                ways[str(ident)] = supplementary
        elif kind == 'r':
            members = data[0]
            related.update(ref for typ, ref, role in members if typ == 'n' and ref > prior_max)
            if not any(ref in roads for typ, ref, role in members if typ == 'w'):
                continue
            if tags.get('type') in SIGNS:
                signs.append([ident, tags, members])
            elif tags.get('type') in RESTRICTION and _restriction(tags):
                restrictions.append([ident, tags, members])
                via = _members(members, 'w', 'via')
                if via:
                    # Pin a via-way transition at its actual shared vertex, even
                    # if either way continues beyond the connection.
                    for before in _members(members, 'w', 'from'):
                        for after in _members(members, 'w', 'to'):
                            sequence = [before, *via, after]
                            for a, b in zip(sequence, sequence[1:]):
                                if a in roads and b in roads:
                                    via_points[f'{a}/{b}'] = sorted(set(roads[a][0]) & set(roads[b][0]))
    densified = []
    for ident, additions in inserted_ways.items():
        if additions & (barred | related) or any(references[n] > 1 for n in additions):
            blocked[str(ident)] = 'added_junction_or_restriction'
            ways.pop(str(ident), None)
            changes.pop(str(ident), None)
        else:
            densified.append(ident)
    for ident in roads.keys() - found:
        blocked[str(ident)] = 'missing_in_snapshot'
    return dict(format=FORMAT, source=source, license='© OpenStreetMap contributors, ODbL 1.0',
                road_count=len(roads), ways=ways, changes=changes, blocked=blocked,
                barriers=sorted(barred & vertices), densified=sorted(densified),
                restrictions=sorted(restrictions), signs=sorted(signs), via=via_points)


class MovementRules:
    """Check the exact ordered way sequence entering a transfer node."""

    def __init__(self, path):
        if isinstance(path, dict):
            data = path
        else:
            limit = 128 << 20
            with gzip.open(path, 'rb') as content:
                raw = content.read(limit + 1)
                if len(raw) > limit:
                    raise ValueError('Oversized offline movement index')
                data = json.loads(raw)
        if data['format'] != FORMAT:
            raise ValueError('Unsupported movement index')
        self.source = data['source']
        self.blocked = set(map(int, data['blocked']))
        self.block_reasons = {int(w): why for w, why in data['blocked'].items()}
        self.barriers = set(data['barriers'])
        self.densified = set(data.get('densified', ()))
        self.signs = data['signs']
        self.changes = {int(w): v for w, v in data.get('changes', {}).items()}
        self.ways = {int(w): t for w, t in data['ways'].items()}
        self._turns = defaultdict(list)
        for _, tags, members in data['restrictions']:
            rule = _restriction(tags)
            targets = set(_members(members, 'w', 'to'))
            starts = _members(members, 'w', 'from')
            via = _members(members, 'n', 'via')
            middle = _members(members, 'w', 'via')
            if not rule or not targets:
                continue
            for first in starts:
                if len(via) == 1 and not middle:
                    self._turns[(first, via[0])].append(((), rule, targets))
                elif middle:
                    sequence = [first, *middle]
                    # An only_* restriction keeps this origin on the specified
                    # path at each transfer. A no_* rule bans the last transfer.
                    for i, current in enumerate(sequence):
                        if i < len(middle) and not rule.startswith('only_'):
                            continue
                        next_ways = {sequence[i + 1]} if i < len(middle) else targets
                        for other in next_ways:
                            joins = data['via'].get(f'{current}/{other}', ())
                            if not joins and rule.startswith('only_'):
                                # An enforced continuation can disappear at
                                # the edge of a partial extract. Never infer
                                # an alternative turn through this corridor.
                                self.blocked.add(first)
                                self.block_reasons.setdefault(first, 'unresolved_mandatory_via')
                            for node in joins:
                                self._turns[(current, node)].append((tuple(sequence[:i]), rule, next_ways))

    def supplement(self, way, tags):
        """Reconcile additions, changes and removals against the original way."""
        result = dict(tags)
        for key in self.changes.get(way, ()):
            result.pop(key, None)
        result.update(self.ways.get(way, {}))
        return result

    def allows(self, before, via_node, after, traversed=()):
        if before in self.blocked or after in self.blocked or via_node in self.barriers:
            return False
        for prefix, rule, outgoing in self._turns.get((before, via_node), ()):
            if prefix:
                # Some traversals include the current leg, and the same source
                # way can be split into multiple consecutive directed edges.
                history = tuple(w for w, _ in groupby((*traversed, before)))[:-1]
                if history[-len(prefix):] != prefix:
                    continue
            if rule == 'no_u_turn' and before == after and not prefix:
                continue  # Graph rejects edges returning to their own predecessor.
            if rule.startswith('only_') != (after in outgoing):
                return False
        return True


def _entities(path, graph):
    import osmium

    ids = {int(w) for w, _, _ in graph}
    kinds = {t['highway'] for _, _, t in graph}
    filters = [('highway', k) for k in sorted(kinds | {'construction', 'proposed', 'motorway_junction'})]
    filters += [('type', k) for k in (*RESTRICTION, *SIGNS)]
    filters += [('barrier', k) for k in sorted(BLOCKS)]
    filters += [(key, value) for key in ACCESS for value in sorted(RESTRICTED)]
    for o in osmium.FileProcessor(str(path)).with_filter(osmium.filter.TagFilter(*filters)):
        if o.is_node():
            yield 'n', o.id, dict(o.tags)
        elif o.is_way() and o.id in ids:
            yield 'w', o.id, dict(o.tags), [n.ref for n in o.nodes]
        elif o.is_relation() and o.tags.get('type', '').startswith(('restriction', 'destination')):
            yield 'r', o.id, dict(o.tags), [(m.type, m.ref, m.role) for m in o.members]


def write(data, path):
    body = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    with open(path, 'wb') as stream:
        with gzip.GzipFile(filename='', mode='wb', mtime=0, fileobj=stream) as z:
            z.write(body)
    print(data['road_count'], 'ways,', Counter(data['blocked'].values()), 'blocked,',
          len(data['changes']), 'ways with changed or removed legends,',
          len(data['barriers']), 'barriers,', len(data['restrictions']), 'rules,',
          len(data['signs']), 'signs,', len(data['ways']), 'ways with legend or speed tags')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ways', type=Path, required=True, help='Trusted local first-pass cache only')
    parser.add_argument('--pbf', type=Path, required=True)
    parser.add_argument('--source', required=True, help='Dated source URL')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.ways.open('rb') as f:
        main, links = pickle.load(f)[:2]
    roads = main + links
    write(collect(roads, _entities(args.pbf, roads), args.source), args.out)

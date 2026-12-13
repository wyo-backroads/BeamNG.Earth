"""Compare a prior motorway decision inventory with a directed Overture index.

This is an evidence audit. Even a new legend needs reconciliation and replay.
Pass only trusted local sign-builder intermediate files to --ways and --nodes.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

from overture_destinations import index, match
from build_fr_decisions import Graph, Places
from extract_fr_movement_rules import MovementRules


def compare(graph, inventory, data):
    ix = index(data)
    rows = []
    for row in inventory['decisions']:
        if row.get('network', 'motorway') != 'motorway':
            continue
        lon, lat = row['approach'][-1]
        if not any(w <= lon < e and s <= lat < n for w, s, e, n in data['boxes']):
            continue
        node, incoming = row['id'], row['way']
        for branch in row['branches']:
            outgoing = branch['way']
            pairs = [(a, b) for a in graph.prev.get(node, ()) if a.way == incoming
                     for b in graph.next.get(node, ()) if b.way == outgoing and graph.allowed(a, b)]
            rules = []
            if len(pairs) != 1:
                reason = 'movement_unverified'
            else:
                a, b = pairs[0]
                rules = match(ix, incoming, node, outgoing, graph.point(a.nodes[-2]),
                              graph.point(node), graph.point(b.nodes[1]))
                if not rules:
                    reason = 'no_matching_rule'
                elif not any(r['names'] for r in rules):
                    reason = 'no_names'
                elif branch['names']:
                    reason = 'already_named'
                else:
                    reason = 'candidate_for_unnamed_arm'
            rows.append(dict(incoming=incoming, node=node, outgoing=outgoing, point=[lon, lat],
                             prior_names=branch['names'], reason=reason,
                             records=[dict(segment=r['from_segment_id'], ordinal=r['ordinal'], labels=r['labels'])
                                      for r in rules]))
    return dict(release=data['release'], source=data['source'], inventory=inventory.get('catalogue'),
                boxes=data['boxes'], rules=graph.rules.source, counts=Counter(r['reason'] for r in rows),
                movements=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ways', type=Path, required=True)
    parser.add_argument('--nodes', type=Path, required=True)
    parser.add_argument('--rules', type=Path, required=True, help='Passenger-car supplement for the same roads')
    parser.add_argument('--index', type=Path, required=True, help='Output of overture_destinations.py')
    parser.add_argument('--inventory', type=Path, required=True, help='Previous audit_fr_navigation.py inventory')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.ways.open('rb') as f:
        mainline, links, *_ = pickle.load(f)
    with args.nodes.open('rb') as f:
        places = Places(*pickle.load(f))
    graph = Graph(mainline, links, places, rules=MovementRules(args.rules))
    report = compare(graph, json.loads(args.inventory.read_bytes()), json.loads(args.index.read_bytes()))
    args.out.write_bytes((json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode('utf8'))
    print(len(report['movements']), report['counts'])


if __name__ == '__main__':
    main()

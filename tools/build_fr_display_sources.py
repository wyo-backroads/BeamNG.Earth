#!/usr/bin/env python3
"""Update the French VMS catalogue from pinned OSM point and directed-way extracts.

The two pickle inputs are trusted local intermediates from the sign index build.
The JSON point extract supplies OSM node tags and coordinates. Existing camera
sites and reviewed locations are retained.
"""
try:
    import npyfirst  # noqa: F401  (apply the server's numerical guard before NumPy)
except ModuleNotFoundError as exc:
    if exc.name != "npyfirst":
        raise
    if __package__:
        from . import npyfirst  # noqa: F401
    elif __name__ == "__main__":
        raise

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
from exitsigns import _direction, _refs, is_expressway


SCALE = np.array([75_500., 111_130.])
ROAD_CLASSES = ('motorway', 'trunk')
SUPPORTS = {'pole': 'pole', 'post': 'pole', 'gantry': 'gantry', 'cantilever': 'pole'}


def is_display(tags):
    signs = {part.strip() for part in tags.get('traffic_sign', '').split(';')}
    return (tags.get('animated') != 'digital_information'
            and bool(signs & {'variable_message', 'variable_message_sign'}
                     or tags.get('highway') == 'variable_message_sign'))


def route_compatible(a, b):
    return (a['highway'] == b['highway'] and bool(_refs(a) & _refs(b)))


class RoadIndex:
    def __init__(self, ways, ids, lon, lat, wanted):
        self.roads, self.start, self.end = {}, defaultdict(list), defaultdict(list)
        self.exact = defaultdict(set)
        segments, way_ids = [], []
        for way, refs, tags in ways:
            direction = _direction(tags)
            if not direction or (tags['highway'] not in ROAD_CLASSES and not is_expressway(tags)):
                continue
            refs = np.asarray(refs)[::direction]
            if len(refs) < 2:
                continue
            j = np.searchsorted(ids, refs)
            if (j >= len(ids)).any() or not np.array_equal(ids[j], refs):
                continue
            path = np.column_stack((lon[j], lat[j])) * SCALE
            self.roads[way] = (refs, path, tags)
            self.start[refs[0]].append(way)
            self.end[refs[-1]].append(way)
            for node in wanted.intersection(refs):
                self.exact[node].add(way)
            for a, b in zip(path[:-1], path[1:]):
                length = float(np.linalg.norm(b - a))
                if length < .05:
                    continue
                pts = np.linspace(a, b, int(np.ceil(length / 55.)) + 1)
                segments.extend(zip(pts[:-1], pts[1:]))
                way_ids.extend([way]*(len(pts)-1))
        self.segments = np.asarray(segments)
        self.way_ids = np.asarray(way_ids)
        self.tree = cKDTree(self.segments.mean(axis=1))

    def match(self, row):
        point, ident, tags = np.asarray(row['position']) * SCALE, row['id'], row['tags']
        indices = self.tree.query_ball_point(point, 65.)
        if not indices:
            return None
        seg = self.segments[indices]
        roads = self.way_ids[indices]
        arc = seg[:, 1] - seg[:, 0]
        lengths = np.linalg.norm(arc, axis=1)
        axes = arc / lengths[:, None]
        t = np.clip(((point - seg[:, 0]) * axes).sum(axis=1), 0., lengths)
        gaps = np.linalg.norm(seg[:, 0] + t[:, None] * axes - point, axis=1)
        exact = self.exact[ident]
        direction = tags.get('traffic_sign:direction', tags.get('direction'))
        relative = direction in ('forward', 'backward')
        if relative and not exact:
            return None
        order = sorted(range(len(indices)), key=lambda i: (gaps[i], roads[i], indices[i]))
        for i in order:
            way = int(roads[i])
            _, _, source = self.roads[way]
            if exact and way not in exact:
                continue
            if relative and (_direction(source) < 0) != (direction == 'backward'):
                continue
            if gaps[i] > (2. if exact else 24.):
                break
            if not exact and any(roads[j] != way and gaps[j] < gaps[i]+4.
                                 and np.dot(axes[j], axes[i]) < .65 for j in order):
                return None
            return way, axes[i].round(6).tolist()
        return None

    def neighbours(self, way, point):
        """A one-way, uniquely continuing source split within the placement search."""
        refs, path, tags = self.roads[way]
        point = np.asarray(point)*SCALE
        choices = [way]
        for endpoint, adjacent in ((0, self.end), (-1, self.start)):
            if np.linalg.norm(path[endpoint] - point) > 145.:
                continue
            tangent = path[1]-path[0] if endpoint == 0 else path[-1]-path[-2]
            options = []
            for other in adjacent[refs[endpoint]]:
                if other == way:
                    continue
                _, line, flags = self.roads[other]
                if not route_compatible(tags, flags):
                    continue
                heading = line[-1]-line[-2] if endpoint == 0 else line[1]-line[0]
                if np.dot(tangent, heading) > .92*np.linalg.norm(tangent)*np.linalg.norm(heading):
                    options.append(int(other))
            if len(options) == 1:
                choices.extend(options)
        return sorted(set(choices))


def update(catalogue, candidates, road_index):
    rows = catalogue['gantries']
    nodes = {p['id']: p for p in candidates if is_display(p['tags'])}
    known = {n for row in rows for n in row.get('osm_nodes', ())}
    by_way = defaultdict(list)
    for row in rows:
        by_way[row['way']].append(row)
    for ident, node in sorted(nodes.items()):
        if ident in known or node['tags'].get('support') == 'wall':
            continue
        match = road_index.match(node)
        if match is None:
            continue
        way, travel = match
        point = node['position']
        duplicates = [row for row in by_way[way]
                      if np.linalg.norm((np.asarray(row['point'])-point)*SCALE) < 12.]
        if duplicates:
            row = min(duplicates, key=lambda r: r['id'])
            row['display'] = True
            row.setdefault('osm_nodes', []).append(ident)
            continue
        row = dict(id=ident, point=point, way=way, travel=travel, route=road_index.roads[way][2].get('ref', ''),
                   display=True, heads=0, osm_nodes=[ident])
        rows.append(row)
        by_way[way].append(row)
    for row in rows:
        if not row.get('display') or row['way'] not in road_index.roads:
            continue
        tags = road_index.roads[row['way']][2]
        if is_expressway(tags):
            row['expressway'] = True
        ways = road_index.neighbours(row['way'], row['point'])
        if len(ways) > 1:
            row['ways'] = ways
        values = [nodes[n]['tags'] for n in row.get('osm_nodes', ()) if n in nodes]
        supports = {SUPPORTS.get(t.get('support', t.get('man_made'))) for t in values}
        supports.discard(None)
        if not row.get('heads') and len(supports) == 1:
            row['support'] = supports.pop()
    rows.sort(key=lambda r: r['id'])
    return catalogue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalogue', type=Path)
    parser.add_argument('points', type=Path)
    parser.add_argument('ways', type=Path)
    parser.add_argument('nodes', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--snapshot', required=True, help='timestamp of the matched Geofabrik France source')
    args = parser.parse_args()
    catalogue, points = (json.loads(path.read_text(encoding='utf-8')) for path in (args.catalogue, args.points))
    with args.ways.open('rb') as f:
        ways, *_ = pickle.load(f)
    with args.nodes.open('rb') as f:
        ids, lon, lat = pickle.load(f)
    index = RoadIndex(ways, ids, lon, lat, {row['id'] for row in points if is_display(row['tags'])})
    data = update(catalogue, points, index)
    data['source'] = (f'Geofabrik France OpenStreetMap snapshot {args.snapshot}. Directed motorway/trunk '
                      'and mapped expressway matches for variable-message signs or motorway traffic-camera gantries. '
                      'DIR Centre-Est supplement for A47.')
    rows = data.pop('gantries')
    base = json.dumps(data, indent=2, ensure_ascii=False)[:-2]
    serial = ',\n'.join('    ' + json.dumps(row, ensure_ascii=False, separators=(',', ':')) for row in rows)
    args.output.write_text(base + ',\n  "gantries": [\n' + serial + '\n  ]\n}\n', encoding='utf-8')
    print(f'{len(rows)} sites, {sum(r["display"] for r in rows)} displays')


if __name__ == '__main__':
    main()

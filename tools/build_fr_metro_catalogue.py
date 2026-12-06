"""Compile surveyed Paris Métro street access and stair directions from Overpass JSON.

Use [out:json];node["railway"="subway_entrance"](48.7990,2.2220,48.9200,2.4700)->.entrances;
(.entrances;way(bn.entrances)["highway"="steps"];);out geom;
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


OUT = Path(__file__).resolve().parents[1] / 'server/data/fr_paris_metro.json'
# The three covered entrances identified by the City of Paris, in surveyed node order.
COVERED = {258885375, 939683726, 602612813}  # Abbesses, Porte Dauphine, Châtelet-Sainte-Opportune
HERITAGE_EXCEPTIONS = {12596143656, 257081527, 1015891798}  # Monceau, two Nation entrances
BLOCKED = {'private', 'no', 'construction', 'disused', 'abandoned'}


def _bearing(a, b):
    north = b['lat'] - a['lat']
    east = (b['lon'] - a['lon']) * math.cos(math.radians(a['lat']))
    return (math.degrees(math.atan2(east, north)) % 360., 111132. * math.hypot(east, north))


def _steps(way, at):
    start, end = way['geometry'][0], way['geometry'][-1]
    other = end if at == 0 else start
    top, bottom = start, end
    tags = way['tags']
    incline = tags.get('incline', '')
    if incline == 'up':
        top, bottom = end, start
    elif incline != 'down':
        top, bottom = (start, other) if at == 0 else (end, other)
    bearing, length = _bearing(top, bottom)
    if not 0.7 <= length <= 12.:
        return None
    priority = (incline in ('up', 'down'), tags.get('step_count', '').isdigit(), min(length, 6.), -way['id'])
    return priority, top, round(bearing, 1)


def build(doc):
    step_ends = defaultdict(list)
    for item in doc['elements']:
        if item['type'] != 'way' or not item.get('geometry') or not item.get('nodes'):
            continue
        if item['tags'].get('highway') != 'steps' or item['tags'].get('access') in BLOCKED:
            continue
        for at in (0, -1):
            if step := _steps(item, at):
                step_ends[item['nodes'][at]].append(step)

    rows = []
    for item in doc['elements']:
        if item['type'] != 'node':
            continue
        ident, tags = item['id'], item['tags']
        if tags.get('railway') != 'subway_entrance' or tags.get('access') in BLOCKED:
            continue
        searchable = ' '.join(str(tags.get(key, '')) for key in ('artist_name', 'artist:wikipedia', 'architect',
                                                                'wikidata', 'wikipedia', 'image')).casefold()
        labelled = 'guimard' in searchable or tags.get('artist:wikidata') == 'Q316422'
        style = (2 if ident in COVERED else 1 if labelled or ident in HERITAGE_EXCEPTIONS or
                 (tags.get('heritage:operator') == 'mhs' and bool(tags.get('wikidata'))) else 0)
        # Building doors, lifts and surface entries to covered complexes need no generic open stair prop.
        if not style and (tags.get('indoor') == 'yes' or tags.get('door', 'no') != 'no'
                          or tags.get('elevator') == 'yes' or tags.get('wheelchair') == 'yes'):
            continue
        options = step_ends.get(ident)
        if options:
            _, mouth, bearing = max(options, key=lambda option: option[0])
        elif not style and tags.get('level') not in (None, '', '0', '0;1'):
            continue
        else:
            mouth, bearing = item, None
        rows.append([ident, round(mouth['lat'], 7), round(mouth['lon'], 7), style, bearing])

    # Multiple OSM access tags can describe the same physical stair mouth. Keep the strongest record.
    kept = []
    for row in sorted(rows, key=lambda record: (-record[3], record[4] is None, record[0])):
        _, lat, lon, _, _ = row
        if not any(abs(lat - old[1]) < .00003 and abs(lon - old[2]) < .000043 and
                   math.hypot((lat - old[1]) * 111132., (lon - old[2]) * 73200.) < 3. for old in kept):
            kept.append(row)
    return {'source': '© OpenStreetMap contributors, ODbL 1.0 — https://www.openstreetmap.org/copyright',
            'timestamp': doc['osm3s']['timestamp_osm_base'],
            'covered_reference': 'https://www.paris.fr/pages/paris-celebre-hector-guimard-en-2024-25892',
            'entrances': sorted(kept, key=lambda row: (row[2], row[1], row[0]))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survey', type=Path)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    doc = build(json.loads(args.survey.read_text(encoding='utf-8')))
    if len(doc['entrances']) < 400 or sum(row[3] == 2 for row in doc['entrances']) != len(COVERED):
        parser.error('survey is incomplete')
    args.out.write_text(json.dumps(doc, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print(f"Wrote {len(doc['entrances'])} Paris Métro entrances to {args.out}")

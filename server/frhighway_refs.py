"""Small reviewed reference compositions; road placement remains geometry-based."""
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name('data') / 'fr_motorway_reference_signs.json'
ADDON_DATA = DATA.with_name('fr_motorway_addon_references.json')


@lru_cache(maxsize=1)
def addon_catalogue():
    doc = json.loads(ADDON_DATA.read_text(encoding='utf-8'))
    if doc['format'] != 1:
        raise ValueError('Unsupported French add-on motorway reference catalogue')
    return doc


@lru_cache(maxsize=1)
def catalogue():
    doc = json.loads(DATA.read_text(encoding='utf-8'))
    if doc['format'] != 1:
        raise ValueError('Unsupported French motorway reference catalogue')
    return doc['junctions']


def supplement(live, frame, box):
    """Combine the reviewed sites and the live index at the directed road-identity level."""
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
    west, east, south, north = min(lon), max(lon), min(lat), max(lat)
    data = addon_catalogue()
    objects = {obj['id']: obj for obj in live}
    ramps = {obj.get('exit', {}).get('ramp_id') for obj in live}
    for site in data['exits']:
        review = site['review']
        lo, la = review['junction']
        ramp_id = review['ramp_id']
        if west <= lo <= east and south <= la <= north and ramp_id not in ramps:
            objects.setdefault(-ramp_id, dict(id=-ramp_id, lon=lo, lat=la, exit=dict(site['source'], fr_bundled=True)))
    for site in data['through']:
        through = site['source']
        lo, la = through['point']
        if not (west <= lo <= east and south <= la <= north):
            continue
        way_id, = through['main_ids']
        for obj in live:
            current = obj.get('through')
            if current and way_id in current['main_ids'] and _same_destination_station(current, through):
                # A current measured kilometre board takes precedence over the photo.
                if not current['label'].get('distances'):
                    objects[obj['id']] = dict(obj, through=dict(current, label=through['label']))
                break
        else:
            sign_id = -(1 << 60) - way_id
            objects[sign_id] = dict(id=sign_id, lon=lo, lat=la, through=dict(through, fr_bundled=True))
    return list(objects.values())


def _same_destination_station(current, reviewed):
    import signmesh

    scale = [111320 * math.cos(math.radians(reviewed['point'][1])), 110540.]
    distance = np.linalg.norm((np.asarray(current['point']) - reviewed['point']) * scale)
    if distance > 350.:
        return False
    a, b = (np.diff(np.asarray(source['approach'])[[0, -1]], axis=0)[0] * scale
            for source in (current, reviewed))
    if float(a @ b) <= .85 * np.linalg.norm(a) * np.linalg.norm(b):
        return False
    label = current['label']
    names = label.get('fr_full_names') or label['names']
    return bool(names) and {signmesh.clean(n) for n in names} <= {
        signmesh.clean(n) for n in reviewed['label']['names']}


def enrich(objects):
    out = []
    references = catalogue() + [site['review'] for site in addon_catalogue()['exits']]
    for obj in objects:
        extra = obj.get('exit')
        if not extra or len(extra.get('approach', ())) < 2:
            out.append(obj)
            continue
        path = np.asarray(extra['approach'], float)
        p = path[-1]
        scale = np.array([111320*math.cos(math.radians(p[1])), 110540.])
        delta = (path[-1]-path[-2])*scale
        travel = delta/max(np.linalg.norm(delta), 1e-9)
        matches = [r for r in references if ('ramp_id' not in r or r['ramp_id'] == extra.get('ramp_id'))
                   and str(r['exit_ref']) == extra['label'].get('ref', '')
                   and np.linalg.norm((p-r['junction'])*scale) <= r.get('radius_m', 140.)
                   and travel@np.asarray(r['travel']) > .85]
        if len(matches) == 1:
            r = matches[0]
            extra = dict(extra, label=dict(extra['label'], **r['exit']), fr_reference=r['id'])
            if 'main' in r:
                extra['through_label'] = r['main']
            if 'main' in r or 'support' in r:
                extra['fr_support'] = r.get('support', 'gantry')
            if 'station_m' in r:
                extra['fr_station_m'] = r['station_m']
            main_tags = dict(extra.get('main_tags', {}))
            if 'route' in r:  # the earlier reviewed motorway records carry this explicitly
                main_tags.update(highway='motorway', ref=r['route'])
            if 'lanes' in r:
                main_tags['lanes'] = str(r['lanes'])
            extra['main_tags'] = main_tags
            obj = dict(obj, exit=extra)
        out.append(obj)
    return out

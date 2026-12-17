"""A new server gets, at most, one signed-in-process offer for the first local level."""
import os
import time
from pathlib import Path
from .releases import BASE, BUILD, read, save


def cards():
    batch = read(BASE/'spotlight.json')
    if batch['version'] != 1:
        raise ValueError('Unsupported Spotlight version.')
    return {p['id']: p for p in batch['places'] if p.get('approved') is True and p.get('country') == 'FR'
            and p.get('build') == BUILD['scenery'] and p['spawn']['verification'] in ('offline', 'driven')
            and 41 < p['spawn']['lat'] < 52 and -6 < p['spawn']['lon'] < 10 and p['spawn']['width'] >= 5.5
            and 0 <= p['spawn']['heading'] < 360}


def offer(folder, sid, key):
    if key not in cards():
        raise ValueError('Unavailable destination. Try normal play or copy coordinates.')
    save(folder/'drive.json', dict(edition='scenery', session=sid, build=BUILD['scenery'],
                                   until=int(time.time())+600, id=key))


def take():
    if not os.getenv('ATLAS_DRIVE') or not os.getenv('ATLAS_SCENERY_HOME'):
        return
    path = Path(os.environ['ATLAS_SCENERY_HOME'])/'drive.json'
    claimed = path.with_suffix('.used')
    try:
        path.replace(claimed)
        data = read(claimed, {})
        claimed.unlink()
        if (data['session'] == os.environ['ATLAS_DRIVE'] and data['edition'] == 'scenery'
                and data['build'] == BUILD['scenery'] and time.time() < data['until'] <= time.time()+600
                and data['id'] in cards()):
            return data['id']
    except (ValueError, TypeError, OSError, KeyError):
        return

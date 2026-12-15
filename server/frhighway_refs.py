"""Small reviewed reference compositions; road placement remains geometry-based."""
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
import dmath
import dnp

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
    import exitsigns
    import signlayout

    def bounds(margin):
        x0, y0, x1, y1 = np.asarray(box) + [-margin, -margin, margin, margin]
        lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
        return min(lon), max(lon), min(lat), max(lat)

    data = addon_catalogue()
    objects = {obj['id']: obj for obj in live}
    ramps = {obj.get('exit', {}).get('ramp_id') for obj in live}
    west, east, south, north = bounds(0.)
    query_w, query_e, query_s, query_n = bounds(exitsigns.QUERY_MARGIN)
    x0, y0, x1, y1 = np.asarray(box) + [-signlayout.MARGIN, -signlayout.MARGIN, signlayout.MARGIN, signlayout.MARGIN]
    for site in data['exits']:
        review = site['review']
        lo, la = review['junction']
        ramp_id = review['ramp_id']
        if ramp_id in ramps:
            continue
        here = west <= lo <= east and south <= la <= north
        stations = review.get('guide_stations')
        if not here and stations and query_w <= lo <= query_e and query_s <= la <= query_n:
            path = exitsigns._xy(frame, site['source']['approach'])
            end = exitsigns._station(path, 1e12)
            if end is not None:
                for distance in stations:
                    if end[2] < distance + 20.:
                        continue
                    (x, y), _, _ = exitsigns._station(path, end[2] - distance)
                    if x0 <= x < x1 and y0 <= y < y1:
                        here = True
                        break
        if here:
            objects.setdefault(-ramp_id, dict(id=-ramp_id, lon=lo, lat=la, exit=dict(site['source'], fr_bundled=True)))
    west, east, south, north = bounds(signlayout.MARGIN)
    for site in data['through']:
        through = site['source']
        lo, la = through['point']
        if not (west <= lo <= east and south <= la <= north):
            continue
        way_id = through['main_ids'][0]
        if 'id' in site:
            sign_id = site['id']
            objects.setdefault(sign_id, dict(id=sign_id, lon=lo, lat=la, through=dict(through, fr_bundled=True)))
            continue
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

    scale = [111320 * dmath.cos(math.radians(reviewed['point'][1])), 110540.]
    distance = dnp.norm((np.asarray(current['point']) - reviewed['point']) * scale)
    if distance > 350.:
        return False
    a, b = (np.diff(np.asarray(source['approach'])[[0, -1]], axis=0)[0] * scale
            for source in (current, reviewed))
    if float(dnp.matmul(a, b)) <= .85 * dnp.norm(a) * dnp.norm(b):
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
        scale = np.array([111320*dmath.cos(math.radians(p[1])), 110540.])
        delta = (path[-1]-path[-2])*scale
        travel = delta/max(dnp.norm(delta), 1e-9)
        matches = [r for r in references if ('ramp_id' not in r or r['ramp_id'] == extra.get('ramp_id'))
                   and (not r.get('fallback_only') or extra.get('fr_bundled'))
                   and ('match_names' not in r or r['match_names'] == extra['label'].get('names'))
                   and str(r['exit_ref']) == extra['label'].get('ref', '')
                   and dnp.norm((p-r['junction'])*scale) <= r.get('radius_m', 140.)
                   and dnp.matmul(travel, np.asarray(r['travel'])) > .85]
        if len(matches) == 1:
            r = matches[0]
            label = dict(extra['label'], **r['exit'])
            label.pop('fr_full_names', None)
            extra = dict(extra, label=label, fr_reference=r['id'])
            if aliases := r.get('main_aliases'):
                extra['main_ids'] = list(dict.fromkeys((*extra['main_ids'], *aliases)))
            if 'main' in r:
                extra['through_label'] = r['main']
            if 'main' in r or 'support' in r:
                extra['fr_support'] = r.get('support', 'gantry')
            if 'station_m' in r:
                extra['fr_station_m'] = r['station_m']
            if 'guide_stations' in r:
                extra['fr_guide_stations'] = r['guide_stations']
            if 'advance_gantries' in r:
                extra['fr_advance_gantries'] = r['advance_gantries']
            main_tags = dict(extra.get('main_tags', {}))
            if 'route' in r:  # the earlier reviewed motorway records carry this explicitly
                main_tags.update(highway='motorway', ref=r['route'])
            if 'lanes' in r:
                main_tags['lanes'] = str(r['lanes'])
            extra['main_tags'] = main_tags
            obj = dict(obj, exit=extra)
        out.append(obj)
    return out


def _reviewed_advance(frame, obj, advance, path, length, pavements, area, elev, chunks, occupied):
    """Keep the signed distance and look for sound supports close to the surveyed station."""
    import exitsigns
    import frhighwaysigns as fr
    import frroaddecor
    import signlayout
    import throughsigns

    extra = obj['exit']
    metres = advance['metres']
    import guidesight
    for shift in (0., -6., 6., -12., 12., -18., 18.):
        station = length-metres+shift
        distance = f'{metres-shift:g} m'
        main = extra.get('through_label') if advance.get('main') else None
        if main:
            main = dict(main, fr_lane_distance=distance)
        if not 0. <= station <= length-20.:
            continue
        at, travel, _ = exitsigns._station(path, station)
        if not (area[0] <= at[0] < area[2] and area[1] <= at[1] < area[3]):
            continue
        match = throughsigns._candidate(pavements, at, travel, extra['main_ids'], exact=True)
        if match is None:
            continue
        lanes = fr.lane_count(pavements, at, travel, extra['main_ids'], extra.get('main_tags'), candidate=match)
        panels = fr.planned_panels(main, extra['label'], lanes, distance, extra['side'])
        if not any(panel['exit'] for panel in panels):
            return None
        controls = min(advance.get('lane_control', 0), lanes)
        positions = frroaddecor.lane_positions(match, controls) if controls else ()
        for panel in panels:
            panel['kind'] = 'advance'
            if controls and panel['exit']:
                panel['fr_lane_control'] = controls
                panel['fr_lane_positions'] = positions
        # A separate stack beside the speed heads needs a wider sound verge.
        # On a constrained approach put the exit stack above the cabinets.
        for stacked in (False, True) if controls and len(panels) == 1 else (False,):
            if stacked:
                panels[0]['fr_lane_stacked'] = True
            sign = throughsigns._assembly(frame, obj, pavements, at, travel, area, elev, chunks, None,
                side=extra['side'], distance=distance, branch_panels=panels, check_span=True, match=match)
            if sign is None or any(signlayout.overlap(sign, other) for other in occupied):
                continue
            if not guidesight.readable(frame, elev, sign, path, station, match[2][2].kmh, lanes,
                                       metres-shift, chunks, occupied):
                continue
            if controls:
                sign.update(fr_lane_control=controls, fr_lane_positions=positions,
                            fr_lane_speeds=frroaddecor.lane_speeds(match[2][2], controls,
                                                                  advance.get('lane_speeds', ())))
            return sign
    return None


def place_reviewed_advances(frame, exits, overheads, objects, contexts, area, elev, chunks):
    """Fit photographed guides on their directed approaches."""
    import exitsigns

    for oid, obj in sorted(objects.items()):
        extra = obj.get('exit', {})
        advances = extra.get('fr_advance_gantries')
        if not advances:
            continue
        path = exitsigns._xy(frame, extra['approach'])
        end = exitsigns._station(path, 1e12)
        if end is None:
            continue
        pavements = contexts[oid]
        for advance in advances:
            metres = advance['metres']
            if end[2] < metres + 20.:
                continue
            keep = [s for s in exits if (s['id'], s['kind'], s['advance_m']) != (oid, 'advance', metres)]
            sign = _reviewed_advance(frame, obj, advance, path, end[2], pavements, area, elev, chunks,
                                    (*keep, *overheads))
            if sign is not None:
                exits, overheads = keep, [*overheads, sign]
    return exits, overheads


def shared_advance(frame, split, port, pavements, area, elev, chunks, distance):
    """Place both lane stacks and the later exit advance above their common approach."""
    import exitsigns
    import frhighwaysigns as fr
    import frmotorway_layout
    import throughsigns

    branch, advance = split['exit'], port['exit']
    path = exitsigns._xy(frame, advance['approach'])
    end = exitsigns._station(path, 1e12)
    if end is None or end[2] < distance:
        return None
    q, travel, _ = exitsigns._station(path, end[2]-distance)
    if not (area[0] <= q[0] < area[2] and area[1] <= q[1] < area[3]):
        return None
    split_path = exitsigns._xy(frame, branch['approach'])
    near = exitsigns._nearest(q, [('', None, split_path, 0.)])
    if near is None or near[0] > 3. or float(dnp.matmul(near[7], travel)) < .98:
        return None
    split_tail = split_path[near[4]+1:]
    remaining = dnp.norm(split_tail[0]-near[6]) + dnp.norm(np.diff(split_tail, axis=0), axis=1).sum()
    if not 10. <= remaining <= 75.:
        return None
    # Both destinations must really use the same directed mainline at this station.
    main = throughsigns._candidate(pavements, q, travel, branch['main_ids'], exact=True)
    forward = throughsigns._candidate(pavements, q, travel, advance['main_ids'], exact=True)
    if main is None or forward is None or main[1] != forward[1] or main[0] > 6. or main[2][2].cls != 'motorway':
        return None
    lanes = fr.lane_count(pavements, q, travel, branch['main_ids'], branch.get('main_tags'))
    branch_lanes = fr.branch_lane_count(branch['label'])
    if not 0 < branch_lanes < lanes:
        return None
    panels = fr.planned_panels(frmotorway_layout.through_content(branch), branch['label'], lanes, '', branch['side'])
    if len(panels) != 2 or panels[0]['exit']:
        return None
    panels[0]['fr_advance'] = dict(label=advance['label'], distance=f'{distance} m',
                                   source_id=port['id'], advance_m=distance)
    for panel in panels:
        panel['kind'] = 'decision'
    return throughsigns._assembly(frame, split, pavements, q, travel, area, elev, chunks, None,
                                 side=branch['side'], branch_panels=panels, check_span=True)


def share_gantries(frame, exits, overheads, objects, contexts, area, elev, chunks):
    """Replace matching separate supports only when the reviewed combo fits."""
    import signlayout

    references = {obj['exit']['fr_reference']: obj for obj in objects.values()
                  if obj.get('exit', {}).get('fr_reference')}
    for spec in addon_catalogue().get('shared_gantries', ()):
        split, port = references.get(spec['split']), references.get(spec['advance'])
        if split is None or port is None:
            continue
        distance = spec['advance_m']
        shared = shared_advance(frame, split, port, contexts[split['id']], area, elev, chunks, distance)
        if shared is None:
            continue
        expected = {(p['exit'], signlayout.label_key(p['label'])) for p in shared['panels']}
        if any((p['exit'], signlayout.label_key(p['label'])) not in expected
               for s in overheads if s['id'] == split['id'] for p in s['panels']):
            continue
        keep_overhead = [sign for sign in overheads if sign['id'] != split['id']]
        replaced = {(split['id'], 'decision', ''), (port['id'], 'advance', f'{distance} m')}
        keep_roadsides = [sign for sign in exits if (sign['id'], sign['kind'], sign['distance']) not in replaced]
        if any(signlayout.overlap(shared, other) for other in (*keep_overhead, *keep_roadsides)):
            continue
        exits, overheads = keep_roadsides, [*keep_overhead, shared]
    return exits, overheads

"""French mainline/exit boards sharing safe overhead supports.

These assemblies are scenery estimates from mapped road geometry and labels,
not a survey of the actual gantries. No through-city name is inferred from an exit.
"""
from collections import OrderedDict
from concurrent.futures import CancelledError
from functools import lru_cache
from itertools import combinations
import json
import logging
import threading
import time

import numpy as np
import frsignsurface
import dnp
import guidesight

import throughsigns

log = logging.getLogger('earthd.highwaysigns')
ADVANCE_SHARE_M = 50.
ADVANCE_STATIONS = (1000., 500.)
ADVANCE_SHIFTS = (12., -12., 24., -24., 40., -40.)
SHARED_ADVANCE_M = 750.


def read_main_tags(tags, remote, bounds, ids):
    """Read only the reference/class of exact OSM mainline IDs, no geometry column.

    Older weekly sign shards discard these fields. Use the same pinned, range-
    cached highway source as the road renderer, never a nearby road's reference.
    """
    import osmtags
    import frrouteinfo
    rd, files = tags._reader, {osmtags.PATH: remote}
    con, proto, errors = rd._connect(files, 'demand')
    try:
        uri = f"'{proto}://{osmtags.PATH}'"
        groups = tags._groups(con, uri, remote, 'demand')
        candidates = tags._candidates(groups, bounds)
        columns = ('id', 'bbox', 'highway', 'ref')
        if not candidates or not all(set(columns) <= set(groups[g]['cols']) for g in candidates):
            return {}
        available = set.intersection(*(set(groups[g]['cols']) for g in candidates))
        optional = [c for c in ('oneway', 'lanes', 'int_ref', 'destination', 'destination:forward',
                    'destination:backward', 'destination:lanes', 'destination:lanes:forward',
                    'destination:lanes:backward', 'destination:distance',
                    'motorroad', 'expressway', *frrouteinfo.DESTINATION_KEYS) if c in available]
        rd._fetch(files, {osmtags.PATH: [p for g in candidates for c in (*columns, *optional)
                                       for p in groups[g]['cols'][c]]}, 'demand')
        x0, y0, x1, y1 = map(float, bounds)
        numbers = ','.join(str(int(wid)) for wid in ids)
        if not numbers:
            return {}
        selected = ', '.join('"'+c+'"' for c in ('id', 'highway', 'ref', *optional))
        query = (f'SELECT {selected} FROM read_parquet({uri}) '
                 f'WHERE id IN ({numbers}) AND bbox.xmin <= {x1} AND bbox.xmax >= {x0} '
                 f'AND bbox.ymin <= {y1} AND bbox.ymax >= {y0}')
        return {int(row[0]): dict(highway=row[1], ref=row[2] or '',
                    **{k: str(v) for k, v in zip(optional, row[3:]) if v is not None})
                for row in con.execute(query).fetchall()}
    except Exception:
        for error in errors:
            if isinstance(error, osmtags.rangeread.Changed):
                raise error
        raise
    finally:
        con.close()


class MainlineTags:
    """Small optional metadata lookup, shared by neighbouring French sign tiles."""

    def __init__(self, raw_dir, fetcher):
        import osmtags
        self.tags = osmtags.OsmTags(raw_dir, fetcher)
        self.cache, self.lock = OrderedDict(), threading.Lock()
        self.retry = 0.

    def enrich(self, objects):
        import exitsigns
        import frhighwaysigns
        import osmtags
        result = []
        with self.lock:
            for obj in objects:
                extra = obj.get('exit')
                known = through_content(extra) if extra else None
                if (not extra or 'fr_advance_only_m' in extra or extra.get('fr_through_label')
                        or (known and not known.get('route_only')) or time.monotonic() < self.retry):
                    result.append(obj)
                    continue
                ids = tuple(sorted(set(extra['main_ids'])))
                try:
                    for attempt in (0, 1):
                        version, remote = self.tags.version()
                        key = version, ids
                        if key in self.cache:
                            self.cache.move_to_end(key)
                            break
                        path = np.asarray(extra['approach'], float)
                        lo, hi = path.min(axis=0)-.0001, path.max(axis=0)+.0001
                        try:
                            self.cache[key] = read_main_tags(self.tags, remote, (*lo, *hi), ids)
                        except osmtags.rangeread.Changed:
                            self.tags._forget()
                            if attempt:
                                raise
                            continue
                        break
                    rows = list(self.cache[key].values())
                    # All available exact matches must agree on the route class/number.
                    refs = {row['ref'] for row in rows if row['ref']}
                    classes = {row['highway'] for row in rows}
                    if len(classes) == 1 and len(refs) <= 1 and all(
                            row['highway'] in exitsigns.MAIN_CLASSES or exitsigns.is_expressway(row) for row in rows):
                        tag = dict(extra.get('main_tags', {}), highway=next(iter(classes)))
                        if refs:
                            tag['ref'] = next(iter(refs))
                        for k in ('int_ref', 'oneway', 'expressway', 'motorroad', 'lanes'):
                            values = {row[k] for row in rows if k in row}
                            if len(values) == 1:
                                tag.setdefault(k, next(iter(values)))
                        extra = dict(extra, main_tags=tag)
                        posted = {}
                        for row in rows:
                            label = frhighwaysigns.full_label(throughsigns.label(row, french=True))
                            if label:
                                signature = (tuple(label['names']), tuple(frhighwaysigns.refs(label)),
                                             tuple(label.get('distances', ())), frhighwaysigns.itinerary_refs(label))
                                posted[signature] = label
                        if len(posted) == 1:
                            extra['through_label'] = next(iter(posted.values()))
                        obj = dict(obj, exit=extra)
                    while len(self.cache) > 512:
                        self.cache.popitem(last=False)
                except CancelledError:
                    raise
                except Exception as error:
                    self.retry = time.monotonic()+60.
                    log.warning('French mainline references unavailable; existing signs retained: %s', error)
                result.append(obj)
        return result


def through_content(extra):
    import frrouterefs

    tags = extra.get('main_tags', {})
    content = extra.get('through_label') or throughsigns.label(tags, french=True)
    if content:
        return content
    # A mapped current-road reference is usable without inventing destinations.
    # Never borrow destination:ref or the ramp's reference for the mainline.
    refs = frrouterefs.compact(throughsigns.values(tags.get('ref')) + throughsigns.values(tags.get('int_ref')))
    if not refs:
        return None
    return dict(ref='', names=list(refs), routes=list(refs), direction='', route_only=True)


def _has_destinations(label):
    return bool(label and not label.get('route_only')
                and (label.get('names') or label.get('fr_full_names') or label.get('fr_blocks')))


def index_through_labels(objects):
    """Mainline legends by their mapped OSM way, with the inferred records marked."""
    labels = {}
    for obj in objects:
        if extra := obj.get('through'):
            ids, label, point = extra['main_ids'], extra['label'], extra['point']
            if label.get('fr_advance_distance'):
                continue
            inferred = bool(extra.get('fr_inferred_destination'))
        elif (extra := obj.get('exit')) and extra.get('main_id') is not None:
            ids, label, point = (extra['main_id'],), through_content(extra), extra['approach'][-1]
            inferred = False
        else:
            continue
        if _has_destinations(label):
            for wid in ids:
                labels.setdefault(wid, []).append((obj['id'], point, extra['approach'], label, inferred))
    return labels


def mapped_through_label(frame, pavements, match, labels_by_way):
    """Use a nearby posted legend only on the same directed rendered approach."""
    import exitsigns
    import frhighwaysigns
    import signmesh

    _, fid, near, travel, _ = match
    way = exitsigns._way_id(fid)
    records = labels_by_way.get(way, ())
    labels = ({}, {})  # explicit legends always take precedence over inferred ones
    for oid, point, path, label, inferred in records:
        q, = exitsigns._xy(frame, [point])
        distance = dnp.norm(q-near[6])
        if distance > 1500.:
            continue
        direction = exitsigns._nearest(q, [('', None, exitsigns._xy(frame, path), 0.)])
        if direction is None:
            continue
        source = throughsigns._candidate(pavements, q, direction[7], (way,), exact=True, classes=(match[2][2].cls,))
        if source is None or source[0] > 8. or dnp.dot(source[3], travel) < .85:
            continue
        label = frhighwaysigns.full_label(label)
        names = tuple(signmesh.clean(name) for name in label.get('names', ()))
        found = (distance, oid, label)
        nearest = labels[inferred].get(names)
        if nearest is None or found[:2] < nearest[:2]:
            labels[inferred][names] = found
    matching = labels[0] or labels[1]
    return next(iter(matching.values()))[2] if len(matching) == 1 else None


def full_exit_destinations(obj):
    """Recover additional explicit ramp legends from the existing sign shard."""
    import exitsigns
    extra = obj.get('exit')
    if not extra or extra.get('fr_reference'):
        return obj
    label = extra['label']
    if label.get('fr_blocks'):
        return obj
    names = label.get('fr_full_names') or exitsigns.extended_destination_names(label, extra.get('ramp_tags', {}))
    return dict(obj, exit=dict(extra, label=dict(label, names=names))) if names else obj


def roadside_size(label, kind, state=None):
    if kind == 'ramp':
        return 1.55, .65
    # The same exit survives across neighboring tiles with identical legend data.
    return _roadside_size(json.dumps(label, sort_keys=True, ensure_ascii=False), kind == 'advance')


@lru_cache(maxsize=1024)
def _roadside_size(encoded_label, advance):
    import frhighwaysigns
    plan = frhighwaysigns.compose(json.loads(encoded_label), True, '500 m' if advance else '', roadside=True)
    return (plan['width'], plan['height']) if plan else (2.8, .65)


def _advance_cantilever(frame, sign, obj, pavements, elev, chunks, *, source=None, full_span=False):
    """Keep the existing advance station and fit one right shoulder column."""
    import frhighwaysigns

    extra = obj['exit']
    match = _advance_approach(extra, pavements, np.asarray(sign['road_point']), np.asarray(sign['travel']),
                              source=source)
    if match is None:
        return None
    stacks = frhighwaysigns.roadside_stacks(sign)
    if not stacks:
        return None
    return mount_guide(frame, sign, match, pavements, elev, chunks, stacks, full_span=full_span)


def mount_guide(frame, sign, match, pavements, elev, chunks, stacks, *, full_span=False):
    """Use a validated station for either a D31 or a conventional advance assembly."""
    import exitsigns

    _, _, near, travel, paved_width = match
    at = near[6]
    right = np.array([travel[1], -travel[0]])
    edge = lane_edge(near, paved_width, right)
    # The face covers the selected side of the approach, while the post stays out
    # of the whole rendered ribbon including its paved shoulder.
    board = edge - min(3.2, edge*.65)
    width = max(plan['width'] for plan, _ in stacks)
    height = max(offset+plan['height'] for plan, offset in stacks)
    if getattr(near[2], 'deck', False):
        import frsigndecks

        support = frsigndecks.supports(match, chunks, height, side=0 if full_span else 1)
        if support is None:
            return None
        offsets, bases, z, bottom = support
        board = min(board, offsets[-1]-width/2+.4)
        if board-width/2 < -edge-.4:
            return None
        left = -width/2+.15
        arm = dict(post=offsets[-1]-board, base=bases[-1], left=left,
                   beam=bottom+max(offset+plan['body_height'] for plan, offset in stacks)*.48)
        if full_span:
            arm.update(left=offsets[0]-board, left_post=offsets[0]-board, left_base=bases[0])
        return dict(sign, centre=[*map(float, at+right*board), z], travel=travel.tolist(), bottom=bottom,
                    width=width, height=height, fr_deck=True, fr_advance_arm=arm)
    start = max(edge+1.25, board+width/2+.70)
    arm_left = -width/2 + .15
    outlines = frsignsurface.outlines(pavements, at)
    if full_span:
        from frgantries import fit_ground

        # A parallel slip lane may occupy the entire shoulder. Use the
        # gantry fitter's long-arm option for a one-way D31: its offset
        # limit, deck checks, under-beam clearance and four-corner footing
        # tests still apply over the full adjacent ribbon.
        single = sign.get('interchange') == 'D31' and near[2].oneway
        mount = fit_ground(frame, pavements, match, elev, chunks, (board-width/2, board+width/2),
                           fallback=single, depth=.39)
        if mount is None:
            return None
        offsets, bases, road_z, bottom, arm_only = mount
        if bottom-min(bases) > 9.:
            return None
        left, post = (offset-board for offset in offsets)
        beam = bottom+max(offset+plan['body_height'] for plan, offset in stacks)*.48
        centre = at+right*board
        arm = dict(post=post, base=bases[1], left=left, beam=beam)
        if not arm_only:
            arm.update(left_post=left, left_base=bases[0])
        return dict(sign, centre=[*map(float, centre), road_z], travel=travel.tolist(), bottom=bottom,
                    width=width, height=height, fr_advance_arm=arm)
    for offset in (0., .75, 1.5, 2.25, 3.):
        post = start+offset
        span = post-board-arm_left
        if span > 10.0:
            return None
        foot = at+right*post
        if not exitsigns._clear(foot, .80, outlines):
            continue
        # The post and every part of the projected panel/beam must clear decks.
        samples = at+np.linspace(board-width/2, post+.35, int(np.ceil(span))+2)[:, None]*right
        if any(exitsigns._on_deck(point, chunks, 1.1) for point in samples):
            continue
        feet = at+(post+np.array([-.32, .32]))[:, None]*right
        samples = np.vstack((samples, feet))
        lat, lon, _ = frame.enu_to_geodetic(samples[:, 0], samples[:, 1], 0.)
        heights = np.asarray(elev(lat, lon), dtype=float)
        ground = np.asarray(frame.geodetic_to_enu(lat, lon, heights)[2])
        if not np.isfinite(ground).all() or abs(ground[-2]-ground[-1]) > .30:
            continue
        centre = at+right*board
        surface = exitsigns._ground_z(frame, elev, centre)
        base = exitsigns._ground_z(frame, elev, foot)
        if not np.isfinite([surface, base]).all():
            continue
        bottom = max(float(ground.max()), surface, base)+6.
        if bottom-base > 9.:
            continue  # descending shoulder would need an unusually tall support
        beam = bottom+max(offset+plan['body_height'] for plan, offset in stacks)*.48
        return dict(sign, centre=[*map(float, centre), surface], travel=travel.tolist(), bottom=bottom,
                    width=width, height=height,
                    fr_advance_arm=dict(post=post-board, base=base, left=arm_left, beam=beam))
    return None


def _advance_approach(extra, pavements, q, travel, *, exact=False, source=None):
    """Use one-sided arms on a motorway or a verified divided expressway."""
    import exitsigns

    tags = extra.get('main_tags', {})
    cls = tags.get('highway')
    mapped = exitsigns.is_expressway(tags)
    if cls is None or cls == 'motorway':
        classes = ('motorway',)
    elif (cls == 'trunk' and extra.get('fr_support') != 'cantilever') or mapped:
        classes = (cls,)
        exact = True
    else:
        return None
    match = throughsigns._candidate(pavements, q, travel, extra['main_ids'],
                                     exact=exact or extra.get('fr_bundled', False), classes=classes)
    if match is None and cls is None:
        match = throughsigns._candidate(pavements, q, travel, extra['main_ids'], exact=True, classes=('trunk',))
    if source is not None and (match is None or match[0] > 8.):
        import frdistanceboards

        near = exitsigns._nearest(q, [('', None, source, 0.)])
        if near is not None and near[0] <= 2. and dnp.dot(near[7], travel) >= .96:
            for kind in classes if cls is not None else ('motorway', 'trunk'):
                row = {'class': kind, 'main_ids': extra['main_ids']}
                match = frdistanceboards._match(pavements, row, q, source, near)
                if match is not None:
                    break
    if match is not None and match[0] <= 8. and (
            match[2][2].cls == 'motorway' or divided_expressway(pavements, match, mapped=mapped)):
        return match
    return None


def _cantilever_extents(sign):
    """Face, arm and upright as separate envelopes for sign conflict checks."""
    arm = sign.get('fr_advance_arm')
    if arm is None:
        return [sign]
    travel = np.asarray(sign['travel'])
    right = np.array([travel[1], -travel[0], 0.])
    centre = np.asarray(sign['centre'])
    reach = arm['post']-arm['left']
    arm_centre = centre+right*(arm['left']+reach/2)
    post_centre = centre+right*arm['post']
    extents = [sign,
               dict(sign, centre=arm_centre, width=reach, bottom=arm['beam']-.25, height=.5),
               dict(sign, centre=post_centre, width=.64, bottom=arm['base'], height=arm['beam']-arm['base']+.35)]
    if 'left_post' in arm:
        extents.append(dict(sign, centre=centre+right*arm['left_post'], width=.64,
                            bottom=arm['left_base'], height=arm['beam']-arm['left_base']+.35))
    return extents


def _support_clear(candidate, existing):
    import signlayout

    return not any(signlayout.overlap(envelope, other)
                   for envelope in _cantilever_extents(candidate)
                   for source in existing if not source.get('fr_unplaced') or 'fr_advance_arm' in source
                   for other in _cantilever_extents(source))


def _destination_advance(label):
    import exitsigns
    import frservices
    import signmesh

    if exitsigns.sign_style(label) != 'exit':
        return False
    services = {name.casefold() for name in frservices.names(label)}
    return (any(signmesh.clean(name, False).casefold() not in services for name in label['names'])
            or not services and bool(label['ref'] or label.get('routes')))


def _advance_sources(frame, roadside, objects, contexts, area, represented=()):
    """Recover the signed stations even when the shoulder cannot host a temporary board."""
    import exitsigns

    result = [s for s in roadside if s['kind'] != 'advance' or (s['id'], s['advance_m']) not in represented]
    paths = {}
    present = {(s['id'], s.get('fr_nominal_m', s['advance_m'])) for s in roadside if s['kind'] == 'advance'}.union(represented)
    sources = [(oid, extra) for oid, obj in sorted(objects.items())
               if (extra := obj.get('exit')) and _destination_advance(extra['label'])]
    for oid, extra in sources:
        path = exitsigns._xy(frame, extra['approach'])
        end = exitsigns._station(path, 1e12)
        if end is None:
            continue
        paths[oid] = path, end
        if area is None:
            continue
        alternate = None
        if 'fr_advance_only_m' in extra:
            distances = (extra['fr_advance_only_m'],)
        elif 'fr_guide_stations' in extra:
            distances = extra['fr_guide_stations']
        elif extra.get('fr_reference') or len(sources) < 2:
            distances = ADVANCE_STATIONS
        else:
            alternate = SHARED_ADVANCE_M
            distances = (*ADVANCE_STATIONS, alternate)
        for distance in distances:
            if end[2] < distance+20. or (oid, distance) in present:
                continue
            q, travel, _ = exitsigns._station(path, end[2]-distance)
            if not (area[0] <= q[0] < area[2] and area[1] <= q[1] < area[3]):
                continue
            match = _advance_approach(extra, contexts[oid], q, travel, source=path)
            if match is None:
                continue
            result.append(dict(id=oid, kind='advance', style='exit', label=extra['label'], side=extra['side'],
                               distance=f'{distance:g} m', advance_m=distance, road_point=q, travel=travel,
                               fr_unplaced=True, fr_alternate=distance == alternate))
    return result, paths


def _raise_advance(frame, sign, source, pavements, elev, chunks, occupied, path, *, allow_span):
    for full_span in (False, True) if allow_span else (False,):
        candidate = _advance_cantilever(frame, sign, source, pavements, elev, chunks, source=path, full_span=full_span)
        if candidate is not None and _support_clear(candidate, occupied):
            if path is not None:
                import exitsigns
                distance = sign['advance_m']
                station = exitsigns._station_data(path)[2][-1]-distance
                match = _advance_approach(source['exit'], pavements, np.asarray(sign['road_point']),
                                          np.asarray(sign['travel']), source=path)
                if match is not None and not guidesight.readable(
                        frame, elev, candidate, path, station, match[2][2].kmh, match[2][2].lanes, distance,
                        chunks, [s for s in occupied if s.get("kind") != "advance"]):
                    continue
            return candidate
    return None


def _advance_groups(stations, roadside):
    """Search only nearby stations, with every pair in a group within ADVANCE_SHARE_M."""
    if len(stations) < 2:
        return
    axis = int(np.argmax(np.ptp([point for _, point, _ in stations], axis=0)))
    ordered = sorted(stations, key=lambda station: station[1][axis])
    for start, (i, a, da) in enumerate(ordered):
        nearby = []
        for index in range(start+1, len(ordered)):
            j, b, db = ordered[index]
            if b[axis]-a[axis] > ADVANCE_SHARE_M+1e-9:
                break
            if roadside[i]['id'] == roadside[j]['id']:
                continue
            gap = dnp.norm(a-b)
            if gap <= ADVANCE_SHARE_M and dnp.dot(da, db) >= .985:
                nearby.append((j, b, db, gap))
                yield -2, gap, tuple(sorted((i, j))), np.mean([a, b], axis=0)
        for (j, b, db, first), (k, c, dc, second) in combinations(nearby, 2):
            if roadside[j]['id'] == roadside[k]['id']:
                continue
            gap = max(first, second, dnp.norm(b-c))
            if gap <= ADVANCE_SHARE_M and dnp.dot(db, dc) >= .985:
                indices, points = zip(*sorted(((i, a), (j, b), (k, c)), key=lambda station: station[0]))
                yield -3, gap, indices, np.mean(points, axis=0)


def _close_advance_stations(frame, roadside, objects, contexts, paths):
    """Find independently measured advance stations on the same rendered pavement."""
    import exitsigns

    advances = [(i, sign) for i, sign in enumerate(roadside)
                if sign['kind'] == 'advance' and sign['style'] == 'exit']
    if len({sign['id'] for _, sign in advances}) < 2:
        return []
    by_way = {}
    for i, sign in advances:
        extra = objects[sign['id']]['exit']
        if sign['id'] not in paths:
            path = exitsigns._xy(frame, extra['approach'])
            paths[sign['id']] = path, exitsigns._station(path, 1e12)
        path, end = paths[sign['id']]
        if end is None or end[2] < sign.get('fr_nominal_m', sign['advance_m'])+20.:
            continue
        q, travel, _ = exitsigns._station(path, end[2]-sign.get('fr_nominal_m', sign['advance_m']))
        match = _advance_approach(extra, contexts[sign['id']], q, travel, exact=True, source=path)
        if match is not None and match[0] <= 6.:
            by_way.setdefault(match[1], []).append((i, match[2][6], match[3]))
    candidates = (group for stations in by_way.values() for group in _advance_groups(stations, roadside))
    # Try the full span first. Every eligible pair remains available on failure.
    return sorted(candidates, key=lambda group: group[:3])


def _share_advance_arms(frame, roadside, overheads, objects, contexts, elev, chunks, paths):
    import signroads

    result = list(roadside)
    for _, _, indices, at in _close_advance_stations(frame, roadside, objects, contexts, paths):
        if any(result[i] is None or 'fr_advance_arm' in result[i] for i in indices):
            continue
        if all(result[i].get('fr_alternate') for i in indices):
            continue
        # The shortest advance notice sits above the farther exits' faces.
        primary, *others = sorted(indices, key=lambda i: (-result[i]['advance_m'], result[i]['id']))
        base = result[primary]
        pavements = [contexts[result[i]['id']] for i in indices]
        pvs = pavements[0]
        if any(rows is not pvs for rows in pavements[1:]):
            unique = {}
            for rows in pavements:
                for row in rows:
                    fid, _, line, _ = row
                    key = fid, len(line), tuple(line[0, :2]), tuple(line[-1, :2])
                    unique.setdefault(key, row)
            pvs = signroads.Pavements(unique.values())
        import exitsigns
        import frservices
        path, end = paths[base['id']]
        existing = (*overheads, *(sign for k, sign in enumerate(result) if k not in indices and sign is not None))
        allow_span = all(_destination_advance(result[i]['label']) for i in indices)
        # Solve a shared stack as one obstacle before assigning its owner.
        # An exit advance may coincide with a *different* exit's final.
        proposed = dict(base, centre=at)
        shifts = (0.,)
        if (not any(objects[result[i]['id']]['exit'].get('fr_reference') for i in indices)
                and any(frservices.sightline_conflict(proposed, s) for s in overheads)):
            shifts = (85., -85., 65., -65.)
        for shift in shifts:
            point = at
            if shift:
                distance = base.get('fr_nominal_m', base['advance_m'])+shift
                if distance < 25. or end[2] < distance+20.:
                    continue
                point = exitsigns._station(path, end[2]-distance)[0]
            stack = []
            for i in (primary, *others):
                sign = result[i]
                source = paths[sign['id']][0]
                match = exitsigns._nearest(point, [('', None, source, 0.)])
                if match is None or match[0] > 6. or dnp.dot(match[7], sign['travel']) < .92:
                    break
                _, lengths, arc = exitsigns._station_data(source)
                measured = float(arc[-1]-arc[match[4]]-lengths[match[4]]*match[5])
                metres = round(measured) if shift else sign.get('fr_nominal_m', sign['advance_m'])
                if measured < 25.:
                    break
                stack.append(dict(sign, advance_m=metres, distance=f'{metres:g} m', fr_measured_m=measured))
            if len(stack) != len(indices):
                continue
            partners = [{k: s[k] for k in ('label', 'distance', 'side', 'fr_measured_m')} for s in stack[1:]]
            shared = dict(stack[0], road_point=point, fr_advance_partners=partners)
            candidate = _raise_advance(frame, shared, objects[base['id']], pvs, elev, chunks, existing, path,
                                       allow_span=allow_span)
            if candidate is None or (shift and any(frservices.sightline_conflict(candidate, s) for s in overheads)):
                continue
            result[primary] = dict(candidate, fr_spacing_owner=at.tolist()) if shift else candidate
            for i in others:
                result[i] = None
            break
    return [sign for sign in result if sign is not None]


def advance_cantilevers(frame, roadside, overheads, objects, contexts, elev, chunks, *, area=None):
    """Fit destination boards overhead at the signed station or a nearby clear section."""
    import exitsigns
    import frservices
    import frhighwaysigns
    import signlayout

    # A finalized shared gantry already carries this exit's advance panel.
    represented = {(advance['source_id'], advance['advance_m']) for sign in overheads
                   for panel in sign['panels'] if panel.get('fr_advance_plan')
                   and (advance := panel.get('fr_advance')) and 'source_id' in advance}
    sourced, paths = _advance_sources(frame, roadside, objects, contexts, area, represented)
    result = _share_advance_arms(frame, sourced, overheads, objects, contexts, elev, chunks, paths)
    for i, sign in enumerate(result):
        if sign['kind'] != 'advance' or 'fr_advance_arm' in sign:
            continue
        if sign.get('fr_alternate'):
            result[i] = None
            continue
        oid = sign['id']
        obj, pavements = objects[oid], contexts[oid]
        path, end = paths.get(oid, (None, None))
        guide = _destination_advance(sign['label'])
        existing = (*overheads, *(other for k, other in enumerate(result) if k != i and other is not None))
        extra = obj['exit']
        if (not sign.get('fr_unplaced') and frhighwaysigns.activity_exit(sign['label'])
                and not any(signlayout.reading_conflict(sign, other) for other in existing)):
            # Prefer an already fitted D41 shoulder board for a local zone.
            continue
        candidate = _raise_advance(frame, sign, obj, pavements, elev, chunks, existing, path, allow_span=guide)
        if candidate is not None:
            advance_neighbours = [other for other in existing if other.get('kind') in ('advance', 'through')
                                  and (not other.get('fr_unplaced') or 'fr_advance_arm' in other)]
            if (end is not None and not extra.get('fr_reference') and 'fr_advance_only_m' not in extra
                    and any(frservices.sightline_conflict(candidate, other) for other in advance_neighbours)):
                for shift in (*frservices.ALTERNATES_M[3:], *frservices.SPACING_ALTERNATES_M):
                    distance = sign.get('fr_nominal_m', sign['advance_m'])+shift
                    if distance < 25. or end[2] < distance+20.:
                        continue
                    point, travel, _ = exitsigns._station(path, end[2]-distance)
                    if area is not None and not (area[0] <= point[0] < area[2] and area[1] <= point[1] < area[3]):
                        continue
                    shifted = dict(sign, road_point=point, travel=travel, advance_m=distance, distance=f'{distance:g} m')
                    trial = _raise_advance(frame, shifted, obj, pavements, elev, chunks, existing, path, allow_span=guide)
                    if trial is not None and not any(frservices.sightline_conflict(trial, other)
                                                     for other in advance_neighbours):
                        candidate = dict(trial, fr_spacing_owner=candidate['centre'])
                        break
            result[i] = candidate
            continue
        # A blocked raised mounting does not invalidate a previously
        # fitted reviewed shoulder at the requested distance. Verify it
        # against the same approaching lanes before moving the stage.
        if (extra.get('fr_reference') and not sign.get('fr_unplaced')
                and end is not None and sign.get('advance_m')):
            match = _advance_approach(extra, pavements, np.asarray(sign['road_point']),
                                      np.asarray(sign['travel']), source=path)
            if match is not None:
                spec = match[2][2]
                # The approach can be wider before an earlier diverge.
                # Use the local ribbon, not the eventual ramp's lane tag.
                lanes = spec.lanes or frhighwaysigns.lane_count(
                    pavements, sign['road_point'], sign['travel'], extra['main_ids'], candidate=match)
                if guidesight.readable(frame, elev, sign, path, end[2]-sign['advance_m'], spec.kmh, lanes,
                                       sign['advance_m'], chunks, existing):
                    continue
        motorway = extra.get('main_tags', {}).get('highway') == 'motorway'
        matched = guide and (motorway or _advance_approach(extra, pavements, np.asarray(sign['road_point']),
                                                          np.asarray(sign['travel']), source=path) is not None)
        if matched and end is not None:
            for shift in (ADVANCE_SHIFTS[:2] if 'fr_guide_stations' in extra else ADVANCE_SHIFTS):
                distance = sign.get('fr_nominal_m', sign['advance_m'])+shift
                if end[2] < distance+20.:
                    continue
                point, travel, _ = exitsigns._station(path, end[2]-distance)
                # Small support corrections retain a sensible 50 m
                # reading unit on distant advances. Keep surveyed metres.
                text_m = 50*round(distance/50) if distance >= 400. else distance
                shifted = dict(sign, road_point=point, travel=travel, advance_m=distance, distance=f'{text_m:g} m')
                candidate = _raise_advance(frame, shifted, obj, pavements, elev, chunks, existing, path, allow_span=True)
                if candidate is not None:
                    break
        if candidate is not None or sign.get('fr_unplaced'):
            result[i] = candidate
        # If a raised fit fails the sight check, keep a previously fitted
        # ground sign. Its footprint and source station already passed.
    return [sign for sign in result if sign is not None]


def add_overheads(frame, roadside, objects, contexts, area, elev, chunks, replaced, *, through_labels=None):
    """One motorway decision assembly; try upstream ground if a deck blocks it.

    Planning is independent of whether a roadside decision panel could be placed.
    Advance mounts are handled separately. Ownership is resolved after grouping.
    """
    import exitsigns
    import frhighwaysigns
    import frdecisions
    if len(objects) == 2:
        shared = frdecisions.paired_fork(frame, objects, contexts, area, elev, chunks)
        if shared is not None:
            replaced.update((oid, 'decision', '') for oid in objects)
            return [shared]
    assemblies = []
    for oid, obj in sorted(objects.items()):
        extra = obj['exit']
        if 'fr_advance_only_m' in extra or exitsigns.sign_style(extra['label']) != 'exit':
            continue
        tags = extra.get('main_tags', {})
        main_class = tags.get('highway')
        reviewed_cantilever = (main_class == 'trunk' and extra.get('fr_reference')
                               and extra.get('fr_support') == 'cantilever')
        lower_expressway = exitsigns.is_expressway(tags)
        if main_class not in (None, 'motorway', 'trunk') and not lower_expressway:
            continue
        classes = (main_class,) if main_class is not None else ('motorway', 'trunk')
        exact = extra.get('fr_bundled', False) or ((main_class == 'trunk' or lower_expressway) and not reviewed_cantilever)
        pavements = contexts[oid]
        approach = exitsigns._xy(frame, extra['approach'])
        end = exitsigns._station(approach, 1e12)
        if end is None:
            continue
        stations = (35., 75., 130., 200.)
        if 'fr_station_m' in extra:
            stations = (extra['fr_station_m'], *stations)
        for distance in stations:
            if end[2] < distance+20.:
                continue
            q, travel, _ = exitsigns._station(approach, end[2]-distance)
            if not (area[0] <= q[0] < area[2] and area[1] <= q[1] < area[3]):
                continue
            candidate = throughsigns._candidate(pavements, q, travel, extra['main_ids'], classes=classes, exact=exact)
            if candidate is None and main_class in (None, 'motorway'):
                candidate = _advance_approach(extra, pavements, q, travel, source=approach)
            if candidate is None:
                continue
            expressway = candidate[2][2].cls != 'motorway' and not reviewed_cantilever
            if expressway and exitsigns._way_id(candidate[1]) not in extra['main_ids']:
                continue
            content = through_content(extra)
            if through_labels and not reviewed_cantilever and not _has_destinations(content):
                content = mapped_through_label(frame, pavements, candidate, through_labels) or content
            if expressway:
                if not _has_destinations(content):
                    # Draw just the mapped current-road cartouches when the
                    # index has no through names. Never reuse the ramp's refs.
                    refs = (content or {}).get('routes', ())
                    content = dict(routes=refs, route_only=True) if refs else None
                if content:
                    content = dict(content, fr_expressway=True)
            lanes = frhighwaysigns.lane_count(pavements, q, travel, extra['main_ids'], tags, candidate=candidate)
            # First attempt a verified continuation on the same support.
            # If a wider combined face cannot fit, keep the original exit.
            choices = [content]
            if not expressway and not _has_destinations(content):
                continuation = frdecisions.continuation_label(extra, exitsigns._way_id(candidate[1]))
                if continuation:
                    choices.insert(0, continuation)
            for content in choices:
                boards = frhighwaysigns.planned_panels(content, extra['label'], lanes, '', extra['side'])
                if not any(panel['exit'] for panel in boards):
                    continue
                local_arm = len(boards) == 1 and frhighwaysigns.activity_exit(extra['label'])
                for panel in boards:
                    panel['kind'] = 'decision'
                    if expressway:
                        panel['fr_expressway'] = True
                    preferred = 'cantilever' if local_arm else 'gantry'
                    panel['fr_support'] = 'gantry' if expressway else extra.get('fr_support', preferred)
                assembly = throughsigns._assembly(frame, obj, pavements, q, travel, area, elev, chunks,
                    None, side=extra['side'], allow_outside=True, branch_panels=boards, match=candidate)
                # Distinct faces for the very same split may yet be grouped
                # by signlayout. They are not upstream occluders of each other.
                if assembly is not None and guidesight.readable(
                        frame, elev, assembly, approach, end[2]-distance, candidate[2][2].kmh, lanes,
                        distance, chunks):
                    assemblies.append(assembly)
                    replaced.add((oid, 'decision', ''))
                    break
            else:
                continue
            break
    return assemblies


def place_through(frame, obj, pavements, area, elev, chunks=()):
    """Recover a mapped mainline board at a nearby clear point on its source approach."""
    import exitsigns
    import frhighwaysigns
    import signlayout

    extra = obj['through']
    content = frhighwaysigns.full_label(extra['label'])
    if content is not extra['label']:
        obj = dict(obj, through=dict(extra, label=content))
    q = exitsigns._xy(frame, [extra['point']])[0]
    approach = exitsigns._xy(frame, extra['approach'])
    near = exitsigns._nearest(q, [('', None, approach, 0.)])
    if near is None:
        return [], []
    if not (area[0]-65. <= q[0] < area[2]+65. and area[1]-65. <= q[1] < area[3]+65.):
        return [], []
    geometry = exitsigns._station_data(approach)
    _, lengths, arc = geometry
    k, t = near[4:6]
    station = arc[k] + t*lengths[k]
    lane_sign = content.get('fr_through_lane_count') or content.get('fr_median')
    distance_sign = content.get('distances') or content.get('fr_advance_distance')
    if lane_sign:
        shifts = (0.,)
    elif distance_sign:
        shifts = (0., -8., 8., -16., 16.)
    else:
        shifts = (0., -12., 12., -24., 24., -40., 40.)
    tags = extra.get('main_tags', {})
    expressway = exitsigns.is_expressway(tags)
    classes = (tags['highway'],) if expressway else exitsigns.MAIN_CLASSES
    exact = extra.get('fr_bundled', False) or expressway
    # Choose before testing tile ownership so a boundary cannot move one copy
    # to a different station. The source context has the full approach path.
    window = (q[0]-65., q[1]-65., q[0]+65., q[1]+65.)
    initial = None
    for shift in shifts:
        if shift and not 0. < station+shift < arc[-1]:
            continue
        point = q if not shift else exitsigns._station(approach, station+shift, geometry)[0]
        at = near if not shift else exitsigns._nearest(point, [('', None, approach, 0.)])
        found = throughsigns.match_source(pavements, point, approach, at, extra['main_ids'], classes,
                                         exact=exact or bool(shift), geometry=geometry)
        if found is None:
            continue
        if not shift:
            initial = found
        recovered = bool(shift) or not exitsigns._way_matches(found[1], found[2][2], extra['main_ids'])
        sides, raised = _mount_through(frame, obj, content, pavements, point, found, window, elev, chunks,
                                      expressway, check_span=recovered)
        if raised and not guidesight.readable(frame, elev, raised[0], approach, station+shift,
                                               found[2][2].kmh, found[2][2].lanes, 0., chunks):
            continue
        if sides or raised:
            return ([s for s in sides if signlayout.owns(area, s)], [s for s in raised if signlayout.owns(area, s)])
    if initial is not None and not (lane_sign or distance_sign):
        for found in throughsigns.ground_continuations(pavements, initial):
            sides, raised = _mount_through(frame, obj, content, pavements, found[2][6], found, window, elev, chunks,
                                          expressway, check_span=True)
            if sides or raised:
                return ([s for s in sides if signlayout.owns(area, s)], [s for s in raised if signlayout.owns(area, s)])
    return [], []


def _mount_through(frame, obj, content, pavements, q, found, area, elev, chunks, expressway, *, check_span):
    import frhighwaysigns

    extra = obj['through']
    travel = found[3]
    median = content.get('fr_median') is True
    tags = extra.get('main_tags', {})
    if not median and (content.get('fr_advance_distance') or (
            content.get('distances') and len(content['distances']) == len(content['names']))):
        sign = confirmation(frame, obj, pavements, q, travel, area, elev, chunks, found)
        return ([sign] if sign else []), []
    if frhighwaysigns.departmental(content) and not content.get('distances'):
        opposite = opposing_carriageway(pavements, found) if expressway else opposing_trunk(pavements, found)
        if opposite is not None:
            content = dict(content, fr_d62a=True)
            obj = dict(obj, through=dict(extra, label=content))
            sign = confirmation(frame, obj, pavements, q, travel, area, elev, chunks, found,
                                opposite if median else None)
            return ([sign] if sign else []), []
    if median:
        return [], []
    lanes = frhighwaysigns.lane_count(pavements, q, travel, extra['main_ids'], tags, candidate=found)
    if expressway:
        content = dict(content, fr_expressway=True)
    boards = frhighwaysigns.planned_panels(content, None, lanes, '', 1)
    if not boards:
        return [], []
    if expressway:
        for panel in boards:
            panel['fr_expressway'] = True
    assembly = throughsigns._assembly(frame, obj, pavements, q, travel, area, elev, chunks,
                                      None, branch_panels=boards, match=found, check_span=check_span)
    return [], [assembly] if assembly else []


def surface_z(match):
    line, segment, t = match[3:6]
    return (line[segment, 2]*(1.-t)+line[segment+1, 2]*t) if line.shape[1] >= 3 else 0.


def opposing_carriageway(pavements, found):
    """The nearest distinct opposing carriageway of the same class at the station."""
    import exitsigns
    _, fid, near, travel, width = found
    cls = near[2].cls
    point = near[6]
    right = np.array([travel[1], -travel[0]])
    matches = []
    for i in exitsigns._near_rows(pavements, point, 36.):
        row = pavements[i]
        other_id, spec, _, other_width = row
        if other_id == fid or spec.cls != cls or not spec.oneway or spec.link or not spec.dir:
            continue
        other = exitsigns._nearest(point, [row])
        if other is None or float(dnp.matmul(other[7], travel))*spec.dir > -.88:
            continue
        offset = other[6]-point
        separation = -float(dnp.matmul(offset, right))
        if ((width+other_width)*.35 <= separation <= 36.
                and abs(float(dnp.matmul(offset, travel))) < 8. and abs(surface_z(near)-surface_z(other)) < 2.):
            matches.append((separation, other_id, other, other_width))
    return min(matches, default=None, key=lambda match: (match[0], match[1]))


def opposing_trunk(pavements, found):
    if found is not None and found[2][2].cls == 'trunk':
        return opposing_carriageway(pavements, found)


def divided_expressway(pavements, found, *, mapped=False):
    """Keep full gantries on divided approaches and off roads with sidewalks."""
    opposite = opposing_carriageway(pavements, found)
    if opposite is None:
        return False
    main, other = found[2][2], opposite[2][2]
    # Speed helps identify an expressway from the trunk class alone. An
    # explicitly mapped expressway can slow near a split.
    return (found[4] >= 7. and opposite[3] >= 7. and not (main.sides or other.sides)
            and (mapped or all(spec.kmh is None or spec.kmh >= 70. for spec in (main, other))))


def lane_edge(match, width, right):
    import signroads
    line, k, t = match[3:6]
    cross = signroads.cross(line)
    return abs(dnp.matmul(cross[k]*(1.-t)+cross[k+1]*t, right))*width/2.


def median_position(frame, pavements, near, opposite, width, right, panel_width, elev, chunks):
    import exitsigns
    separation, _, other, other_width = opposite
    edge = -lane_edge(near, width, right)
    other_edge = lane_edge(other, other_width, right)-separation
    if edge-other_edge < 1.10:
        return None
    centre = near[6]+right*(edge+other_edge)/2
    outlines = frsignsurface.outlines(pavements, centre)
    radius = panel_width/2+.5
    if not exitsigns._clear(centre, .55, outlines) or exitsigns._on_deck(centre, chunks, radius):
        return None
    surface = None
    for i in exitsigns._near_rows(pavements, centre, radius):
        if exitsigns._clear(centre, radius, [outlines[i]]):
            continue
        match = exitsigns._nearest(centre, [pavements[i]])
        if match is None:
            return None
        z = max(surface_z(match), exitsigns._ground_z(frame, elev, match[6]))
        surface = z if surface is None else max(surface, z)
    return centre, None if surface is None else surface+6.


def confirmation(frame, obj, pavements, q, travel, area, elev, chunks, found=None, opposite=None):
    import exitsigns
    import frhighwaysigns
    extra = obj['through']
    if found is None:
        found = throughsigns._candidate(pavements, q, travel, extra['main_ids'],
                                        exact=extra.get('fr_bundled', False))
    if found is None:
        return None
    _, _, near, travel, width = found
    at = near[6]
    plan = frhighwaysigns.compose(extra['label'], roadside=True, confirmation=True)
    if plan is None:
        return None
    right = np.array([travel[1], -travel[0]])
    if getattr(near[2], 'deck', False):
        import frsigndecks

        support = frsigndecks.supports(found, chunks, plan['height'], side=1)
        if support is None or opposite is not None:
            return None
        offsets, bases, z, bottom = support
        centre = at + right * offsets[0]
        if not (area[0] <= centre[0] < area[2] and area[1] <= centre[1] < area[3]):
            return None
        return dict(id=obj['id'], kind='confirmation', label=extra['label'], style='exit',
                    centre=[*map(float, centre), z], travel=travel.tolist(), road_point=at.tolist(), side=1,
                    bottom=bottom, width=plan['width'], height=plan['height'], bases=bases, post_offsets=[0.],
                    state='', distance='', advance_m=0., fr_deck=True)
    if exitsigns._on_deck(q, chunks, 3.):
        return None
    minimum_bottom = None
    fake = dict(obj, exit=dict(label={'ref': '', **extra['label']}))
    if opposite is not None:
        position = median_position(frame, pavements, near, opposite, width, right, plan['width'], elev, chunks)
        if position is None:
            return None
        centre, minimum_bottom = position
        centres = (centre,)
    else:
        edge = lane_edge(near, width, right)
        centres = (at+right*(edge+verge+plan['width']/2) for verge in (2., 1.35, .8, 3., 4., 5.5, 7., 9., 11., 13.))
    side = -1 if opposite is not None else 1
    outlines = frsignsurface.outlines(pavements, at)
    for centre in centres:
        if opposite is None and (not exitsigns._clear(centre, plan['width']/2+.5, outlines)
                                 or exitsigns._on_deck(centre, chunks, plan['width']/2+1.)):
            continue
        if not (area[0] <= centre[0] < area[2] and area[1] <= centre[1] < area[3]):
            return None
        sign = exitsigns._make_sign(fake, 'confirmation', centre, travel, np.r_[at, 0.], frame, elev,
                                    side, plan['width'], plan['height'], ground_clearance=.45, french_shoulder=True)
        if sign is not None:
            if minimum_bottom is not None:
                sign['bottom'] = max(sign['bottom'], minimum_bottom)
            return sign
    return None

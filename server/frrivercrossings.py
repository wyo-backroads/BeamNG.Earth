"""Locate named rivers crossed by mapped road bridges and their actual approaches."""

import numpy as np

import dnp
import exitsigns
import furniture
import mapcells
import signplacement


VERSION = 'fr-river-crossings-1'
CLASSES = frozenset(('motorway', 'trunk', 'primary', 'secondary'))
LEADS = (86., 58., 34., 18.)
MOUTH_REACH = 242.


def _waters(features):
    from genground import _attr, _tags

    if features is None:
        return ()
    rows = features.__dict__.get('_fr_named_rivers')
    if rows is not None:
        return rows
    rows = []
    for i in np.flatnonzero(np.asarray(features.kind) == 2):
        tags = _tags(features, i)
        names = features.attrs.get('name')
        name = tags.get('name') or (names[i] if names is not None and isinstance(names[i], str) else '')
        if (not name or str(tags.get('intermittent', '')).lower() == 'yes'
                or str(tags.get('location', '')).lower() == 'underground'
                or str(tags.get('tunnel', '')).lower() not in ('', 'no', 'false', '0')):
            continue
        types = ((tags['waterway'],) if tags.get('waterway') else
                 (_attr(features, 'class', i), _attr(features, 'subtype', i)))
        if 'river' not in types:
            continue
        for part in features.parts(i):
            for line in part:
                if len(line) >= 2:
                    rows.append((str(features.ids[i]), str(name), line))
    features.__dict__['_fr_named_rivers'] = rows
    return rows


def _crossing(deck, river):
    """A transverse line intersection, never a merely parallel river-bank road."""
    if np.any(deck.max(0) < river.min(0)) or np.any(river.max(0) < deck.min(0)):
        return None
    a, b = deck[:-1], river[:-1]
    d, e = np.diff(deck, axis=0), np.diff(river, axis=0)
    offset = b[None, :] - a[:, None]
    cross = signplacement.cross
    den = cross(d[:, None], e)
    mins = .34 * dnp.norm(d, axis=1)[:, None] * dnp.norm(e, axis=1)[None, :]
    valid = (abs(den) > mins) & (abs(den) > 1.e-8)
    divisor = np.where(valid, den, 1.)
    u, v = cross(offset, e) / divisor, cross(offset, d[:, None]) / divisor
    hits = np.argwhere(valid & (u >= 0.) & (u <= 1.) & (v >= 0.) & (v <= 1.))
    if len(hits):
        i, j = hits[0]
        return a[i] + u[i, j] * d[i]
    return None


def _approach(frame, context, mouth, heading, cls, bridge_id, left_hand):
    lat, lon, _ = frame.enu_to_geodetic(*mouth, 0.)
    rows = context.pavements(frame, [(lon, lat)], left_hand)
    matches = []
    for i in exitsigns._near_rows(rows, mouth, 5.):
        fid, spec, line, _ = rows[i]
        if spec.link or spec.kind not in ('paved', 'cobble') or spec.cls != cls or len(line) < 2:
            continue
        for sense in (1, -1):
            if spec.oneway and spec.dir != sense:
                continue
            path = line[::sense]
            gap = dnp.norm(path[-1, :2] - mouth)
            length = float(furniture._arclen(path)[-1])
            if gap > 4. or length < LEADS[-1] + 8.:
                continue
            (p,), _ = furniture._at(path, np.array([length - 8.]))
            direction = path[-1, :2] - p[:2]
            if dnp.dot(direction, heading) < .88 * dnp.norm(direction):
                continue
            lead = next(v for v in LEADS if length >= v + 8.)
            (at,), (travel,) = furniture._at(path, np.array([length - lead]))
            if dnp.dot(travel, heading) < .77:
                continue
            matches.append((fid != bridge_id, float(gap), str(fid), at[:2], travel))
    if not matches:
        return None
    matches.sort(key=lambda row: row[:3])
    best = matches[0]
    if best[0] and any(alt[0] and alt[2] != best[2] and abs(alt[1] - best[1]) < 1.2 for alt in matches[1:]):
        return None
    return best[2:]


def records(frame, box, context, chunks, md, left_hand=False):
    if not hasattr(md, 'cell'):
        return []
    x0, y0, x1, y1 = box
    lo, hi = np.array([x0, y0]) - MOUTH_REACH, np.array([x1, y1]) + MOUTH_REACH
    water_cells = {}
    seen, result = set(), []
    for deck in chunks:
        spec = deck.get('bridge_road')
        if (spec is None or spec.link or spec.kind not in ('paved', 'cobble')
                or spec.cls not in CLASSES or spec.width < 6.):
            continue
        bridge_id = str(deck['bridge_id'])
        line = np.asarray(deck['n'])[:, :2]
        if len(line) < 2 or dnp.norm(line[0]-line[-1]) < (15. if spec.cls in ('motorway', 'trunk') else 28.):
            continue
        ends = []
        for sense in (1, -1):
            directed = line[::sense]
            if ((not spec.oneway or spec.dir == sense) and np.all(directed[0] >= lo)
                    and np.all(directed[0] <= hi)):
                ends.append((sense, directed))
        if not ends:
            continue
        lat, lon, _ = frame.enu_to_geodetic(*line.T, 0.)
        try:
            keys = mapcells.cells_for_bbox(float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max()),
                                          max_cells=12)
        except ValueError:
            continue
        rivers = []
        for key in keys:
            if key not in water_cells:
                features = md.cell(key, layers=('water',), kind='demand').layers.get('water')
                water_cells[key] = [(fid, name, exitsigns._xy(frame, coords))
                                    for fid, name, coords in _waters(features)]
            rivers.extend(water_cells[key])
        for sense, directed in ends:
            crossings = [(fid, name, q) for fid, name, water in rivers
                         if (q := _crossing(directed, water)) is not None]
            if not crossings:
                continue
            mouth = directed[0]
            direction = directed[1] - mouth
            heading = direction / max(float(dnp.norm(direction)), 1.e-8)
            match = _approach(frame, context, mouth, heading, spec.cls, bridge_id, left_hand)
            if match is None:
                continue
            fid, at, travel = match
            for river, name, cross in sorted(crossings, key=lambda r: float(dnp.norm(r[2] - mouth))):
                ident = f'river-crossing/{bridge_id}/{sense}/{river}'
                if ident in seen:
                    continue
                seen.add(ident)
                lat, lon, _ = frame.enu_to_geodetic(*at, 0.)
                water_lat, water_lon, _ = frame.enu_to_geodetic(*cross, 0.)
                result.append(dict(id=ident, kind='river', name=name, point=[float(lon), float(lat)],
                                   travel=travel.tolist(), road_fid=fid, inferred=True, inference_priority=-1,
                                   feature_point=[float(water_lon), float(water_lat)],
                                   source=[{'feature': bridge_id}, {'feature': river}]))
                break
    return result

"""Mapped French SOS phones and separately labelled refuge estimates, bundled offline."""
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import dmath
import dnp

DATA=Path(__file__).with_name('data')/'fr_sos_phones.json.gz'
BAYS=DATA.with_name('fr_sos_bays.json')
ROAD_REACH_M = 22.


@lru_cache(maxsize=1)
def signature():
    digest = hashlib.sha256(b'fr-sos-phones-v3')
    digest.update(DATA.read_bytes())
    digest.update(BAYS.read_bytes())
    digest.update(bytes([bool(_bays())]))
    return digest.hexdigest()


@lru_cache(maxsize=1)
def bundled():
    doc=json.loads(gzip.decompress(DATA.read_bytes()))
    grid={}
    for row in doc['phones']:
        grid.setdefault((int(np.floor(row['lon']*10)),int(np.floor(row['lat']*10))),[]).append(row)
    return doc,grid


def nearby(frame,box,pad=20.):
    x0,y0,x1,y1=box
    lat,lon,_=frame.enu_to_geodetic(np.array([x0-pad,x1+pad,x0-pad,x1+pad]),np.array([y0-pad,y0-pad,y1+pad,y1+pad]),0.)
    _,grid=bundled();out=[]
    for x in range(int(np.floor(min(lon)*10)),int(np.floor(max(lon)*10))+1):
        for y in range(int(np.floor(min(lat)*10)),int(np.floor(max(lat)*10))+1):
            for row in grid.get((x,y),()):
                if not road_operator(row):
                    continue
                if min(lon)<=row['lon']<=max(lon) and min(lat)<=row['lat']<=max(lat):
                    p=np.array(frame.geodetic_to_enu(row['lat'],row['lon'],0.),float)
                    out.append(dict(row,point=p))
    return out


def road_operator(phone):
    return not str(phone.get('operator', '')).upper().replace('.', '').startswith('SNCF')


def _highway(spec):
    return spec.cls in ('motorway', 'trunk') and spec.kind == 'paved' and not spec.link


def _road_search(roads):
    """Centreline bounds expanded by the exact projection and clearance limits."""
    memo = getattr(roads, 'plans', {})
    if (result := memo.get('frsos_road_search')) is not None:
        return result
    highways, lines, low, high, clearance = [], [], [], [], []
    for row in roads:
        _, spec, line, *_ = row
        if len(line) < 2:
            continue
        xy = np.asarray(line)[:, :2]
        if _highway(spec):
            highways.append(len(lines))
        lines.append(row)
        low.append(xy.min(0))
        high.append(xy.max(0))
        clearance.append(spec.width / 2. + .5)
    highway_rows = np.asarray(highways, dtype=np.intp)
    lo, hi = (np.array(bounds).reshape(-1, 2) for bounds in (low, high))
    margin = np.asarray(clearance)[:, None]
    # Include the boundary in the broad phase, and keep its exact test below.
    fuzz = 1e-9
    return memo.setdefault('frsos_road_search', (lines, highway_rows,
        lo[highway_rows] - (ROAD_REACH_M + fuzz), hi[highway_rows] + (ROAD_REACH_M + fuzz),
        lo - (margin + fuzz), hi + (margin + fuzz)))


def _near_line_bounds(p, lo, hi):
    return np.flatnonzero(~np.any((p[:2] < lo) | (p[:2] > hi), axis=1))


@lru_cache(maxsize=1)
def _bays():
    doc = json.loads(BAYS.read_bytes())
    # A new phone survey must never compete with inferences from an older one.
    if any(hashlib.sha256(DATA.with_name(name).read_bytes()).hexdigest() != expected
           for name, expected in doc['source'].items()):
        return ()
    return tuple(doc['inferred'])


def _refuges(frame, box, pad):
    from geotiles import box_owns

    area = np.asarray(box) + pad * np.array([-1., -1., 1., 1.])
    for bay in _bays():
        lon, lat = bay['anchor']
        if abs(lat-frame.lat0) > 1.:
            continue
        point = np.array(frame.geodetic_to_enu(lat, lon, 0.), float)
        if box_owns(area, *point[:2]):
            yield dict(bay, lat=lat, lon=lon, point=point)


def on_highways(frame, roads, box, pad=25., *, phones=None, way_ids=None):
    """Resolve the closest mainline first. Never rescue a median phone on the far carriageway."""
    from furniture import _seg_dist_min
    import countrybounds

    if phones is None:
        if not any(len(line) > 1 and _highway(spec) for _, spec, line, *_ in roads):
            return []
        phones = [*nearby(frame, box, pad), *_refuges(frame, box, pad)]
    if not phones:
        return []
    lines, highways, highway_lo, highway_hi, lo, hi = _road_search(roads)
    out = []
    for phone in sorted(phones, key=lambda r: (r.get('inferred', False), str(r['id']))):
        if (countrybounds.bundled().at(phone['lat'], phone['lon']) != 'FR'
                or not road_operator(phone)):
            continue
        source = phone['point']
        best = None
        for i in highways[_near_line_bounds(source, highway_lo, highway_hi)]:
            fid, sp, line, *_ = lines[i]
            line = np.asarray(line, float)
            d = np.diff(line, axis=0)
            l2 = (d[:, :2] * d[:, :2]).sum(1)
            u = np.clip(((source[:2]-line[:-1, :2])*d[:, :2]).sum(1)/np.maximum(l2, 1e-9), 0, 1)
            q = line[:-1] + u[:, None]*d
            ds = dnp.norm(q[:, :2]-source[:2], axis=1)
            k = int(ds.argmin())
            if ds[k] > ROAD_REACH_M or l2[k] < 1e-9:
                continue
            key = (float(ds[k]), str(fid))
            if best is None or key < best[0]:
                best = (key, fid, sp, q[k], d[k, :2]/np.sqrt(l2[k]))
        if best is None:
            continue
        (distance, _), fid, sp, q, t = best
        half = sp.width/2
        right = np.array([t[1], -t[0]])
        if phone.get('inferred'):
            if ((way_ids is not None and way_ids.get(fid) not in phone['ways'])
                    or distance > 2.5 or sp.cls != 'motorway' or not sp.oneway or not sp.dir
                    or dnp.dot(phone['travel'], t * sp.dir) < .94
                    or any(not r.get('inferred') and dnp.norm(r['point'][:2]-source[:2]) < 60. for r in phones)):
                continue
            n, distance = right * sp.dir, half + .8
        else:
            n = (source[:2] - q[:2])/max(distance, 1e-9)
            side = dnp.dot(n, right)
            if (distance < half - 1. or abs(side) < .96
                    or (sp.oneway and sp.dir and side * sp.dir < 0.)):
                continue
            if distance < half + .5:
                distance = half + .75
        p = q.copy()
        p[:2] += n * distance
        blockers = (lines[i] for i in _near_line_bounds(p, lo, hi))
        if any(_seg_dist_min(p[:2], np.asarray(line)[:, :2]) < spec.width/2+.5
               for _, spec, line, *_ in blockers):
            continue
        if any(r['id'] == phone['id'] or dnp.norm(r['point'][:2]-p[:2]) < 2. for r in out):
            continue
        out.append(dict(phone, point=p, roadpoint=q, travel=t, normal=n, road_id=fid,
                        source_point=source, half=half, direction=sp.dir if sp.oneway else 0))
    return out


def supported(frame, xy, elev, ground, cover_fn):
    """Sample the rendered terrain where available. Never fetch cover in the roadside pass."""
    lat, lon, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.)
    if cover_fn is not None:
        cover, _ = cover_fn(lat, lon, fetch=False)
        if np.isin(cover, (80, 90)).any():
            return None
    if ground is None:
        z = frame.geodetic_to_enu(lat, lon, elev(lat, lon))[2]
    else:
        z = ground(xy[:, 0], xy[:, 1])
    z = np.broadcast_to(np.asarray(z, float), lat.shape)
    if not np.isfinite(z).all() or np.ptp(z[:-1]) > .30 or abs(z[0]-z[-1]) > .90:
        return None
    return float(z[0])


def forest_props(frame, roads, box, elev, ground=None, decks=(), *, mounted=(), bands=None,
                 guardrails=(), obstacles=None, cover_fn=None, pavement_rings=(), way_ids=None, accepted=None):
    """A reachable road-side site or no phone. Never open a protective rail."""
    from dem import DemUnavailable
    from geotiles import box_owns
    from frlocaldirections import barrier_context
    import signplacement
    import revisit

    phones = [r for r in on_highways(frame, roads, box, pad=6., way_ids=way_ids)
              if r['id'] not in mounted and box_owns(box, *r['source_point'][:2])]
    if not phones:
        return []
    rails = barrier_context(guardrails)
    pavement = signplacement.pavement([(sp.width/2, line) for _, sp, line, *_ in roads], pavement_rings)
    bridges = signplacement.pavement([(half, line) for line, half in decks])
    posts = []
    for phone in phones:
        p = phone['point'].copy()
        n, t, q = phone['normal'], phone['travel'], phone['roadpoint'][:2]
        edge = q + n*phone['half']
        if not rails.visible(q, p[:2], .20):
            # Fit on the near verge only; a large translation would change the mapped site.
            fit = edge + .40*n
            if dnp.norm(fit - p[:2]) > 6. or not rails.visible(q, fit, .20):
                continue
            p[:2] = fit
        if (not box_owns(box, *p[:2]) or not pavement.clear(p[:2], .30) or not bridges.clear(p[:2], .65)
                or (bands is not None and bands.intersects(p[:2], .51))
                or (obstacles is not None and not obstacles.clear(p[:2], .30))):
            continue
        footprint = np.array([p[:2], p[:2]+.35*t, p[:2]-.35*t, p[:2]+.25*n, p[:2]-.25*n, edge])
        try:
            z = supported(frame, footprint, elev, ground, cover_fn)
        except DemUnavailable:
            revisit.fault(here=True)
            continue
        if z is None:
            continue
        p[2] = z
        yaw = math.degrees(dmath.atan2(-n[0], n[1]))
        row = ['fr_sos_phone', *map(float, p), yaw, 1., 1.825, 0.]
        posts.append(row)
        if accepted is not None:
            accepted.append(dict(phone, point=p, post=row))
    return posts

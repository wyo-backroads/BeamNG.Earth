"""Surveyed French SOS phones, bundled offline; never a network call in a tile."""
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
ROAD_REACH_M = 22.


@lru_cache(maxsize=1)
def signature():
    digest = hashlib.sha256(b'fr-sos-phones-v2')
    digest.update(DATA.read_bytes())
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
                if min(lon)<=row['lon']<=max(lon) and min(lat)<=row['lat']<=max(lat):
                    p=np.array(frame.geodetic_to_enu(row['lat'],row['lon'],0.),float)
                    out.append(dict(row,point=p))
    return out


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


def on_highways(frame,roads,box,pad=25.,*,phones=None):
    """Surveyed phones outside ground carriageways, with an unambiguous road side.

    A town-sign nearest-road helper deliberately excludes motorways, so phones
    use their own projection. Access geometry and visible phones share this
    selection; an unsupported phone cannot cut a hole in a barrier elsewhere.
    """
    from furniture import _seg_dist_min
    import countrybounds
    if phones is None:
        if not any(len(line) > 1 and _highway(spec) for _, spec, line, *_ in roads):
            return []
        phones = nearby(frame, box, pad)
    if not phones:
        return []
    lines, highways, highway_lo, highway_hi, lo, hi = _road_search(roads)
    if not len(highways):
        return []
    out=[]
    for phone in phones:
        if countrybounds.bundled().at(phone['lat'],phone['lon'])!='FR':continue
        p=phone['point'].copy();best=None
        for i in highways[_near_line_bounds(p, highway_lo, highway_hi)]:
            fid,sp,line,*_ = lines[i]
            line=np.asarray(line,float);d=np.diff(line,axis=0);l2=(d[:,:2] * d[:,:2]).sum(1)
            u=np.clip(((p[:2]-line[:-1,:2])*d[:,:2]).sum(1)/np.maximum(l2,1e-9),0,1)
            q=line[:-1]+u[:,None]*d;ds=dnp.norm(q[:,:2]-p[:2],axis=1);k=int(ds.argmin())
            if ds[k]>ROAD_REACH_M or ds[k]<sp.width/2+.5 or l2[k]<1e-9:continue
            key=(float(ds[k]),str(fid))
            if best is None or key<best[0]:best=(key,fid,q[k],d[k,:2]/np.sqrt(l2[k]))
        if best is None:continue
        _,fid,q,t=best
        blockers = (lines[i] for i in _near_line_bounds(p, lo, hi))
        if any(_seg_dist_min(p[:2], np.asarray(line)[:, :2]) < sp.width/2+.5
               for _, sp, line, *_ in blockers):continue
        p[2]=q[2];n=p[:2]-q[:2];n/=max(dnp.norm(n),1e-9)
        out.append(dict(phone,point=p,roadpoint=q,travel=t,normal=n,road_id=fid))
    return out


def forest_props(frame, roads, box, elev, ground=None, decks=(), *, mounted=(), bands=None):
    """Emit each mapped SOS phone in its owning physical road tile."""
    from dem import DemUnavailable
    from furniture import _seg_dist_min
    from geotiles import box_owns
    import revisit

    posts = []
    for phone in on_highways(frame, roads, box, pad=1.):
        if phone['id'] in mounted:
            continue
        p = phone['point'].copy()
        if not box_owns(box, *p[:2]) or (bands is not None and bands.intersects(p[:2], .51)):
            continue
        if any(_seg_dist_min(p[:2], np.asarray(line)[:, :2]) < half + .65 for line, half in decks):
            continue
        try:
            if ground is None:
                alt = np.asarray(elev(np.array([phone['lat']]), np.array([phone['lon']]))).item()
                p[2] = frame.geodetic_to_enu(phone['lat'], phone['lon'], alt)[2]
            else:
                p[2] = np.asarray(ground(np.array([p[0]]), np.array([p[1]]))).item()
        except DemUnavailable:
            revisit.fault(here=True)
            continue
        if not np.isfinite(p[2]):
            continue
        # The orange phone faces the user's road through the local -Y face.
        travel = phone['normal']
        yaw = math.degrees(dmath.atan2(-travel[0], travel[1]))
        posts.append(['fr_sos_phone', *map(float, p), yaw, 1., 1.825, 0.])
    return posts

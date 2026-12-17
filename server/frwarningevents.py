"""French warning policy over directed, rendered road profiles.

These are inferred warnings, not observations of physical signs. The native
planner joins only unbranched continuations and measures grade, curvature,
and the lengths of lane runs. It receives the road paint's verified lane
counts and taper start, never a width-based guess at a missing lane count.
"""
from dataclasses import dataclass

import numpy as np

import dnp
import fast
import franceroads as fr
import lanesections
import mapgeom
import railtags
import roadlanes
import roads
from signpanels import Event

VERSION = 'fr-directed-warnings-2'
MAIN = ('motorway', 'trunk', 'primary', 'secondary', 'tertiary')
# Collect complete polylines crossing the view halo. Only existing map
# sources are needed. No extra grade samples outside the local neighbourhood.
HALO = 900.
PANEL_MARGIN = 56.
DEFAULT_KMH = {'motorway': 130., 'trunk': 100., 'primary': 80., 'secondary': 80., 'tertiary': 70.}


@dataclass(frozen=True, eq=False)
class Segment:
    fid: str
    spec: object
    line: np.ndarray
    sense: int
    road: int
    speed: float
    lanes: int = 0
    side: int = 0
    taper: float = 0.
    deck: bool = False
    speed_extension: float = 0.


def _family(sp):
    """A zero row is a branch constraint only. It cannot start a warning."""
    if (sp is None or not getattr(sp, 'france', False) or sp.cls not in MAIN
            or sp.kind != 'paved' or sp.link or (sp.oneway and not sp.dir)):
        return 0
    if sp.oneway and sp.cls == 'motorway':
        return 3
    if sp.urban or (sp.kmh is not None and sp.kmh < 60.):
        return 0
    if sp.oneway and (sp.median or getattr(sp, 'express', False)):
        return 2
    return 1


def _near(box, p, margin):
    return (box[0]-margin <= p[0] <= box[2]+margin and box[1]-margin <= p[1] <= box[3]+margin)


def _counts(f, i, sp):
    """Return paint count and ending side from the same source as the renderer.

    Explicit outer merge arrows and placement take precedence. A through
    exit arrow, a turn lane, bus lane, uncertain reference or contradictory
    evidence prevents treating a source split as a reduction.
    """
    drive, n = fr.paint_layout(sp)
    if not sp.lanes or n != sp.lanes or not 1 <= n <= 6 or drive < 2.55*n:
        return 0, 0
    evidence = set()
    # A native split overwrites the source count and current tag but
    # preserves the pre-split lane_count column. Never mix the two scopes.
    profile = lanesections.profile(f, i) or {}
    keys = ('osm_lanes', railtags.lane_attr('lanes'))
    for key in (keys if profile else ('lane_count', *keys)):
        col = f.attrs.get(key)
        if col is not None and (count := roadlanes.count(col[i])) is not None:
            evidence.add(count)
    sides = set()
    if profile.get('extra'):
        sides.add(1 if profile['shift']*sp.dir > 0 else -1)
    if getattr(sp, 'outside_lane', False) and n > 2:
        sides.add(-1)
    turns = 'turn:lanes:forward' if sp.dir > 0 else 'turn:lanes:backward'
    for _, _, _, tags in roads.lane_tag_parts(f, i):
        tags = tags or {}
        if any(tags.get(k) for k in ('bus:lanes','psv:lanes','hov:lanes','busway')):
            return 0, 0
        if tags.get('lanes'):
            evidence.add(roadlanes.count(tags['lanes']))
        arrows = tags.get(turns) or tags.get('turn:lanes')
        if not arrows:
            continue
        fields = str(arrows).lower().split('|')
        if len(fields) != n:
            return 0, 0
        for k, item in enumerate(fields):
            for arrow in item.split(';'):
                if arrow in ('through', '', 'none'):
                    continue
                if k == 0 and arrow == 'merge_to_right':
                    sides.add(1)
                elif k == n-1 and arrow == 'merge_to_left':
                    sides.add(-1)
                else:
                    return 0, 0
    if evidence != {n} or len(sides) > 1:
        return 0, 0
    # On an otherwise symmetric contraction use the French through-right
    # convention. This applies only after an actual taper and two sustained
    # mapped counts have been confirmed, and never at a branch or on a ramp.
    return int(n), next(iter(sides), 1)


def _taper(frame, fid, sp, line, source, joins, urban, widths):
    """Return the physical reach and the additional easing caused by the speed profile."""
    f, i = source[:2]
    end = -1 if sp.dir > 0 else 0
    profile = lanesections.profile(f, i)
    if profile and profile.get('extra'):
        return float(profile['reach'][end]), 0.
    target = joins.get((fid, end == 0, tuple(line[end,:2])))
    candidates = roads.road_tapers(f, urban, widths)[i] or ()
    for lo, la, width, reach, *along in candidates:
        x,y,_ = frame.geodetic_to_enu(la, lo, 0.)
        if (width < sp.width - .1 and reach > 0
                and dnp.norm(line[end,:2] - [x,y]) < 3.):
            # A long quintic blend moves the paint upstream without
            # changing where the mapped lane count changes. Keep the
            # previous sustained-count test on the width-based joint.
            extension = 0.
            if along and roads.SPEED_TAPERS:
                nominal = min(roads.TAPER_M[1], max(roads.TAPER_M[0],
                              2 * (sp.width - width) * roads.TAPER_M_PER_M))
                extension = max(0., reach - nominal)
            return float(reach), float(extension)
    if target is None:
        return 0., 0.
    delta = sp.width - 2*fr.edge_inset(sp) - target
    if delta <= .1:
        return 0., 0.
    return min(roads.TAPER_SHARE * fr.stations(line)[-1],
               max(roads.TAPER_M[0], 2*delta*roads.TAPER_M_PER_M)), 0.


def _sources(frame, box, cells, urban, widths, context, chunks, route_roads, tile):
    """Gather each intact feature once, preferring the actual draw rows."""
    layers = list(cells)
    if (route_roads is not None and tile is not None
            and any(_family(r[1]) >= 2 and len(r[2]) and
                    (_near(box, r[2][0], HALO) or _near(box, r[2][-1], HALO))
                    for r in (*context,*chunks))):
        # Only the existing French direction-sign road reader may extend the
        # raw neighbourhood. Do not ask for terrain or other map layers.
        layers.extend(route_roads(roads.cells_of_tile(frame, *tile, 600.)) or ())
    layers = [f for f in layers if f is not None and len(f)]
    replaced = lanesections.replaced_roads(layers) if lanesections.ON else set()
    sources = {}
    bridges = {}
    for f in layers:
        bounds = f.boxes(frame)
        hit = ((bounds[:,2] >= box[0]-HALO) & (bounds[:,0] <= box[2]+HALO)
               & (bounds[:,3] >= box[1]-HALO) & (bounds[:,1] <= box[3]+HALO))
        if f.attrs.get('class') is not None:
            hit &= np.isin(f.attrs['class'], MAIN)
        if not hit.any():
            continue
        ground = roads.road_specs(f, urban, widths)
        decks = roads.bridge_specs(f)
        bridges[id(f)] = decks
        for i in np.flatnonzero(hit):
            fid = str(f.ids[i])
            sp = ground[i] or decks[i]
            # Deck specs, unlike road specs, do not carry the country
            # adjustment. Apply the same whole-way gate as bridge paint.
            if not ground[i] and sp and not sp.france and fr.french_feature(f, i):
                sp = sp._replace(france=True)
            if (not sp or fid in replaced or not sp.france or sp.kind != 'paved'
                    or sp.cls not in MAIN or roads.is_ring(f, i)):
                continue
            if fid not in sources or (f.clipped is not None and not f.clipped[i]
                                      and sources[fid][0].clipped is not None
                                      and sources[fid][0].clipped[sources[fid][1]]):
                sources[fid] = f, i, sp
    drawn = {}
    for fid, sp, line, _ in context:
        if sp.france and sp.kind == 'paved' and sp.cls in MAIN and fid not in replaced:
            drawn.setdefault(fid, []).append((sp, np.asarray(line, float), False))
    spans = {}
    for fid, sp, xy, z, _ in chunks:
        if not sp.france and fid in sources:
            sp = sp._replace(france=True)
        if sp.france and sp.kind == 'paved' and sp.cls in MAIN and fid not in replaced:
            spans.setdefault(fid, []).append((sp, np.column_stack((xy,z)), True))
    layout = roads.placement_context(layers, urban, widths, False)
    rows = []
    for fid in sorted(set(sources) | set(drawn) | set(spans)):
        rows.extend((fid,*row) for row in drawn.get(fid, ()))
        rows.extend((fid,*row) for row in spans.get(fid, ()))
        if fid not in sources:
            continue
        f, i, sp = sources[fid]
        for deck, read in ((False, roads.ground_parts), (True, roads.bridge_parts)):
            if fid in (spans if deck else drawn):
                continue
            spec = bridges[id(f)][i] if deck else sp
            if spec is None:
                continue
            if deck and not spec.france:
                spec = spec._replace(france=True)
            for ring in read(f, i):
                if len(ring)<2:
                    continue
                ring = layout.ring(frame, f, i, ring, spec, fid)
                e,n = mapgeom.enu_xy(f,frame,ring)
                # A bridge may join the lane geometry. Never use terrain
                # underneath it as the height of an unsolved deck.
                rows.append((fid, spec, np.c_[e,n,np.full(len(e),np.nan)], deck))
    return rows, sources


def _segments(frame, box, rows, sources, elev, urban, widths, merge_layouts=()):
    joins = {}
    through = [(fid,sp,p,0.) for fid,sp,p,_ in rows if len(p)>=2]
    # Honour the same connector exclusions used by the French paint pass.
    members = {fid for plan in merge_layouts if plan.get('french')
               for fid in plan['mains'] | {plan['ramp']}}
    placed = {fid for fid, (f,i,_) in sources.items() if (lanesections.profile(f,i) or {}).get('extra')}
    if any(_family(sp) >= 2 and sp.lanes and sp.lanes >= 2 for _,sp,_,_ in through):
        fr.continuations(through, joins, members | placed)
    work = []
    queries = []
    for fid, sp, p, deck in rows:
        if len(p)<2:
            continue
        p = p[np.r_[True,dnp.norm(np.diff(p[:,:2],axis=0),axis=1)>1e-5]]
        if len(p)<2:
            continue
        family = _family(sp)
        if not family and not sp.link:
            continue
        n = side = 0
        reach = extension = 0.
        if family >= 2 and fid in sources:
            n,side = _counts(*sources[fid][:2], sp)
            if n>=2:
                reach, extension = _taper(frame,fid,sp,p,sources[fid],joins,urban,widths)
                # A continued ramp lane may have its own physical width
                # transition, but does not disappear at this mainline joint.
                if reach > 0. and fid in members:
                    end = p[-1 if sp.dir>0 else 0,:2]
                    if any(fid in plan['mains'] and (plan.get('lane_continuation')
                           or dnp.norm(plan['source'][0,:2]-end) < reach+30.)
                           for plan in merge_layouts if plan.get('french')):
                        reach = extension = 0.
        if p.shape[1]==2:
            p=np.column_stack((p,np.full(len(p),np.nan)))
        if not deck and family and elev is not None:
            # Resample on the actual placed centreline. Keep all bends and
            # fill long chords. A batch call avoids one DEM query per road.
            ss = fr.stations(p)
            if ss[-1] > 25_000.:
                continue
            missing = not np.isfinite(p[:,2]).all()
            dense = np.diff(ss).max()<=25.
            if not dense:
                p,_ = fr.sample(p,np.unique(np.r_[ss,np.arange(20.,ss[-1],20.)]))
            use = ((p[:,0]>=box[0]-HALO)&(p[:,0]<=box[2]+HALO)
                   &(p[:,1]>=box[1]-HALO)&(p[:,1]<=box[3]+HALO))
            if not missing:
                if dense:
                    use[:] = False
                else:
                    # Existing draw-row vertices already have solved heights.
                    use &= ~np.isin(fr.stations(p).round(3),ss.round(3))
            if use.any():
                p = p.copy()
                queries.append((p, use))
        work.append((fid,sp,p,deck,family,n,side,reach,extension))
    if queries:
        xy = np.concatenate([p[use,:2] for p,use in queries])
        la,lo,_ = frame.enu_to_geodetic(xy[:,0],xy[:,1],0.)
        heights = frame.geodetic_to_enu(la,lo,np.asarray(elev(la,lo),float))[2]
        start = 0
        for p,use in queries:
            end = start+int(use.sum())
            p[use,2] = heights[start:end]
            start=end
    out = []
    for fid,sp,p,deck,family,n,side,reach,extension in work:
        speed = float(sp.kmh or DEFAULT_KMH[sp.cls])
        for sense in ((int(sp.dir),) if sp.oneway and sp.dir else (1,-1)):
            out.append(Segment(fid,sp,p[::sense],sense,family,speed,n,side,reach,deck,extension))
    return out


def _schedule(kind, start, length, fast_road):
    """Position C28 is fixed. M1 distances move with the pole. M2 never does."""
    if kind==3:
        if start>=180. and length>0.:
            yield 150., ('M2',length)
        return
    if kind==1:
        yield 0., None
    if fast_road:
        if start>=445.:
            yield 400., ('M1',400.)
        if start>=245.:
            yield 200., ('M1',200.)
        elif start>=150.:
            yield 100., ('M1',100.)
        if kind==2 and length>=1000. and start>=245.:
            yield 100., ('M2',length)
    elif start>=180.:
        yield 150., (('M2',length) if kind==2 and length>0. else ('M1',150.))
    elif start>=120.:
        yield 100., ('M1',100.)


def _plan(segments, box):
    """Translate confirmed native hazard profiles to common panel requests."""
    if not segments:
        return []
    stop = 0
    meta = []
    for row in segments:
        stop += len(row.line)
        meta.append((stop,row.road,row.lanes,row.side,float(row.taper - row.speed_extension),row.speed))
    profiles = fast._ef.road_warning_events(
        np.ascontiguousarray(np.concatenate([r.line for r in segments]),float), meta)
    events = {}
    for ids,hazards in profiles:
        chain = [segments[i] for i in ids]
        path = np.concatenate([r.line for r in chain])
        stations = fr.stations(path)
        stops = stations[np.cumsum([len(r.line) for r in chain])-1]
        path = path[np.r_[True,np.diff(stations)>1e-6]]
        if not np.isfinite(path).all():
            path = path[:,:2]
        for kind,start,length,arg,remaining in hazards:
            k = min(len(chain)-1,int(np.searchsorted(stops,start)))
            target = chain[k]
            value = ((abs(arg),remaining,'left' if arg>0 else 'right') if kind==1
                     else arg if kind==2 else None)
            code = 'C28' if kind==1 else 'A16' if kind==2 else 'A1D' if arg>0 else 'A1C'
            reason = {1:'painted-taper',2:'graded-centreline',3:'successive-bends'}[kind]
            # Only lane contractions have a taper. Rebase their fixed sign
            # and every advance plaque to the actual start of the paint.
            extension = target.speed_extension if kind == 1 else 0.
            if extension:
                if target.taper > fr.stations(target.line)[-1] + .5:
                    continue
                start -= extension
            local = round(start-(stops[k-1] if k else 0.))
            available = start
            if kind == 1:
                # Beyond a lane gain the driver would see a diagram for
                # lanes that do not yet exist, e.g. upstream of a toll fan.
                # A plain source split with unchanged counts is transparent.
                first = k
                while first and chain[first-1].lanes == target.lanes:
                    first -= 1
                if first:
                    available -= stops[first-1]
            for approach,plate in _schedule(kind,available + extension,length,target.speed>=100.):
                # Keep the entire pole search downstream of a lane gain.
                # If a former 200 m warning no longer fits, allow 100 m.
                if approach and available < approach + 16.:
                    if kind != 1 or approach != 200. or available < 116.:
                        continue
                    approach, plate = 100., ('M1',100.)
                at = start-approach
                row = chain[min(len(chain)-1,int(np.searchsorted(stops,at)))]
                if row.deck and not np.isfinite(row.line).all():
                    continue
                pos,_ = fr.at(path,at)
                if not _near(box,pos,PANEL_MARGIN):
                    continue
                key = f'{code}:{target.fid}:{target.sense}:{local}:{int(approach)}'
                events[key] = Event(key,code,path,float(at),float(row.spec.width),
                                    f'inferred:{reason}:{target.fid}',value=value,plate=plate,
                                    fast=row.road==3 or row.speed>=100.,shift=16. if approach else 0.)
    return [events[key] for key in sorted(events)]


def plans(frame, cells, box, elev, chunks=(), urban=None, widths=None, context=None, *,
          route_roads=None, tile=None, merge_layouts=()):
    """Plan locally owned sign candidates plus a small placement/deduplication halo."""
    if not fr.ON:
        return []
    context = () if context is None else context
    if context and not chunks and not any(_family(row[1]) for row in context):
        return []
    rows,sources = _sources(frame,box,cells,urban,widths,context,chunks,route_roads,tile)
    return _plan(_segments(frame,box,rows,sources,elev,urban,widths,merge_layouts),box)

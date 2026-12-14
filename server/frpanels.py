"""French evidence adapters for the road worker's deferred roadside pass."""

import numpy as np

import dnp
import frlocaldirections as local
import frpanelmesh
import signmesh
import signpanels
import signplacement


def version():
    import fast
    import frallocated
    import frboardevents
    import frparkingevents
    import frrestrictionevents
    import frwarningevents
    return ':'.join(('fr-panels-1', 'native' if hasattr(fast._ef, 'sign_stations') else 'off',
                     frwarningevents.VERSION, frboardevents.version(), frrestrictionevents.version(),
                     frparkingevents.version(), frallocated.sign_version()))


def _supports(terrain, offsets, fast, road, height, q, travel, width):
    # The paved width includes the rendered shoulder. Sample both post
    # bases and the face corners on the same ground the worker draws.
    right = np.array((travel[1], -travel[0]))
    feet = q + offsets[:, None]*right
    samples = np.vstack((feet, feet-.45*travel, feet+.45*travel,
                         q-.5*width*right, q+.5*width*right, q))
    if terrain.ground is None:
        z = np.full(len(samples), height)
    else:
        z = np.broadcast_to(terrain.ground(*samples.T), (len(samples),))
    n = len(feet)
    if (not np.isfinite(z).all() or z.min() < height-2.25 or z.max() > height+1.75
            or np.ptp(z[:n]) > 1.20 or np.any(abs(z[:n]-z[n:2*n]) > .55)
            or np.any(abs(z[:n]-z[2*n:3*n]) > .55)):
        return None
    base = float(z[-1])
    # Keep supports below the painted area, with the lower edge above
    # both the carriageway datum and the highest point under the panel.
    bottom = max(height+(2.45 if fast else 2.12), float(z.max())+(1.88 if fast else 1.55))
    if bottom-float(z[:n].min()) > 4.35:
        return None
    return base, bottom-base, tuple(zip(offsets, z[:n]-base))


def _bend_conflict(row, record):
    import furniture
    if row[0] not in ('fr_a1a', 'fr_a1b', 'fr_a1c', 'fr_a1d'):
        return False
    u, v = record['into']
    if abs((row[4]-furniture._yaw(v, -u)+180.) % 360.-180.) > 26.:
        return False
    d = np.asarray(row[1:3])-record['pos'][:2]
    return abs(d[0]*v - d[1]*u) < 7. and dnp.norm(d) < 75.


def _duplicate(event, q, travel, existing):
    import inferredsigns
    codes = {event.code, event.lower} - {None}
    for row in existing:
        if not ('pos' in row and 'into' in row):
            continue
        if codes.isdisjoint(row.get('codes') or (row.get('code'),)):
            continue
        if inferredsigns.directed_conflict(q, travel, row['pos'][:2], row['into'][:2],
                                           distance=28. if event.fast else 12., lateral=3.):
            return True
    return False


def place(events, roads, box, mesh, *, country_at, ground=None, obstacles=None,
          decks=(), guardrails=(), pavement_rings=(), records=(), props=(), audit=None):
    """Join events with placement context. Keep explicit records first.
    A related group is accepted atomically within the owning tile. Other
    tiles own their own supports and must independently pass clearance.
    """
    from functools import partial
    import geotiles

    if not events:
        return []
    pavement = signplacement.pavement([(sp.width/2, line) for _, sp, line, _ in roads if len(line) >= 2] +
                                      [(half, line) for line, half in decks if len(line) >= 2], rings=pavement_rings)
    occupied = [(np.asarray(row['pos'][:2]), 3., None) for row in records if 'pos' in row]
    occupied.extend((np.asarray(row[1:3]), .85, None) for row in props if len(row) > 3 and
                    row[0] not in ('fr_a1a', 'fr_a1b', 'fr_a1c', 'fr_a1d'))
    terrain = obstacles or signplacement.Context(ground=ground)
    clearance = local.Clearance(box, lambda x,y,z: country_at(x,y,z) == 'FR', pavement, terrain,
                               local.barrier_context(guardrails), occupied)
    result = []
    batches = {}
    for event in events:
        key = (bool(event.group), str(event.group or event.key))
        batches.setdefault(key, {})[str(event.key)] = event

    def note(event, status):
        if audit is not None:
            audit.append((str(event.key), event.code, status))

    for batch in batches.values():
        fitted = []
        start = len(occupied)
        # We never treat two adjacent boards as a stack without an explicit
        # lower register. A paired passage must have both distinct controls.
        codes = {e.code for e in batch.values()}
        if codes & {'B15', 'C18'} and codes != {'B15', 'C18'}:
            continue
        for event in batch.values():
            width, height, regs = frpanelmesh.layout(event)
            offsets = np.array((-.31, .31) if width > 1.45 else (0.,)) * width
            poses = signpanels.stations(event, 68. if event.fast else 30.)
            if not poses:
                note(event, 'no path')
                break
            margin = 1.20 if event.fast else .63
            x, y, _, u, v = poses[0][2:7]
            nominal = np.array([x,y]) + np.array([v,-u])*event.side*((event.width+width)*.5+margin)
            if not geotiles.box_owns(box, *nominal):
                note(event, 'other owner')
                continue
            fit = signpanels.mount(event, poses, width, clearance, mesh,
                                   partial(_supports, terrain, offsets, event.fast),
                                   margin=margin, setbacks=(0., .85, 1.70, 2.65))
            if fit is None:
                note(event, 'clearance')
                break
            q, travel, station, distance, (base, bottom, feet) = fit
            if _duplicate(event, q, travel, (*records, *result)):
                note(event, 'existing')
                break
            occupied.append((q, max(3., width+1.), None))
            fitted.append((event, regs, q, travel, base, bottom, feet, station, distance, width, height))
        else:
            if not fitted:
                continue
            # Build in a temporary batch so a complex register cannot
            # consume the last vertices of an existing sign or split a pair.
            part = signmesh.Mesh(mesh.origin, mesh.bands)
            pending = []
            for event, regs, q, travel, base, bottom, feet, station, distance, width, height in fitted:
                pos = [float(q[0]), float(q[1]), base]
                part.transform(pos, travel)
                label = frpanelmesh.draw(part, event, regs, bottom, feet, distance)
                row = dict(id=str(event.key), kind='fr-road-panel', pos=pos, into=travel.tolist(),
                           code=event.code, codes=[event.code]+([event.lower] if event.lower else []),
                           source=str(event.source), station=float(station), width=width, height=height)
                if event.value is not None:
                    row['value'] = event.value
                if event.group:
                    row['group'] = str(event.group)
                if event.plate:
                    row['plate'] = [event.plate[0], label or event.plate[1]]
                pending.append(row)
            if mesh.append_mesh(part):
                result.extend(pending)
                for row in pending:
                    if row['code'] in ('A1C','A1D') and props:
                        props[:] = [p for p in props if not _bend_conflict(p, row)]
                for event, *_ in fitted:
                    note(event, 'emitted')
                continue
            for event, *_ in fitted:
                note(event, 'mesh budget')
        del occupied[start:]
        clearance._occupied_xy = None
    return result


def add(frame, roads, box, mesh, *, cells, tile, elev, urban, widths, route_roads, way_ids,
        route_tags, local_plans, roundabouts, crosswalks, signals, french_crossings, mapped_sites,
        bridge_parts, underpasses, records, merge_layouts=(), **clearance):
    import fast
    import roadrecovery
    if not hasattr(fast._ef, 'sign_stations'):
        return []
    import frallocated
    import frboardevents
    import frparkingevents
    import frrestrictionevents
    import frwarningevents
    # Each pass consumes the existing source snapshot. A corrupt optional
    # layer must not suppress road generation or the other sign families.
    events = []
    def queue(name, fn, *args, **kwargs):
        events.extend(roadrecovery.detail(name, fn, *args, **kwargs, fallback=()))
    queue('French signed restrictions', frrestrictionevents.plans, frame, roads, box, cells=cells,
          way_ids=way_ids, crosswalks=crosswalks, signals=signals, french_crossings=french_crossings,
          mapped_sites=mapped_sites, records=records, bridge_parts=bridge_parts, underpasses=underpasses)
    queue('French signed passing lanes', frallocated.signs, frame, roads, box, cells=cells, way_ids=way_ids)
    queue('French lane and grade warnings', frwarningevents.plans, frame, cells, box, elev,
          chunks=bridge_parts, context=roads, urban=urban, widths=widths, route_roads=route_roads, tile=tile,
          merge_layouts=merge_layouts)
    queue('French local information', frboardevents.plans, frame, roads, box, cells=cells, way_ids=way_ids,
          route_tags=route_tags, local_plans=local_plans, roundabouts=roundabouts, records=records)
    queue('French parking approaches', frparkingevents.plans, frame, roads, box,
          way_ids=way_ids, mapped_sites=mapped_sites, records=records)
    return place(events, roads, box, mesh, records=records, **clearance)

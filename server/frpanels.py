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
    return ':'.join(('fr-panels-2', 'native' if hasattr(fast._ef, 'sign_stations') else 'off',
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
    The midpoint of a passage owns both controls, even across a tile seam.
    Unrelated events retain ordinary support ownership.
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
        fit_context = clearance
        paired = bool(codes & {'B15', 'C18'})
        if paired:
            from dataclasses import replace
            if len(batch) != 2 or codes != {'B15', 'C18'}:
                continue
            poses = [signpanels.stations(e, 30.) for e in batch.values()]
            if not all(poses):
                continue
            a, b = [np.array(p[0][2:4]) for p in poses]
            if not geotiles.box_owns(box, *((a+b)*.5)):
                continue
            # Preflight both installations in the same terrain, obstacle
            # and geometry context. Keep non-owner placements bounded.
            if not terrain.visible(a, b, .35) or not clearance.rails.visible(a, b, .35):
                continue
            fit_context = replace(clearance, box=(box[0]-115., box[1]-115., box[2]+115., box[3]+115.))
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
            if not paired and not geotiles.box_owns(box, *nominal):
                note(event, 'other owner')
                continue
            fit = signpanels.mount(event, poses, width, fit_context, mesh,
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


def roundabout_warnings(roads, entries, signals, records, *, rings=None, mapped=()):
    """AB25 precedes an actual yielding entry (IISR 3 art. 42-10).
    Follow its directed approach across unambiguous joins only. A mapped
    AB25, including a shared stack, keeps priority across owner boundaries.
    """
    import furniture
    import islands
    import frprioritywarning
    import roundabouts
    if not entries or not roundabouts.enabled():
        return []
    rings = rings if rings is not None else islands.ring_fids(roads)
    graph = local.RoadGraph(roads, {}, rings)
    explicit = [(np.asarray(r['pos'][:2]), np.asarray(r['into'][:2])) for r in records
                if 'AB25' in (r.get('codes') or (r.get('code'),)) and 'pos' in r and 'into' in r]
    pins = [site for site in mapped if any(face.code == 'AB25' for face in site.faces)]
    events = []
    for fid, spec, outward, half in entries:
        if spec.cls in ('service', 'living_street') or (spec.oneway and not spec.dir):
            continue
        mouth = outward[0, :2]
        arms = graph.arms(mouth, islands.JOIN_APPROACH_M)
        if not any(a.ring and abs(a.vertex[2]-outward[0, 2]) <= 1.15 for a in arms):
            continue
        if signals is not None and len(signals) and (dnp.norm(np.asarray(signals)[:, :2]-mouth, axis=1) < 14.).any():
            continue
        arm = next((a for a in arms if not a.ring and a.allows(False) and graph.ids[a.part] == fid
                    and dnp.dot(a.line[1,:2]-a.vertex[:2], outward[1,:2]-mouth) > 0.), None)
        if arm is None:
            continue
        desired = 50. if spec.urban else 150.
        line = local._approach_line(graph, arm, desired+half+35., True, True)[::-1]
        length = float(furniture._arclen(line)[-1])
        hazard = length-half
        distance = min(desired, 5.*int((hazard-3.)/5.))
        if distance < (20. if spec.urban else 25.):
            continue
        def covers(point, heading=None, pin=None):
            station, _, axis, gap = frprioritywarning._course(line, point)
            if gap > spec.width*.5+5. or not 2. < length-station < desired+80.:
                return False
            if heading is not None:
                return dnp.dot(heading, axis) > .75
            return frprioritywarning._direction(pin, axis, -arm.sense)
        if (any(covers(point, into) for point, into in explicit)
                or any(covers(np.asarray(p.xy), pin=p) for p in pins)):
            continue
        # The nearest support is allowed to move around other instructions.
        # A reduced lead always receives a measured M1 distance.
        event = signpanels.Event(f'AB25/{fid}/{arm.sense}', 'AB25', line, hazard-distance,
                                 spec.width, 'French yield at circulating ring',
                                 shift=min(16., distance-17.), plate=('M1', distance) if distance < desired else None)
        events.append(event)
    return events


def _roundabout_events(frame, roads, box, entries, signals, records, rings, mapped_sites):
    import frregulatorysigns
    if not entries or not rings:
        return []
    pins = frregulatorysigns.nearby(frame, box, halo=245.)
    return roundabout_warnings(roads, entries, signals, records, rings=rings, mapped=(*pins, *mapped_sites))


def add(frame, roads, box, mesh, *, cells, tile, elev, urban, widths, route_roads, way_ids,
        route_tags, local_plans, roundabouts, crosswalks, signals, french_crossings, mapped_sites,
        bridge_parts, underpasses, records, merge_layouts=(), roundabout_entries=(), **clearance):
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
    queue('French roundabout warnings', _roundabout_events, frame, roads, box, roundabout_entries, signals,
          records, roundabouts, mapped_sites)
    queue('French signed passing lanes', frallocated.signs, frame, roads, box, cells=cells, way_ids=way_ids)
    queue('French lane and grade warnings', frwarningevents.plans, frame, cells, box, elev,
          chunks=bridge_parts, context=roads, urban=urban, widths=widths, route_roads=route_roads, tile=tile,
          merge_layouts=merge_layouts)
    queue('French local information', frboardevents.plans, frame, roads, box, cells=cells, way_ids=way_ids,
          route_tags=route_tags, local_plans=local_plans, roundabouts=roundabouts, records=records)
    queue('French parking approaches', frparkingevents.plans, frame, roads, box,
          way_ids=way_ids, mapped_sites=mapped_sites, records=records)
    return place(events, roads, box, mesh, records=records, **clearance)

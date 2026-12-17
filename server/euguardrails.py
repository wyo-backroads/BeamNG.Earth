"""Optional European steel profiles and estimated roadside rails.

Mapped concrete/cable barriers remain authoritative. Country presets follow the
user's community reference map, not an engineering inventory of every road.
"""
import hashlib
import math
import os
import numpy as np
import dmath
import dnp
import geotiles

VERSION='eu-road-details-2026-12-v13-supported-ends'
VERGE_CONTEXT_M = 32.0
_VERGE_SPAN = np.array([[-1.5, 0., 0., 1.5, 0., 0.]], np.float64)
# Retain clearance where levels are unknown or the two road profiles
# could share a junction. Real deck clearances are well outside this band.
_LEVEL_SPAN = np.array([[-1.5, 0., -2.75, 1.5, 0., 2.75]], np.float64)
_VERGE_GROUND_OFFSETS = {'run': (-.5, .5), 'start': (-1., 0.), 'end': (0., 1.)}
RAIL_EDGE_PROBE_M = .4
RAIL_LEVEL_TOLERANCE_M = .5
RAIL_GRADE_TOLERANCE_M = .4
RAIL_FOOT_TOLERANCE_M = .26
SHOULDER_RETRIES = (.25, .5, .75, 1.)
PROFILES={c:('a','red') for c in
          'AD AL AM AT AX AZ BA BE BG BY CH CY CZ DE DK EE ES FI FO FR GB GE GG GI GR HR HU IE IM IS IT JE LI LT LU LV MC MD ME MK MT NL NO PL PT RO RS RU SE SI SK SM TR UA VA XK'.split()}
for c in 'DE IE ME TR'.split():PROFILES[c]=('mixed','red')
for c in 'DK PL HR RS'.split():PROFILES[c]=('b','red')
for c in 'CZ SK'.split():PROFILES[c]=('thin','red')
for c in 'FR IS SE LU MC'.split():PROFILES[c]=(PROFILES[c][0],'white')
for c in 'ES BE GI AD'.split():PROFILES[c]=(PROFILES[c][0],'yellow')
for c in 'IT SM VA'.split():PROFILES[c]=(PROFILES[c][0],'orange_red')
for c in 'GB IE IM JE GG DK NO FI AX FO NL DE CH LI PT EE'.split():PROFILES[c]=(PROFILES[c][0],'none')
PROFILES['LT']=('a','orange');PROFILES['LV']=('a','white_red')
FAMILIES=('a','b','thin');REFLECTORS=('white','red','yellow','orange','orange_red','white_red','none')
# Prefix keeps trees.lua's continuous barrier collision/thinning treatment.
GROUPS=tuple('guardrail_eu_'+f+'_'+r+'_'+part for f in FAMILIES for r in REFLECTORS
             for part in ('run','start','end'))


def enabled():
    return os.environ.get('BNE_EU_ROAD_DETAILS','off').lower() in {'1','on','true'}


def country_at(frame,point):
    import countrybounds
    lat,lon,_=frame.enu_to_geodetic(*point)
    return countrybounds.bundled().at(float(lat),float(lon))


def preset(country,key=''):
    family,colour=PROFILES.get(country,('a','white'))
    if family=='mixed':family=('a','b')[hashlib.blake2s(str(key).encode(),digest_size=1).digest()[0]%2]
    return family,colour


def group_index(country,key='',part='run'):
    import guardrails
    family,colour=preset(country,key)
    return len(guardrails.STOCK_GROUPS)+GROUPS.index('guardrail_eu_'+family+'_'+colour+'_'+part)


def localize(frame,rows):
    if not enabled():return rows
    result=[]
    for row in rows:
        r=list(row);g=int(r[0])
        if g<6:
            country=country_at(frame,r[1:4])
            if country in PROFILES:
                # Basis of reverse-facing rails already carries its rotation.
                part=('run','start','end','run','end','start')[g]
                lat,lon,_=frame.enu_to_geodetic(*r[1:4])
                key=f'{float(lat):.2f}/{float(lon):.2f}'
                r[0]=group_index(country,key,part)
        result.append(r)
    return result


def _rail_segments(rows):
    """Only barrier modules, including mapped concrete/cable, for suppression."""
    import guardrails
    a=[];b=[]
    for r in rows:
        if len(r)<17:continue
        t=np.array(r[11:13] if int(r[0]) in guardrails.ALONG_Y else r[8:10])
        a.append(np.array(r[1:3])-t*1.5);b.append(np.array(r[1:3])+t*1.5)
    return np.asarray(a).reshape(-1,2),np.asarray(b).reshape(-1,2)


def _near_barrier(q,segments,reach=2.0):
    a,b=segments
    if not len(a):return False
    d=b-a;t=np.clip(((q-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-9),0,1)
    return bool((dnp.norm(q-a-t[:,None]*d,axis=1)<reach).any())


def is_motorway_mainline(spec):
    return spec.cls == 'motorway' and spec.oneway and not spec.link and spec.kind == 'paved'


def _french_roadside(spec):
    import roads
    if spec.kind != 'paved' or spec.cls not in ('motorway', 'trunk', 'primary', 'secondary'):
        return False
    return not roads.has_sidewalks(spec) and (
        spec.link or not getattr(spec, 'urban', True) or (spec.oneway and (
            (spec.kmh or 0) >= roads.NO_WALK_KMH or getattr(spec, 'express', False)
            or (spec.cls == 'trunk' and bool(getattr(spec, 'median', None))))))


def verge_candidate(spec, french=False):
    """Roads with a continuous rail. Ordinary French roads need terrain evidence."""
    if spec is None:
        return False
    return is_motorway_mainline(spec) or (french and _french_roadside(spec)
                                        and (spec.cls == 'motorway' or spec.link
                                             or spec.oneway and (bool(getattr(spec, 'median', None))
                                                                 or spec.cls == 'trunk')))


def french_drop_candidate(spec):
    """The rural French roads whose rails follow sustained roadside drops."""
    return spec is not None and not spec.urban and _french_roadside(spec) and not verge_candidate(spec, french=True)


def near_france(frame, box):
    """Broad phase for metropolitan France and Corsica; ownership is checked per rail."""
    x0, y0, x1, y1 = box[:4]
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), 0.)
    return np.max(lat) >= 41.2 and np.min(lat) <= 51.3 and np.max(lon) >= -5.4 and np.min(lon) <= 9.7


def _french_stations(frame, points):
    import countrybounds
    lat, lon, _ = frame.enu_to_geodetic(*points.T)
    return np.array([country == 'FR' for country in countrybounds.bundled().codes_at(np.column_stack((lat, lon)))])


def french_verge_tile(frame, box):
    """Skip terrain-based French rails when the tile has no French ground."""
    if not enabled() or not near_france(frame, box):
        return False
    x0, y0, x1, y1 = box[:4]
    x, y = np.meshgrid([x0, (x0+x1)/2, x1], [y0, (y0+y1)/2, y1])
    return bool(_french_stations(frame, np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]).any())


def _verge_evidence(rows):
    """Mapped modules and short openings between facing mapped terminals."""
    a, b = _rail_segments(rows)
    xyz = np.asarray([r[1:4] for r in rows if len(r) >= 17], float).reshape(-1, 3)
    lines = np.column_stack((b - a, np.zeros(len(a))))
    import guardrails
    terminals = [(np.asarray(r[1:4]), np.asarray(r[8:10]) * (-1 if r[0] in (1, 5, guardrails.G_FR_START) else 1))
                 for r in rows if len(r) >= 17 and r[0] in (1, 2, 4, 5, guardrails.G_FR_START, guardrails.G_FR_END)]
    if terminals:
        ends, outward = map(np.asarray, zip(*terminals))
        gaps, spans = [], []
        for i, (end, heading) in enumerate(terminals):
            d = ends[i+1:] - end
            along = dnp.matmul(d[:, :2], heading)
            across = d[:, 0] * heading[1] - d[:, 1] * heading[0]
            match = ((along >= 4.) & (along <= 25.) & (np.abs(across) <= 1.5)
                     & (np.abs(d[:, 2]) <= 1.8) & (dnp.matmul(outward[i+1:], heading) < -.94))
            gaps.extend(end + .5 * d[match])
            spans.extend(d[match])
        if gaps:
            xyz = np.vstack((xyz, gaps))
            lines = np.vstack((lines, spans))
    half = .5 * dnp.norm(lines[:, :2], axis=1)
    return xyz, lines / np.maximum(2. * half[:, None], 1e-9), half


def _verge_covered(q, tangent, outward, evidence, inward=1.5):
    xyz, axes, half = evidence
    delta = q - xyz
    along = np.clip((delta[:, :2] * axes[:, :2]).sum(1), -half, half)
    offset = delta - along[:, None] * axes
    across = dnp.matmul(offset[:, :2], outward)
    return bool(((np.abs(dnp.matmul(axes[:, :2], tangent)) > .85)
                 & (np.abs(dnp.matmul(offset[:, :2], tangent)) < 1.75)
                 & (np.abs(offset[:, 2]) < 2.)
                 & (across > -6.) & (across < inward)).any())


def _clear(q,segments,margin=.55):
    if segments is None:return True
    v=q[:2]-segments['a'];s=np.clip((v*segments['unit']).sum(1),0,segments['len'])
    return not (dnp.norm(v-s[:,None]*segments['unit'],axis=1)<segments['half']+margin).any()


def _verge_clearance(segments, *, levels=False):
    """Native span test. Unknown elevations always block, including mixed 2-D/3-D data."""
    import fast
    import roadwidth
    fast.require(147, 'RoadClearance')
    a = segments['a']
    b = a + segments['unit'] * segments['len'][:, None]
    z = np.full(len(a), np.nan)
    za, zb = (segments.get('z0', z), segments.get('z1', z)) if levels else (z, z)
    return fast._ef.Clearance(np.column_stack((a, za)), np.column_stack((b, zb)), segments['half'],
                              np.zeros(len(a)), float(roadwidth.BUCKET))


def road_key(fid, line):
    return str(fid), tuple(np.round(line[0, :2], 2)), tuple(np.round(line[-1, :2], 2))


def fit_french_verge(samples, heights, outward, ground, offset, clearance=None, *, min_offset=.55, widened=None):
    """Choose the nearest supported shoulder for each rail module.

    Samples are its origin and the two ends. All three ground samples must agree with the running level
    of the same carriageway and the rail's rigid chord. A steep cut can leave no supported position.
    """
    offset = np.broadcast_to(offset, (len(samples),))
    inside = samples - outward[:, None, :] * (offset[:, None, None] + RAIL_EDGE_PROBE_M)
    edge = ground(inside.reshape(-1, 3)).reshape(len(samples), 3)
    direction = samples[:, 2, :2] - samples[:, 1, :2]
    dist2 = (direction * direction).sum(1)
    fraction = ((samples[:, 0, :2] - samples[:, 1, :2]) * direction).sum(1) / np.maximum(dist2, 1e-9)
    fraction = np.clip(fraction, 0., 1.)

    def supported(z, road, t):
        diff = z - road
        chord = z[..., 1] + t * (z[..., 2] - z[..., 1])
        return ((np.abs(diff) <= RAIL_LEVEL_TOLERANCE_M).all(axis=-1)
                & (np.abs(diff[..., 2] - diff[..., 1]) <= RAIL_GRADE_TOLERANCE_M)
                & (np.abs(z[..., 0] - chord) <= RAIL_FOOT_TOLERANCE_M))

    valid = supported(heights, edge, fraction) & (dist2 > 1e-8)
    at = np.flatnonzero(~valid & (offset > min_offset + 1e-6) & (dist2 > 1e-8) & np.isfinite(edge).all(1))
    if not len(at):
        return samples, heights, valid
    shift = (offset[at, None] - min_offset) * np.asarray(SHOULDER_RETRIES)
    trial = samples[at, None] - outward[at, None, None, :] * shift[..., None, None]
    terrain = ground(trial.reshape(-1, 3)).reshape(trial.shape[:-1])
    choices = supported(terrain, edge[at, None], fraction[at, None])
    samples, heights = samples.copy(), heights.copy()
    for row, i in enumerate(at):
        for j in np.flatnonzero(choices[row]):
            points = trial[row, j]
            if clearance is not None or widened is not None:
                xy = (points[1, :2] + points[2, :2]) * .5
                h = (terrain[row, j, 1] + terrain[row, j, 2]) * .5
                dx, dy = direction[i]
                yaw = dmath.atan2(dy, dx)
                if clearance is not None and not clearance.clear(*xy, h, yaw, _LEVEL_SPAN, .4, 0.):
                    continue
                # An inward ground-support retry can consume the original
                # breathing room at a widened ramp nose or an adjacent taper.
                if widened is not None and not widened.clear(*xy, h, yaw, _VERGE_SPAN, .4, 0.):
                    continue
            samples[i], heights[i], valid[i] = points, terrain[row, j], True
            break
    return samples, heights, valid


def _verge_forest_rows(frame, sites, elev, module_length, module_step, clearance=None, french_normals=(),
                       french_ground=None, *, profile_box=None, structures=None, mapped=(), widened=None):
    """Sample each visible rail's footprint on the same ground as its pivot."""
    if not sites:
        return []
    from dem import DemUnavailable
    import revisit

    centres = np.asarray([site[1] for site in sites])
    along = np.asarray([site[2] for site in sites])
    road_grade = np.asarray([site[3] for site in sites])
    offsets = module_length * np.asarray([_VERGE_GROUND_OFFSETS[site[4]] for site in sites])
    samples = np.repeat(centres[:, None, :], 3, axis=1)
    samples[:, 1:, :2] += along[:, None, :] * offsets[:, :, None]

    def ground(points):
        lat, lon, _ = frame.enu_to_geodetic(*points.T)
        return np.asarray(frame.geodetic_to_enu(lat, lon, elev(lat, lon))[2])

    valid = np.ones(len(sites), bool)
    french = np.array([normal is not None for normal in french_normals], bool)
    try:
        if french_ground is not None and len(french) and french.all():
            heights = np.empty((len(sites), 3))
        else:
            heights = ground(samples.reshape(-1, 3)).reshape(-1, 3)
        if french.any():
            normals = np.stack([normal for normal in french_normals if normal is not None])
            sample = ground
            if french_ground is not None:
                def sample(points):
                    return french_ground(points[:, :2])
                heights[french] = sample(samples[french].reshape(-1, 3)).reshape(-1, 3)
            samples[french], heights[french], valid[french] = fit_french_verge(
                samples[french], heights[french], np.c_[normals, np.zeros(len(normals))], sample, 1., clearance,
                widened=widened)
            centres = samples[:, 0]
    except DemUnavailable:
        # A module can reach a neighbouring terrain tile even when its pivot
        # is available. Keep the previous road grade while that data retries.
        revisit.fault(here=True)
        z, grade = ground(centres), road_grade
        if french.any():
            valid[french] = False   # cannot establish a supported French shoulder until the terrain arrives
    else:
        z = heights[:, 0]
        grade = (heights[:, 2] - heights[:, 1]) / module_length
        grade = np.where(np.isfinite(grade), grade, road_grade)
    # The 3 m model has fixed length. Preserve at least the station spacing
    # in plan view if a rocky verge's DEM contains an abrupt height step.
    ratio = module_length / module_step
    max_grade = dmath.sqrt(ratio * ratio - 1.)
    groups = np.asarray([site[0] for site in sites])
    if profile_box is not None:
        import fast
        import guardrails
        # Each site retains its nominal owner through fitting. Resolve
        # both neighbours in the halo before dropping unowned modules.
        selected = np.asarray([site[5] for site in sites]) & valid
        if selected.any():
            xy = centres[selected, :2]
            free = ~structures.near(xy, 4.)
            if len(mapped):
                # No extra nose at an existing material handoff.
                import roads
                ends = roads._Segs({i: (np.asarray([r[1:3], r[1:3]]) + np.array([[-.5, 0.], [.5, 0.]]), 0.)
                                    for i, r in enumerate(mapped)})
                free &= ~ends.near(xy, 4.)
            profile = np.c_[xy, z[selected], along[selected], grade[selected], free]
            solved = fast._ef.fr_rail_profile(profile)
            z[selected], along[selected], grade[selected] = solved[:, 0], solved[:, 1:3], solved[:, 3]
            groups[selected] = np.choose(solved[:, 4].astype(int),
                                         [groups[selected], guardrails.G_FR_START, guardrails.G_FR_END])
        valid &= geotiles.box_owns(profile_box, *np.asarray([site[1][:2] for site in sites]).T)
    forward = np.column_stack((along, np.clip(grade, -max_grade, max_grade)))
    forward /= np.maximum(dnp.norm(forward, axis=1, keepdims=True), 1e-9)
    back = np.cross([0., 0., 1.], forward)
    back /= np.maximum(dnp.norm(back, axis=1, keepdims=True), 1e-9)
    up = np.cross(forward, back)
    yaw = np.degrees(dnp.arctan2(forward[:, 1], forward[:, 0]))
    return [[int(group), float(centre[0]), float(centre[1]), float(h), float(a), 0., .9, 0., *fwd, *bk, *u]
            for group, centre, h, a, fwd, bk, u, kept in zip(groups, centres, z, yaw, forward, back, up, valid) if kept]


def extend(frame,roads,box,elev,mapped,decks=(),*,context=None,gore_plans=(),french_ground=None,roadside=None):
    """Verge rails with clearance from junctions, bridges and mapped barriers.

    Full-feature station origins and half-open ownership keep the rail at tile seams.
    French two-lane mainlines use outside-curve, terrain and obstacle evidence.
    """
    if not enabled():return mapped
    from europeinfra import LEFT_HAND
    import furniture as f
    import guardrails as g
    rsegs=g._road_segments(roads)
    clearance = _verge_clearance(rsegs) if rsegs is not None else None
    evidence=_verge_evidence(mapped if context is None else context)
    deck_segments=g._deck_segments(decks)
    sites=[];seen=set()
    all_french_normals = []
    french = near_france(frame, box)
    shoulders = None
    level_clearance = None
    conditional = []
    holds = {}
    for plan in gore_plans:
        for rail in plan.rails:
            holds.setdefault((rail.key, rail.side), []).append(rail)
    for fid,spec,line,*_ in roads:
        if not verge_candidate(spec, french):continue
        french_only = not is_motorway_mainline(spec)
        line=np.asarray(line,float)
        if len(line)<2 or line.shape[1]<3:continue
        identity=road_key(fid, line)
        if identity in seen:continue
        seen.add(identity)
        bands = getattr(elev, "content_bands", None)
        if bands and bands.intersects(line, spec.width / 2 + 3.0):
            continue
        length=f._arclen(line)[-1]
        if length<4:continue
        count=max(1,int(math.ceil(length/g.MODULE_STEP_M)))
        stations=(np.arange(count)+.5)*(length/count)
        # Existing source direction is preserved; dir chooses the driving side.
        pts,tans=f._at(line,stations)
        # Across a source vertex use the full module's chord, so reversing
        # the source direction does not move its footprint sideways.
        solve = False
        if french and getattr(spec, 'france', False):
            import franceroads
            if franceroads.enabled(spec):
                solve = True
                if level_clearance is None and rsegs is not None:
                    level_clearance = _verge_clearance(rsegs, levels=True)
                from medians import fitted_road_edge
                axis_arc = f._arclen(line)
        country_mid = 'FR' if french_only else country_at(frame, pts[len(pts)//2])
        left_hand = country_mid in LEFT_HAND
        side = (1 if left_hand else -1) * (spec.dir or 1)
        # On a main one-way carriageway the median is handled by medians.py.
        sides = (side, -side) if french_only and (spec.link or not spec.oneway) else (side,)
        groups = {}
        for side in sides:
            if solve:
                # A tight outside shoulder is longer than the road axis:
                # shifting stations after spacing creates periodic gaps.
                # Lay out each verge in its own arc length. Convert back
                # to source stations only for access and gore decisions.
                edge = fitted_road_edge(line, spec.width/2., side, (roadside or {}).get('widened'), setback=1.)
                arc = f._arclen(edge)
                if arc[-1] < g.MODULE_LENGTH_M:
                    continue
                count = int(math.ceil(arc[-1]/g.MODULE_STEP_M))
                at = (np.arange(count)+.5)*(arc[-1]/count)
                stations = dnp.interp(at, arc, axis_arc)
                verge = f._at(edge, at)[0]
                before = f._at(edge, at-g.MODULE_LENGTH_M/2)[0]
                after = f._at(edge, at+g.MODULE_LENGTH_M/2)[0]
                chord = after[:, :2] - before[:, :2]
                tans = chord / np.maximum(dnp.norm(chord, axis=1)[:, None], 1e-9)
            else:
                verge = pts.copy()
            normals = np.column_stack((-tans[:, 1], tans[:, 0])) * side
            if not solve:
                verge[:, :2] += normals * (spec.width / 2 + 1.)
            # Two neighbours either way, including adjacent source ways.
            query = (box[0]-8.,box[1]-8.,box[2]+8.,box[3]+8.) if solve else box
            owned = np.flatnonzero(geotiles.box_owns(query, verge[:, 0], verge[:, 1]))
            reserved = holds.get((identity, side), ())
            terminals = {}
            for rail in reserved:
                owned = owned[(stations[owned] < rail.low) | (stations[owned] >= rail.high)]
                if rail.terminal and not solve:
                    index = np.searchsorted(stations, rail.high) if rail.forward else np.searchsorted(stations, rail.low) - 1
                    terminals[index] = 'start' if (side > 0) == rail.forward else 'end'
            if french_only and len(owned):
                owned = owned[_french_stations(frame, verge[owned])]
            keep, deferred = None, False
            if french and len(owned) and getattr(spec, 'france', False):
                import franceroads
                import frshoulders
                if franceroads.enabled(spec):
                    if shoulders is None:
                        shoulders = frshoulders.Context(roads, decks, **(roadside or {}))
                    keep, deferred = shoulders.keep(fid, spec, line, stations, side, verge, normals, owned)
            french_mask = (_french_stations(frame, verge[owned]) if keep is not None and not french_only
                           and country_mid == 'FR' else None)
            accepted, profile, parts, french_normals, fitted = [], [], [], [], []
            for pos, i in enumerate(owned):
                q, t, n = verge[i], tans[i], normals[i]
                country = 'FR' if french_only or (french_mask is not None and french_mask[pos]) else country_at(frame,q)
                if country not in PROFILES:continue
                if country == "FR" and keep is not None and not keep[pos]:continue
                yaw = dmath.atan2(t[1], t[0])
                # Check the complete module against every nearby carriageway and junction.
                localized = solve and country == 'FR'
                check = level_clearance if localized else clearance
                span = _LEVEL_SPAN if localized else _VERGE_SPAN
                if check is not None and not check.clear(q[0], q[1], q[2], yaw, span, .55, 0.):continue
                if country == 'FR' and keep is not None and shoulders.widened is not None:
                    if not shoulders.widened.clear(q[0], q[1], q[2], yaw, _VERGE_SPAN, .55, 0.):
                        continue
                if len(evidence[0]) and _verge_covered(q, t, n, evidence, 2. if country == 'FR' else 1.5):
                    continue
                if deck_segments is not None and g._relate(q[:2], deck_segments, t,
                                                           level=q[2] if localized else None) is not None:
                    continue
                group_key = country, terminals.get(i, 'run') if country == 'FR' else 'run'
                if group_key not in groups:
                    groups[group_key] = group_index(country, str(fid), group_key[1])
                if deferred and country == 'FR':
                    conditional.append((len(sites)+len(accepted), keep, pos))
                accepted.append(i)
                fitted.append(localized)
                profile.append(groups[group_key])
                parts.append(group_key[1])
                french_normals.append(n if country == 'FR' else None)
            if not accepted:
                continue
            # The model's smooth side is -local Y; face it toward the road.
            half = g.MODULE_LENGTH_M/2.
            before, _ = f._at(line, stations[accepted]-half)
            after, _ = f._at(line, stations[accepted]+half)
            road_grade = side * (after[:, 2] - before[:, 2]) / g.MODULE_LENGTH_M
            sites.extend(zip(profile, verge[accepted], tans[accepted]*side, road_grade, parts, fitted))
            all_french_normals.extend(french_normals)
    if conditional:
        shoulders.resolve(frame, elev, french_ground)
        rejected = {i for i, mask, pos in conditional if not mask[pos]}
        sites = [site for i, site in enumerate(sites) if i not in rejected]
        all_french_normals = [n for i, n in enumerate(all_french_normals) if i not in rejected]
    result = _verge_forest_rows(frame, sites, elev, g.MODULE_LENGTH_M, g.MODULE_STEP_M,
                                level_clearance or clearance, all_french_normals, french_ground,
                                profile_box=box if shoulders else None,
                                structures=shoulders.structures if shoulders else None,
                                widened=shoulders.widened if shoulders else None,
                                mapped=mapped if context is None else context)
    return localize(frame, list(mapped) + result)

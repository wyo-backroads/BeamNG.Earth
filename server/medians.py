"""Median barriers on divided highways (the user, 2026-10-28: "Do the median barriers, they're mostly missing anyway").

Mapped barriers come first (guardrails.forest_rows draws OpenStreetMap's guard_rail / jersey_barrier / cable_barrier
lines); they are rare along medians (none along I-95 in Baltimore, the A2 near Utrecht or the E4 near Uppsala,
2026-10-28), so where none is mapped a rule puts one down the median of every motorway and expressway trunk whose two
one-way carriageways run side by side: its type by the median's width (pavement edge to edge, as drawn) and the
country's practice (STYLES, from aerials and street photos of real places), none where the median is wide.
France uses a centered barrier on level medians and independent shoulder rails on split grades. Openings: no module
within OPENING_M of any other road's pavement (median crossovers, ramps and their gores, crossing
roads), none in any carriageway, none in tunnels (only ground parts and decks carry one). On a bridge only where its
two decks are one slab (roadmesh.MEDIAN_JOIN_M: no parapets between them), at the decks' height; decks further apart
have their own parapets.

The geometry is native/earthfast's median_modules / median_rows (Rust); this is the glue. The rows are the guard
rails' Forest rows (guardrails.GROUPS): the stock jersey barrier and its sloped end, the mod's cable barrier
(tools/build_median_props.py), Italy's guard rail (back to back, or one along each edge); they collide as the guard
rails do (trees.lua's near items).
"""
import hashlib

import numpy as np

import dmath
import dnp
import fast

# barrier types (medians.rs): none, a concrete New Jersey wall, a cable barrier (four ropes on posts), a double-sided
# steel guard rail (two W-beams back to back at the middle), two single steel rails (one along each carriageway's edge,
# 0.75 m outside it, their backs to the median)
NONE, JERSEY, CABLE, STEEL, RAILS = 0, 1, 2, 3, 4
FR_SEARCH_M = 38.0      # bounded by the 40 m ground-road context
FR_DUAL_M = 6.0         # wide enough to protect the two independent verges
MAX_GAP_M = 22.0        # m: no pair looked for past this median width
OPENING_M = 4.0         # m kept clear around any other road's pavement (crossovers, ramps, gores, crossing roads)
MAPPED_REACH_M = 1.5    # m: a mapped barrier this near the median's barrier line (or within half the median) stands for it
MODULE_M = 3.0          # m: the models' length (the stock jersey barrier, the cable module, Italy's rail)
EDGE_ALLOW_M = 0.15     # m of a paired carriageway's drawn edge (outside its edge line) the barrier may stand on ...
SHOULDER_KEEP_M = 0.5   # ... or of its shoulder less this
WIDE_LANES = 3          # lanes a direction (or, unmapped, WIDE_M of carriageway): a rebuilt six-lane motorway
WIDE_M = 14.0

# Rows (max median width m: the first row the median, pavement edge to edge as drawn, is not wider than; past the last
# none) -> the type of: a rural motorway, an urban motorway, a rural motorway of WIDE_LANES or more, a rural trunk, an
# urban trunk (an expressway: a trunk with sidewalks is a street with a curbed median, none). From aerials (ortho_hi)
# and Mapillary photos of 22 places, 2026-10-28 (widths edge to edge):
#   US/Canada: I-65 / I-75 Kentucky rebuilt to six lanes (Bonnieville, Bowling Green, Berea): a tall concrete wall in
#     ~8 m of paved median (our gap reads 12-17 m there: the drawn carriageways are narrower than three lanes and
#     shoulders); I-65 Louisville 2.7 m, I-95 Baltimore 3-8 m paved, I-10 Phoenix ~6 m paved: concrete; I-95 Harford Co.
#     60 m, I-95 Virginia 29 m, I-10 Picacho 36 m, I-80 Laramie 38 m: none; US-13 Salisbury (divided trunk, 11 m
#     grass): a single W-beam on one side (most US rural divided trunks have none: none here). Cable barriers in grass
#     medians of four-lane interstates up to 50 ft (15 m: AASHTO's Roadside Design Guide warrants a median barrier
#     under 30 ft and weighs one to 50 ft): US practice, not seen in the sample.
#   Germany / Netherlands / UK (the north): A9 Denkendorf 3-4 m grass, A12 Arnhem ~6.5 m, M1 Leicester ~4 m: a double
#     steel rail at the middle; A8 Burgau (six lanes, rebuilt 2015) 3-5 m: a concrete step barrier.
#   France: A10 Blois ~3 m paved: low concrete (GBA). Spain: A-357 Malaga ~7 m and A-4 Almuradiel 4-7 m: a single W-beam
#     along each carriageway's edge. Italy: A1 Modena (narrow, paved): New Jersey concrete.
#   Japan: Tomei Gotemba 3-4 m: steel rail with shrubs. Australia: M1 Pacific Motorway ~10 m: a four-rope cable barrier.
#   No barrier seen anywhere past ~20 m.
STYLES = {
    "na": ((4.0, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY),
           (12.0, CABLE, JERSEY, JERSEY, NONE, JERSEY),
           (15.0, CABLE, NONE, JERSEY, NONE, NONE),
           (20.0, NONE, NONE, JERSEY, NONE, NONE)),
    "north": ((4.0, STEEL, JERSEY, JERSEY, STEEL, JERSEY),
              (12.0, STEEL, STEEL, STEEL, STEEL, NONE)),
    # Sweden: "north", but the cable of its 2+1 roads where it isn't a motorway. OpenStreetMap draws most of those as two
    # one-way carriageways (Overpass, 2026-11-02: 5200 km of them, 128 km of two-way ways: motesfri.py)
    "se": ((4.0, STEEL, JERSEY, JERSEY, CABLE, JERSEY),
           (12.0, STEEL, STEEL, STEEL, CABLE, NONE)),
    "fr": ((4.0, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY),
           (FR_SEARCH_M, STEEL, STEEL, STEEL, STEEL, STEEL)),
    "mc": ((4.0, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY),
           (12.0, RAILS, JERSEY, RAILS, RAILS, NONE)),
    "es": ((3.0, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY),
           (14.0, RAILS, RAILS, RAILS, RAILS, NONE)),
    "it": ((5.0, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY),
           (12.0, RAILS, JERSEY, RAILS, RAILS, NONE)),
    "jp": ((8.0, STEEL, STEEL, STEEL, STEEL, NONE),),
    "au": ((5.0, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY),
           (15.0, CABLE, JERSEY, CABLE, CABLE, NONE)),
    "default": ((4.0, JERSEY, JERSEY, JERSEY, JERSEY, JERSEY),
                (12.0, STEEL, STEEL, STEEL, STEEL, NONE)),
}
REGIONS = {c: r for r, cs in (
    ("na", "US CA PR"),
    ("north", "DE NL BE LU AT CH LI DK NO FI IS PL CZ SK HU SI EE LV LT GB IE IM JE GG"),
    ("se", "SE"),
    ("fr", "FR"),
    ("mc", "MC"),
    ("es", "ES PT AD GI"),
    ("it", "IT SM VA MT GR CY"),
    ("jp", "JP"),
    ("au", "AU NZ"),
) for c in cs.split()}


def style(country):
    """The style table (STYLES) of a country (ISO alpha-2, or None)."""
    return STYLES[REGIONS.get((country or "").upper(), "default")]


def _key(fid, pts, travel=0):
    """Tile-independent ownership; French through pieces prefer one travel direction."""
    h = hashlib.blake2b(f"{fid}:{pts[0, 0]:.1f}:{pts[0, 1]:.1f}".encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(h, "big", signed=True)
    if not travel:
        return value
    dx, dy = (pts[-1] - pts[0]) * travel
    # Overture can split either side anywhere, independently of the other side. A random piece order can therefore
    # change which line supplies the 3 m modules mid-run. Prefer the same side along a straight or gently curved road.
    # The hash still breaks ties between pieces whose overall directions lie in the same half-plane.
    if dx + dy > 0. or (dx + dy == 0. and dx > 0.):
        return value | -(1 << 63)
    return value & ((1 << 63) - 1)


def _mapped_mask(mods, mapped, ground, reach=MAPPED_REACH_M):
    """Match actual restraint modules after choosing a support, independently on each level.

    The native planner's mapped input is XY only. Run its segment proximity test on the
    final centre line, then check the longitudinal overlap and support level of nearby
    Forest rows. Do not let signs, terminal access gaps or a rail on a flyover own it.
    """
    import guardrails
    owned = np.zeros(len(mods), bool)
    if not len(mapped) or not len(mods):
        return owned
    rows = np.asarray([r for r in mapped if len(r) == 17 and
                       (int(r[0]) <= guardrails.G_CABLE or int(r[0]) in guardrails.ALONG_Y
                        or guardrails.ALL_GROUPS[int(r[0])].startswith('guardrail'))], np.float64)
    if not len(rows):
        return owned
    a, b = mods[:, 2:4], mods[:, 4:6]
    mid = (a+b)*.5
    axis = np.where(np.isin(rows[:, 0], guardrails.ALONG_Y)[:, None], rows[:, 11:14], rows[:, 8:11])
    ends = axis[:, :2]*(MODULE_M*.5)
    near = fast._ef.points_near_segments(np.ascontiguousarray(mid), np.ascontiguousarray(rows[:, 1:3]-ends),
                                         np.ascontiguousarray(rows[:, 1:3]+ends), np.full(len(rows), float(reach)))
    ids = np.flatnonzero(near)
    if not len(ids):
        return owned
    heights = (mods[ids, 9]+mods[ids, 10])*.5
    need = ~np.isfinite(heights)
    if need.any():
        heights[need] = ground(mid[ids[need]])
    direction = b[ids]-a[ids]
    direction /= np.maximum(dnp.norm(direction, axis=1)[:, None], 1e-9)
    for i, z, unit in zip(ids, heights, direction):
        close = (np.abs(rows[:, 1:3]-mid[i]) <= reach+MODULE_M*.5).all(1)
        delta = mid[i]-rows[close, 1:3]
        along = axis[close, :2]
        distance = (delta*along).sum(1)/np.maximum(dnp.sq(along).sum(1), 1e-9)
        level = rows[close, 3]+axis[close, 2]*distance
        owned[i] = ((np.abs((along*unit).sum(1)) > .85) & (np.abs(distance) <= MODULE_M*.5+.02)
                    & (dnp.norm(delta-distance[:, None]*along, axis=1) <= reach)
                    & (np.abs(z-level) <= 1.5)).any()
    return owned


def _mapped_segments(rows):
    """[ax, ay, bx, by] of the mapped barrier modules among guard rail rows (guardrails.GROUPS: the jersey groups run
    along their second column, the rest along their first)."""
    import guardrails
    out = []
    for r in rows or ():
        g = int(r[0])
        along = (r[11], r[12]) if g in guardrails.ALONG_Y else (r[8], r[9])
        h = MODULE_M / 2
        out.append((r[1] - along[0] * h, r[2] - along[1] * h, r[1] + along[0] * h, r[2] + along[1] * h))
    return np.asarray(out, np.float64).reshape(-1, 4)


SE_KMH = 70.0            # Sweden: a rural primary, secondary or tertiary at this or more is a 2+1 road's carriageway
                         # too (Overpass, 2026-11-02: 1590 km of primary and 480 km of the other two, by 1 / 2 lanes)
FR_EXPRESSWAY_KMH = 70.0  # a lower-class road needs both detected dual carriageways and an expressway-like speed
FR_SPLIT_DROP_M = 1.4     # minimum difference between the two running surfaces
FR_SHOULDER_M = .60        # rail position outside the pavement
FR_MIN_SHOULDER_M = .25    # closest supported median rail permitted outside the pavement
FR_EDGE_REFERENCE_M = .40  # probe just inside the pavement for the running surface
FR_CENTRE_STEP_M = .75     # terrain outside both road levels by this much lacks a usable center line


def flags_of(spec, deck=False, country=None):
    """medians.rs's flags of a carriageway: bit 0 a candidate (a motorway / trunk one-way carriageway that is no ramp
    and no street with sidewalks; qualifying lower classes in France and Sweden too), 1 a ramp, 2 travel against its
    geometry, 3 urban, 4 WIDE_LANES or more, 5 a motorway, 6 a bridge deck."""
    import roads as roadsmod
    classes = ("motorway", "trunk")
    kmh = spec.kmh or 0.0
    region = (country or "").upper()
    sweden = region == "SE"
    if sweden and (kmh >= roadsmod.NO_WALK_KMH or (kmh >= SE_KMH and not spec.urban)):
        classes += ("primary", "secondary", "tertiary")
    if region == "FR" and (kmh >= roadsmod.NO_WALK_KMH or (spec.median and kmh >= FR_EXPRESSWAY_KMH and not spec.urban)):
        classes += ("primary", "secondary")
    cand = (spec.cls in classes and bool(spec.oneway) and not spec.link
            and spec.kind in roadsmod.BUILT and not roadsmod.has_sidewalks(spec))
    wide = spec.lanes >= WIDE_LANES if spec.lanes else float(spec.width) >= WIDE_M
    return ((1 if cand else 0) | (2 if spec.link else 0) | (4 if (spec.dir or 1) < 0 else 0) |
            (8 if spec.urban and not (sweden and kmh >= roadsmod.NO_WALK_KMH) else 0) | (16 if wide else 0) | (32 if spec.cls == "motorway" else 0) | (64 if deck else 0))


def modules(roads_near, box, left_hand=False, country=None, mapped_rows=(), decks=(), bands=None, *, marker_radius=0.):
    """medians.rs median_modules' (k, 11) for the ground carriageways roads_near ((fid, spec, centreline (k, >= 2),
    ...)) and the bridge decks ((fid, spec, xy (k, 2), z (k,), ...): BridgeProfiles.parts)."""
    lines = [(item[0], item[1], np.asarray(item[2], np.float64)[:, :2], None, None) for item in roads_near]
    auxiliary = {fid: type(sp) for fid, sp, *_ in roads_near if getattr(sp, "outside_lane", False)}
    evidence = {}
    if (country or '').upper() == 'FR' and decks:
        import frmedians
        evidence = {fid: sp for fid, sp, *_ in roads_near if isinstance(sp, frmedians.CorridorSpec)}
        inherit = frmedians.deck_auxiliary([(fid, sp, np.c_[xy, z], lon) for fid, sp, xy, z, lon in decks])
        auxiliary.update((fid, type(sp)) for fid, sp in inherit.items())
    for fid, sp, xy, z, *_ in decks:
        if fid in auxiliary:
            sp = auxiliary[fid](*sp)
        if fid in evidence:
            source = evidence[fid]
            if isinstance(source, frmedians.CompactThree) and sp.lanes == 3 and sp.width >= 12.7:
                sp = frmedians.CompactThree(*sp)
            sp = frmedians.deck_evidence(sp, source)
        lines.append((fid, sp, np.asarray(xy, np.float64)[:, :2], np.asarray(z, np.float64), None))
    reach = FR_SEARCH_M if (country or '').upper() == 'FR' else MAX_GAP_M
    return _modules(lines, box, left_hand, country, mapped_rows, bands, reach, MODULE_M, marker_radius=marker_radius)


def _modules(lines, box, left_hand, country, mapped_rows, bands, max_gap, step, *, marker_radius=0.):
    """Marshal a native median pass. A supplied protected width selects the separate French link pass,
    in which only the paired links qualify and through carriageways remain junction obstacles.
    marker_radius requests *candidates only*: the full protection planner with the narrower
    probe. Column 8 is then the maximum clear reserve, never a Forest row spread."""
    import roads as roadsmod
    import roadmesh
    french = (country or "").upper() == "FR"
    if french:
        import frmedians
        import franceroads
        # Decks with overlapping inferred shoulders need the same clearance
        # treatment as ground pairs. Unpaired deck specs lack that estimate
        # at some source splits. Query the actual deck ribbons there.
        slab_edges = None
        eligible, incompatible = [], []
    pts, zs, off, half, flags, keys, allow = [], [], [0], [], [], [], []
    for index, (fid, spec, xy, z, protected) in enumerate(lines):
        if len(xy) < 2 or spec is None:
            continue
        f = flags_of(spec, z is not None, country)
        if french and getattr(spec, 'restricted', False):
            f &= ~1
        elif french and getattr(spec, 'express', False) and spec.oneway and not spec.link and not roadsmod.has_sidewalks(spec):
            f |= 1
        if protected is not None:
            f = (f & ~1) | int(protected > 0.)
        if bands and f & 1 and z is None and bands.intersects(xy, spec.width / 2 + max_gap):
            f &= ~1  # Keep this carriageway as an obstacle to other runs.
        if french and spec.link and not left_hand and protected is None and z is None:
            f |= getattr(spec, 'external_join', 0)
        if french and f & 1:
            # Existence of *some* compatible road in the tile cannot authorise
            # pairing against the actual nearest, incompatible carriageway.
            # Keep those roads as obstacles and exclude just the pair.
            for j, peer in eligible:
                if not frmedians.compatible(spec, peer):
                    incompatible.extend([j, len(flags)])
            eligible.append((len(flags), spec))
            if protected and getattr(spec, 'split_branch', False):
                f |= 128
        pts.append(xy)
        zs.append(np.zeros(len(xy)) if z is None else z.reshape(-1))
        off.append(off[-1] + len(xy))
        margin = float(protected or spec.width) / 2
        shoulder = 0.
        paint = spec._replace(france=True) if french and z is not None else spec
        if (french and f & 1 and protected is None and franceroads.enabled(paint)
                and (franceroads.motorway_mainline(paint) or franceroads.narrow_expressway(paint)
                     or getattr(paint, 'compact_three', False))):
            # A divided highway can have overlapping synthetic shoulders. The native
            # planner needs the deck's real edge to test whether the slab is
            # joined, but only the running lanes + inner stripe for traffic
            # clearance. Keep those two measurements separate.
            running = franceroads.paint_layout(paint)[0] / 2 - franceroads.expressway_shift(paint) + .20
            overlap = spec.median is not None and spec.median < spec.width + 1.
            if z is not None and spec.median is None and margin > running:
                if slab_edges is None:
                    slab_edges = roadsmod._Segs({j: (p, sp.width / 2) for j, (_, sp, p, heights, _) in enumerate(lines)
                                                 if sp and heights is not None and flags_of(sp, True, country) & 1})
                overlap = slab_edges.near(xy, margin + 1., skip=index).any()
            if z is None or overlap:
                margin = max(margin - 1.50, running)
            if getattr(paint, "balance_inner", False):
                margin = running
            if getattr(paint, "outside_lane", False):
                margin = 5.50  # retain the two-lane approach's inner shoulder
            shoulder = max(0., margin - running)
        half.append(margin)
        flags.append(f)
        key = _key(fid, xy, (spec.dir or 1) if french and f & 1 else 0)
        if protected:
            # One signed approach can face two overlapping merging sources.
            # Let the unique approach own the run and the native nearest-partner
            # test select its continuous opposite face once per station.
            owner = getattr(spec, 'signed_cut', None) or getattr(spec, 'handoff', None)
            key = (key >> 1) + (-(1 << 62) if owner else 1 << 62)
        keys.append(key)
        # The French lane markings can run nearly to the pavement edge.
        if french and f & 1:
            allow.append(shoulder - .05)   # DBA base is 60 cm vs 50 cm for the stock Jersey.
        else:
            allow.append(max(EDGE_ALLOW_M, roadsmod.edge_margin(spec) - SHOULDER_KEEP_M) if f & 1 else 0.0)
    if not any(f & 1 for f in flags):
        return np.zeros((0, 11), np.float64)
    params = [0.0 if left_hand else 1.0, max_gap, OPENING_M, MAPPED_REACH_M, step, roadmesh.MEDIAN_JOIN_M]
    if french:
        params.extend([1., marker_radius, *incompatible])
    fast.require(99, "median_modules")
    return np.asarray(fast._ef.median_modules(
        np.ascontiguousarray(np.concatenate(pts), np.float64), np.ascontiguousarray(np.concatenate(zs), np.float64),
        np.asarray(off, np.int64),
        np.asarray(half, np.float64), np.asarray(flags, np.int32), np.asarray(keys, np.int64),
        np.asarray(allow, np.float64), np.ascontiguousarray(_mapped_segments(mapped_rows)),
        np.asarray(style(country), np.float64).reshape(-1, 6),
        params,
        [float(v) for v in box]), np.float64)


def widened_segments(points, widths, nominal):
    """Additional pavement at a taper only. Native clearance already covers the rest."""
    wide = np.maximum(widths[:-1], widths[1:])
    edges = np.flatnonzero(np.diff(np.r_[False, wide > nominal + .01, False]))
    for lo, hi in edges.reshape(-1, 2):
        yield wide[lo:hi] / 2., points[lo:hi+1, :2]


def _clear_widened(mods, widened, diagnostics=None, *, french=False):
    """Keep the full object clear of ground pavement at width transitions."""
    from furniture import RoadClearance

    clearance = RoadClearance(widened)._fast
    fallback = {tuple(r["centre_xy"]): r for r in diagnostics or () if r["outcome"] == "centre_candidate"}
    keep = np.ones(len(mods), dtype=bool)
    # Screen the actual 50 cm Jersey here. The wider French substitute
    # has its own test at the final Forest transform in frmedians.localize.
    for i, m in enumerate(mods):
        if np.isfinite(m[9]):  # deck heights and openings are checked by the native median planner
            continue
        dx, dy = m[4:6] - m[2:4]
        x, y = (m[2:4] + m[4:6]) / 2.
        length = max(MODULE_M, dnp.hypot(dx, dy)) / 2.
        width = .25 if m[0] == JERSEY else m[8] + .2
        if french and m[0] == JERSEY and m[7] > .5:
            width += .01  # anti-flicker offset of the overlapping filler
        extent = np.array([[-length, -width, 0., length, width, 0.]])
        # Preserve a centimetre of numerical slack at a fitted taper.
        # Quantised pivots and rotations must not turn a nominal sub-mm
        # clearance into a physical overlap.
        margin = .01 if french and m[0] == JERSEY else 0.
        keep[i] = clearance.clear(x, y, 0., dmath.atan2(dy, dx), extent, margin, 0.)
        if fallback and not keep[i] and (x, y) in fallback:
            fallback[x, y].update(outcome="unresolved", reason="widened")
    return mods[keep]


def _edge_widths(line, half, widened):
    """Use a source taper's own pavement envelope before ground fitting.

    Segment endpoints must match the same source line. Independent crossings,
    access mouths and overlapping roads remain clearance obstacles. Keep
    the original width if the edge is asymmetric or has no matched spans.
    """
    offsets = np.full(len(line), float(half))
    if widened:
        points = {tuple(p): i for i,p in enumerate(line[:, :2])}
        for widths, xy in widened:
            if len(xy)<2 or tuple(xy[0,:2]) not in points:
                continue
            i = points[tuple(xy[0,:2])]
            j = i + len(xy)
            if j > len(line) or not np.array_equal(line[i:j,:2],xy[:,:2]):
                continue
            offsets[i:j-1] = np.maximum(offsets[i:j-1], widths)
            offsets[i+1:j] = np.maximum(offsets[i+1:j], widths)
    return offsets


def fitted_road_edge(line, half, side, widened, setback=0.):
    """Follow the actual pavement before placing a shoulder or an outside rail."""
    import roads
    return roads.offset_polyline(line, side * (_edge_widths(line, half, widened) + setback))


def _french_inner_shoulders(roads_near, box, left_hand, widened=()):
    """Return segments of median-facing pavement edges and their outward normals."""
    import franceroads
    import roads

    x0, y0, x1, y1 = box
    pad = FR_SEARCH_M + MODULE_M
    lo, hi = np.array([x0 - pad, y0 - pad]), np.array([x1 + pad, y1 + pad])
    edges = []
    for index, (_fid, spec, line, *_) in enumerate(roads_near):
        if spec is None or not flags_of(spec, country="FR") & 1:
            continue
        line = np.asarray(line, np.float64)
        if len(line) < 2:
            continue
        side = (-1. if left_hand else 1.) * (spec.dir or 1)
        half = spec.width / 2.
        widths = _edge_widths(line, half, widened)
        edge = roads.offset_polyline(line[:, :2], side * widths)
        a, b = edge[:-1], edge[1:]
        d = b - a
        length = dnp.hypot(*d.T)
        keep = ((np.minimum(a, b) <= hi) & (np.maximum(a, b) >= lo)).all(1) & (length > .01)
        if keep.any():
            a, d, length = a[keep], d[keep], length[keep]
            u = d / length[:, None]
            normal = side * np.c_[-u[:, 1], u[:, 0]]
            extra = widths - half if franceroads.enabled(spec) else np.zeros_like(widths)
            edges.append(np.column_stack((a, u, normal, length, np.full(len(a), index),
                                          extra[:-1][keep], extra[1:][keep])))
    return np.concatenate(edges) if edges else np.empty((0, 10))


def _fit_taper_centres(mods, ids, ends, projected, bounds, edge_ids, roads_near):
    """Re-centre a verified ground pair where a one-sided taper consumes its former median.

    Keep the native longitudinal stations, including the end filler. Require room for
    the entire rigid model between the actual paved edges and preserve access openings.
    The usual ground, mapped, custom, widening and ownership checks still run afterwards.
    """
    from furniture import RoadClearance
    from roads import BUILT

    changed = (bounds[edge_ids, 8:] > .01).any((1, 2))
    if not changed.any():
        return
    delta = ends[:, 1] - ends[:, 0]
    normal = np.c_[-delta[:, 1], delta[:, 0]] / np.maximum(dnp.norm(delta, axis=1)[:, None], 1e-9)
    sides = ((projected - ends[:, None]) * normal[:, None, None]).sum(3)
    gap = sides[:, 1] - sides[:, 0]
    shift = sides.mean(1)
    half = np.where(mods[ids, 0] == JERSEY, .32, mods[ids, 8]+.21)
    fit = (changed & (gap.min(1) > 2.*half) & (gap.max(1) < FR_DUAL_M)
           & (np.abs(shift).max(1) <= 2.) & (np.abs(shift[:, 0]-shift[:, 1]) < .30))
    if not fit.any():
        return
    paved = [(sp.width/2. + (0. if flags_of(sp, country='FR') & 1 else OPENING_M), np.asarray(path)[:, :2])
             for _, sp, path, *_ in roads_near if sp and sp.kind in BUILT and len(path) > 1]
    clearance = RoadClearance(paved)._fast
    for i in np.flatnonzero(fit):
        target = ends[i] + normal[i] * shift[i, :, None]
        dx, dy = target[1] - target[0]
        h = max(MODULE_M, dnp.hypot(dx, dy)) / 2.
        footprint = np.array([[-h, -half[i], 0., h, half[i], 0.]])
        if clearance.clear(*target.mean(0), 0., dmath.atan2(dy, dx), footprint, 0., 0.):
            ends[i] = target
            mods[ids[i], 2:6] = target.ravel()


def _split_french_medians(frame, roads_near, box, elev, mods, left_hand, mapped, widened, french_ground=None,
                          diagnostics=None):
    """Fit one independently supported rail to each carriageway where the median is a bank."""
    from droprails import _ground, _row
    from euguardrails import fit_french_verge, RAIL_LEVEL_TOLERANCE_M, RAIL_FOOT_TOLERANCE_M
    from furniture import RoadClearance
    from geotiles import box_owns
    from roads import BUILT, _Segs

    def ground(points):
        return french_ground(points) if french_ground is not None else _ground(frame, elev, points)

    ids = np.flatnonzero(~np.isfinite(mods[:, 9]) & ~np.isfinite(mods[:, 10]))
    if not len(ids):
        return mods, []
    bounds = _french_inner_shoulders(roads_near, box, left_hand, widened)
    if len(bounds) < 2:
        return mods, []
    a, u, out, length = bounds[:, :2], bounds[:, 2:4], bounds[:, 4:6], bounds[:, 6]
    tapers = (bounds[:, 8:] > .01).any()
    result_ids, edge_ids = [], []
    # Keep intermediate arrays bounded where many expressways share a tile.
    for group in np.array_split(ids, (len(ids) + 127) // 128):
        mid = (mods[group, 2:4] + mods[group, 4:6]) / 2.
        heading = mods[group, 4:6] - mods[group, 2:4]
        heading /= np.maximum(dnp.hypot(*heading.T), 1e-9)[:, None]
        left = np.c_[-heading[:, 1], heading[:, 0]]
        v = mid[:, None, :] - a
        along = (v * u).sum(2)
        reach = np.clip(along, 0., length)
        delta = reach[..., None] * u - v
        if tapers:
            # Identify the same sides as the native nominal-width planner, even
            # if an expanded edge now lies beyond its original module centre.
            extra = bounds[:, 8] + (bounds[:, 9] - bounds[:, 8]) * (reach / length)
            delta -= extra[..., None] * out
        distance = dnp.norm(delta, axis=2)
        lateral = (delta * left[:, None]).sum(2)
        valid = ((distance < FR_SEARCH_M / 2. + 1.) & (np.abs(dnp.matmul(heading, u.T)) > .88)
                 & ((delta * out).sum(2) < .07) & (along >= -1.) & (along <= length + 1.))
        score = np.where(valid, distance, np.inf)
        indices = np.arange(len(group))
        side_scores = np.where(lateral[:, None] * np.array([-1., 1.])[None, :, None] > .05, score[:, None], np.inf)
        sides = side_scores.argmin(2)
        good = np.isfinite(side_scores[indices[:, None], np.arange(2), sides]).all(1)
        result_ids.extend(group[good])
        edge_ids.extend(sides[good])
    if not result_ids:
        return mods, []
    ids = np.asarray(result_ids)
    edge_ids = np.asarray(edge_ids)
    import frmedians
    pairs, inverse = np.unique(bounds[edge_ids,7].astype(int), axis=0, return_inverse=True)
    matches = np.array([frmedians.compatible(roads_near[i][1], roads_near[j][1])
                        for i,j in pairs])[inverse.ravel()]
    keep = np.ones(len(mods), bool)
    keep[ids[~matches]] = False
    ids, edge_ids = ids[matches], edge_ids[matches]
    if not len(ids):
        return mods[keep], []
    ends = mods[ids, 2:6].reshape(-1, 2, 2)
    # Project both ends onto each road's own inner edge before choosing the support level.
    delta = ends[:, None, :, :] - a[edge_ids, None]
    projected = a[edge_ids, None] + ((delta * u[edge_ids, None]).sum(3)[..., None] * u[edge_ids, None])
    if tapers:
        _fit_taper_centres(mods, ids, ends, projected, bounds, edge_ids, roads_near)
    outward = out[edge_ids, None]
    gap = dnp.norm((projected[:, 0] - projected[:, 1]), axis=2).min(1)
    # A ravine can also cross between two level carriageways. Using its terrain for the center barrier would
    # run the barrier down the ravine even though it protects neither road.
    centre_span = np.concatenate((ends, ends.mean(1, keepdims=True)), axis=1)
    reference = projected - outward * FR_EDGE_REFERENCE_M
    reference = np.concatenate((reference, reference.mean(2, keepdims=True)), axis=2)
    samples = np.concatenate((reference.reshape(-1, 6, 2), centre_span), axis=1)
    levels = ground(samples.reshape(-1, 2)).reshape(-1, 9)
    centre_ground, road_span = levels[:, 6:], levels[:, :6].reshape(-1, 2, 3)
    centre_step = ((centre_ground < road_span.min(1) - FR_CENTRE_STEP_M) |
                   (centre_ground > road_span.max(1) + FR_CENTRE_STEP_M)).any(1)
    bank = ((np.abs(road_span[:, 0] - road_span[:, 1]).min(1) >= FR_SPLIT_DROP_M) | centre_step)
    bank |= gap >= FR_DUAL_M
    bank &= np.isfinite(road_span).all((1, 2))
    if not bank.any():
        return mods[keep], []
    # Never use the terrain at the foot of a bank to protect an elevated
    # carriageway. On wide, level reservations the central native run is
    # still usable if both verge positions fail the later clearance checks.
    chord = centre_ground[:, :2].mean(1)
    backed = ((np.abs(centre_ground[:, None] - road_span) <= RAIL_LEVEL_TOLERANCE_M).all((1, 2))
              & (np.abs(chord - centre_ground[:, 2]) <= RAIL_FOOT_TOLERANCE_M))[bank]
    ids, projected, outward, road_span, gap = (data[bank] for data in (ids, projected, outward, road_span, gap))
    count = len(ids)
    offset = np.minimum(FR_SHOULDER_M, gap * .3)
    supports = projected + outward * offset[:, None, None, None]
    footprint = np.concatenate((supports.mean(2, keepdims=True), supports), axis=2).reshape(-1, 3, 2)
    heights = ground(footprint.reshape(-1, 2)).reshape(-1, 3)
    samples = np.concatenate((footprint, heights[..., None]), axis=2)
    normals = np.column_stack((outward.reshape(-1, 2), np.zeros(2 * count)))
    fitted, heights, supported = fit_french_verge(samples, heights, normals, lambda p: ground(p[:, :2]),
                                                  np.repeat(offset, 2), min_offset=FR_MIN_SHOULDER_M)
    fitted = fitted[..., :2].reshape(count, 2, 3, 2)
    heights = heights.reshape(count, 2, 3)
    midpoints, supports = fitted[:, :, 0], fitted[:, :, 1:]
    pavement = _Segs({i: (p[:, :2], float(sp.width) / 2.) for i, (_, sp, p, *_) in enumerate(roads_near)
                      if sp is not None and len(p) >= 2 and sp.kind in BUILT})
    clear = supported.reshape(count, 2) & ~pavement.near(fitted.reshape(-1, 2), .17).reshape(count, 2, 3).any(2)
    # If there is room for only one rail, keep the one protecting the drop.
    level = road_span.mean(2)
    clear &= (gap[:, None] >= 1.15) | (level >= level[:, ::-1])
    widened = RoadClearance(widened)._fast if widened else None
    owned = box_owns(box, midpoints[..., 0], midpoints[..., 1])
    if len(mapped):
        # The replacement may be many metres from the centre. Match the
        # final rail footprint at its fitted height, as for the centre run.
        verges = np.zeros((count * 2, 11))
        verges[:, 2:6] = supports.reshape(-1, 4)
        verges[:, 9:11] = heights[:, :, 1:].reshape(-1, 2)
        owned &= ~_mapped_mask(verges, mapped, ground, .8).reshape(count, 2)
    rows = []
    span_box = np.array([[-MODULE_M / 2, -.18, 0., MODULE_M / 2, .18, 0.]])
    for i, j in zip(*np.nonzero(clear)):
        p, q = supports[i, j]
        zm, z0, z1 = heights[i, j]
        mid = midpoints[i, j]
        dx, dy = q - p
        if widened is not None and not widened.clear(*mid, 0., dmath.atan2(dy, dx), span_box, 0., 0.):
            clear[i, j] = False
            continue
        if not owned[i, j]:
            continue  # owned by a mapped rail or the neighbouring tile
        if dnp.dot(np.array([-dy, dx]), outward[i, j, 0]) < 0.:
            p, q, z0, z1 = q, p, z1, z0
        row = _row(0, mid, p, q, z0, z1, zm, mods[ids[i], 6])
        # Constrained split-level edge. The flat back faces the bank and
        # the sloping face (+X) faces traffic. GBA runs along its Y axis.
        if gap[i] < 4. and offset[i] >= .4:
            import guardrails
            import euguardrails
            if euguardrails.enabled() and euguardrails.country_at(frame, row[1:4]) == 'FR':
                row[0], row[6] = guardrails.G_GBA, .81
                row[8:14] = [-v for v in row[11:14]] + row[8:11]
        rows.append(row)
    keep[ids] = backed & ~clear.any(1)
    if diagnostics is not None:
        mid = (mods[ids, 2:4] + mods[ids, 4:6]) / 2.
        for i in np.flatnonzero(box_owns(box, *mid.T) & ~clear.all(1)):
            diagnostics.append(dict(centre_xy=mid[i].tolist(), verge_covered=clear[i].tolist(),
                                    supported=supported.reshape(count, 2)[i].tolist(),
                                    outcome="centre_candidate" if keep[ids[i]] else
                                    "single_verge" if clear[i].any() else "unresolved"))
    return mods[keep], rows


def tile_rows(frame, roads_near, box, elev, left_hand=False, country=None, mapped_rows=(), decks=(), custom=(),
              widened=None, *, french_ground=None, diagnostics=None):
    """Forest rows (guardrails.forest_rows' layout and GROUPS) of the median barriers in road tile box (x0, y0, x1,
    y1): roads_near the tile's ground carriageways (roads.build_tile roads_out: (fid, spec, centreline (k, 3), lon)),
    decks its bridges' (BridgeProfiles.parts: (fid, spec, xy, z, lon)), elev(lat, lon) the ground, mapped_rows the
    tile's mapped barrier rows (none of ours along them). A diagnostics list receives the outcome where
    a split cannot provide both rails. Centre candidates can still be owned by a mapped barrier."""
    french = (country or "").upper() == "FR"
    search = box
    if french:
        import frmedians
        if not frmedians.INFER:
            return []
        x0, y0, x1, y1 = box
        pad = FR_SEARCH_M / 2. + MODULE_M
        search = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    mods = modules(roads_near, search, left_hand, country, () if french else mapped_rows, decks,
                   getattr(elev, "content_bands", None))
    split = []
    if french and len(mods):
        from geotiles import box_owns

        frmedians.stitch(mods)
        mods, split = _split_french_medians(frame, roads_near, box, elev, mods, left_hand, mapped_rows, widened,
                                            french_ground, diagnostics)
        mid = (mods[:, 2:4] + mods[:, 4:6]) / 2.
        mods = mods[box_owns(box, *mid.T)]
        if len(mapped_rows) and len(mods):
            from droprails import _ground
            probe = french_ground if french_ground is not None else lambda xy: _ground(frame, elev, xy)
            mods = mods[~_mapped_mask(mods, mapped_rows, probe)]
    if widened and len(mods):
        mods = _clear_widened(mods, widened, diagnostics, french=french)
    if custom:
        import medianbarriers
        mods = medianbarriers.native_modules(mods, custom)
    if french and not left_hand:
        split.extend(frmedians.shared_rows(frame, roads_near, decks, box, elev, mapped_rows, widened, french_ground))
        split.extend(frmedians.connector_rows(frame, roads_near, box, elev, mapped_rows, widened,
                                              french_ground, decks=decks))
    if not len(mods):
        return np.round(_prioritize(split), 4).tolist() if split else []
    ends = np.concatenate([mods[:, 2:4], mods[:, 4:6]])
    z = np.concatenate([mods[:, 9], mods[:, 10]])           # (a deck's own height)
    ground = ~np.isfinite(z)
    if ground.any():
        if french and french_ground is not None:
            z[ground] = french_ground(ends[ground])
        else:
            la, lo, _ = frame.enu_to_geodetic(ends[ground, 0], ends[ground, 1], np.zeros(int(ground.sum()), np.float64))
            z[ground] = np.asarray(frame.geodetic_to_enu(la, lo, np.asarray(elev(la, lo), np.float64))[2], np.float64)
    n = len(mods)
    rows = np.asarray(fast._ef.median_rows(np.ascontiguousarray(mods), np.ascontiguousarray(z[:n]),
                                          np.ascontiguousarray(z[n:])), np.float64)
    if split:
        rows = np.concatenate((rows, np.asarray(split)))
    if french:
        # Keep the center barrier continuous before verge rails consume the road tile's distance-scaled item budget.
        # Preserve independent ranks if there are enough median modules alone to reach the cap.
        rows = _prioritize(rows)
    return np.round(rows, 4).tolist()


def _prioritize(rows):
    rows = np.asarray(rows, np.float64)
    rows[:, 7] = -1. + .25 * rows[:, 7]
    return rows

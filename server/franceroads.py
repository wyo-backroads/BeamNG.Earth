"""Opt-in French road scenery (BNE_FR_ROADS=on).

Mapped widths/lane rules win. Unmapped rural widths, edge paint and bend
restrictions are scenery estimates, not surveyed road markings or traffic law.
The flag is read at process start and included by revisit.code_key in caches.
"""
import math
import os

import numpy as np
import dmath
import dnp

ON = os.environ.get("BNE_FR_ROADS", "off").lower() in {"on", "1", "true"}
VERSION = "fr-roads-signs-v12-gardens"
PAINT_MATERIAL = "line_bne_fr_white"
RURAL_WIDTH = {"primary": 7.0, "secondary": 6.0, "tertiary": 5.0,
               "unclassified": 4.5, "residential": 5.0, "service": 3.5}
THROUGH_CLASSES = {"trunk", "primary", "secondary", "tertiary", "unclassified"}
BASELINE_TWO_WAY = THROUGH_CLASSES | {"residential"}
T1, TP1, T3, T2, TP3, T4 = (3., 10.), (1.5, 5.), (3., 1.33), (3., 3.5), (20., 6.), (39., 13.)
MEDIAN_PAVEMENT_M_PER_LANE = 3.9
MEDIAN_PAVEMENT_MAX_TRIM_M = 2.0

# Appearance reference supplied by Alexandre for the forest road north of
# Haguenau (old D27, now D927). Scope is one identified OSM way, not all roads.
# The photos establish a mixed line without verges, not every change of passing
# permission along its length. This trial heading is therefore representative;
# explicit OSM restrictions always take precedence.
OBSERVED_MIXED = {15954261: 330.}


def require_native():
    """The prior tester also reported 699. Verify this build's kernels by name."""
    if not ON:
        return
    import fast

    missing = [name for name in ('allocated_lanes', 'connector_paths', 'median_modules', 'fr_rail_profile',
                                 'guide_sight', 'curve_runs', 'diagram_stations', 'ring_exclusions',
                                 'pier_prisms_clear', 'ground_probes', 'freight_slots',
                                 'rail_abandoned_mask', 'orchard_candidates',
                                 'sign_stack', 'road_warning_events', 'cliff_bank_levels',
                                 'cliff_continuity', 'cliff_scarps', 'cliff_crest_support',
                                 'cliff_foundations', 'cliff_supported_face', 'cliff_road_toes',
                                 'GardenLayout', 'boundary_fit', 'boundary_metres', 'boundary_mesh',
                                 'fr_drop_stations', 'fr_drop_profiles', 'FrPathIndex', 'frpath_hits', 'frpath_deck',
                                 'landscape_bands', 'landscape_cover', 'cover_roots', 'cover_select')
               if not callable(getattr(fast._ef, name, None))]
    # Several releases share the same kernel version. Reject an older ABI
    # before a worker silently omits a face or fails during terrain painting.
    for name, args in (('natural_trees', ('audit',)),
                       ('cliff_cut_select', ('source', 'minor')),
                       ('cliff_transition_surface', ('curved',)),
                       ('sea_cell_lookup', ('bank_heights', 'bank_range')),
                       ('landcover_classify', ('bank_soil',))):
        fn = getattr(fast._ef, name, None)
        signature = getattr(fn, '__text_signature__', '') or ''
        if not callable(fn) or not all(arg + '=' in signature for arg in args):
            missing.append(name)
    if missing:
        raise fast.NativeMissing('French roads need the matching earthfast module. Missing '
                                 + ', '.join(missing) + '. ' + fast.REBUILD + fast._loaded())


def observed_lane_tags(feats, i, tags):
    import osmtags
    tags = dict(tags or {})
    if not ON or any(k.startswith("overtaking") or k == "divider" for k in tags):
        return tags or None
    col = feats.attrs.get("src_record")
    way = osmtags.way_id(str(col[i])) if col is not None else None
    if way not in OBSERVED_MIXED:
        return tags or None
    a = feats.coord_off[feats.ring_off[feats.part_off[i]]]
    b = feats.coord_off[feats.ring_off[feats.part_off[i + 1]]]
    ll = np.asarray(feats.lonlat[a:b])
    if len(ll) < 2:
        return tags or None
    delta = ll[-1] - ll[0]
    delta[0] *= dmath.cos(math.radians(float(ll[:, 1].mean())))
    if dnp.norm(delta) < 1e-10:
        return tags or None
    bearing = math.radians(OBSERVED_MIXED[way])
    forward = float(dnp.matmul(delta, np.array([dmath.sin(bearing), dmath.cos(bearing)]))) > 0
    tags["overtaking:forward"] = "no" if forward else "yes"
    tags["overtaking:backward"] = "yes" if forward else "no"
    tags["_fr_edge"] = "no"
    return tags


def french_feature(feats, i):
    """Conservative whole-feature gate, using its geography, never an airport.

    Border-crossing/unknown features keep upstream geometry and paint. Testing
    vertices and segment midpoints also catches a road crossing a narrow enclave.
    """
    import countrybounds
    a = feats.coord_off[feats.ring_off[feats.part_off[i]]]
    b = feats.coord_off[feats.ring_off[feats.part_off[i + 1]]]
    ll = np.asarray(feats.lonlat[a:b])
    if len(ll) < 2 or not np.isfinite(ll).all():
        return False
    # Metropolitan France only; overseas territories keep their own codes.
    if not ((ll[:, 0] > -5.3) & (ll[:, 0] < 9.8) & (ll[:, 1] > 41.3) & (ll[:, 1] < 51.2)).all():
        return False
    idx = countrybounds.bundled()
    points = np.vstack([ll, (ll[:-1] + ll[1:]) / 2])
    try:
        return all(code == "FR" for code in idx.codes_at(points[:, ::-1]))
    except (TypeError, ValueError):
        return False


def _median_pavement_width(feats, i, spec):
    """Reclaim excess inferred asphalt where named paired highways run close together."""
    if (spec.cls not in {"motorway", "trunk"} or spec.link or spec.mountain or not spec.oneway
            or not spec.median or spec.median - spec.width > 1.0 or (spec.lanes or 0) < 3):
        return spec.width
    width = max(spec.lanes * MEDIAN_PAVEMENT_M_PER_LANE, spec.width - MEDIAN_PAVEMENT_MAX_TRIM_M)
    if width >= spec.width:
        return spec.width
    parts = feats.parts(i)
    if len(parts) != 1 or len(parts[0]) != 1:
        return spec.width
    ll = parts[0][0]
    steps = np.diff(ll, axis=0) * [dmath.cos(math.radians(float(ll[:, 1].mean()))), 1.]
    direct = steps.sum(0)
    length = dnp.norm(steps, axis=1)
    along = dnp.matmul(steps, direct)
    if dnp.norm(direct) == 0. or (along < .82 * length * dnp.norm(direct)).any():
        return spec.width
    return width


def adjust_specs(feats, specs, *, fitted_widths=None):
    import roads
    if not ON:
        return specs
    out = list(specs)
    unmeasured = set()
    inferred_width = feats.attrs.get('inferred_width')
    for i, sp in enumerate(out):
        if sp is None or sp.kind != "paved" or not french_feature(feats, i):
            continue
        sp = sp._replace(france=True)
        mapped = roads.mapped_rule_width(feats, i)
        if mapped is None:
            mapped = roads.mapped_osm_width(feats, i, *roads.OSM_WIDTH_M)
        if mapped is None or (sp.cls == 'busway' and inferred_width is not None and inferred_width[i]):
            unmeasured.add(i)
            sp = sp._replace(width=_median_pavement_width(feats, i, sp))
        if (not sp.urban and not sp.link and not sp.median and not getattr(sp, "mountain", False)
                and not roads.is_ring(feats, i)
                and sp.cls in RURAL_WIDTH and mapped is None):
            if sp.lanes:
                # Two mapped lanes describe traffic directions, not a measured
                # six-metre width: narrow French roads can have two small lanes.
                width = RURAL_WIDTH[sp.cls] if int(sp.lanes) == 2 and not sp.oneway else \
                    max(3.0, int(sp.lanes) * 3.0)
            else:
                width = 3.5 if sp.oneway else RURAL_WIDTH[sp.cls]
            sp = sp._replace(width=width)
        out[i] = sp
    if unmeasured:
        import frbuscorridors
        import frroundaboutwidths

        frbuscorridors.fit(feats, out, unmeasured)
        fitted = frroundaboutwidths.fit(feats, out, unmeasured)
        if fitted_widths is None:
            cap_roundabout_approaches(out, fitted)
        else:
            fitted_widths.update(fitted)
    return out


def cap_roundabout_approaches(specs, fitted):
    import frroundaboutwidths

    for i in fitted:
        sp = specs[i]
        specs[i] = sp._replace(width=min(sp.width, frroundaboutwidths.CONNECTOR_WIDTH_M), parking=False)


def enabled(spec):
    return ON and bool(getattr(spec, "france", False)) and not getattr(spec, "mountain", False)


def narrow(spec):
    residential_through = spec.cls == "residential" and (
        spec.kmh >= 50 if spec.kmh is not None else (spec.gap or 0.) >= 100.)
    return (not spec.urban and not spec.oneway and not spec.link and not spec.median
            and spec.kind == "paved" and 4.0 <= spec.width < 5.2
            and (spec.cls in {"primary", "secondary", "tertiary", "unclassified"} or residential_through))


def freeway_link(spec):
    return spec.link and spec.oneway and spec.cls in {"motorway", "trunk"}


def motorway_mainline(spec):
    return spec.cls == "motorway" and spec.oneway and not spec.link and spec.kind == "paved"


def narrow_expressway(spec):
    """A close, paired trunk with a two-lane section on each carriageway."""
    return (enabled(spec) and spec.cls == "trunk" and spec.oneway and not spec.link and spec.kind == "paved"
            and spec.lanes == 2 and not spec.urban and not spec.mountain
            and spec.median is not None and 0. < spec.median <= spec.width + 1.
            and (spec.kmh is None or spec.kmh >= 70.) and 7.5 <= spec.width <= 9.)


def outside_width(width):
    """A 3.5 m outside lane across the four-metre inferred asphalt taper."""
    return np.clip((np.asarray(width) - 14.) * .875, 0., 3.5)


def compact_three(spec):
    """Carry an inferred layout onto a matching, sufficiently wide deck only."""
    return getattr(spec, "compact_three", False) and spec.width >= 12.7 and spec.lanes == 3


def expressway_shift(spec):
    """Outward lane-grid shift on a constrained pair, retaining >=35 cm of outer shoulder."""
    if compact_three(spec):
        return .85
    if getattr(spec, "outside_lane", False):
        return 1.75 if spec.lanes == 3 else 0.
    return .15 if narrow_expressway(spec) else 0.


def edge_inset(spec):
    """French paint position shared by the running edge and the merge at its end."""
    import roads
    if freeway_link(spec) and getattr(spec, "running_width", None) and spec.lanes in (None, 1):
        # The adjacent opposite-flow ramp shares our inferred shoulder.
        # Paint and the clipping mask both use the checked running width.
        return max(.25, (spec.width - spec.running_width) * .5)
    if compact_three(spec):
        return (spec.width - 9.9)/2
    if getattr(spec, "outside_lane", False) and spec.lanes == 3:
        return 3.25
    if motorway_mainline(spec) or freeway_link(spec):
        return max(.25, roads.motorway_shoulder(spec))
    if narrow_expressway(spec):
        # Reserve the inner edge and the DBA's base while leaving at
        # least 3.25 m per through lane on a constrained carriageway.
        return min(.9, (spec.width - 2 * 3.25) * .5)
    return .25


def paint_layout(spec):
    """Lanes between the edge stripes, shared with gantry and toll placement."""
    import roads
    if compact_three(spec):
        return 9.9, 3
    if not (motorway_mainline(spec) or freeway_link(spec) or narrow_expressway(spec)):
        return roads.lane_layout(spec)
    # The generic French rural width includes the shoulder. Counting it
    # would invent lanes and put the dividers too close to the edges.
    drive = max(.5, spec.width - 2 * edge_inset(spec))
    lanes = int(spec.lanes) if spec.lanes else max(1, int(drive // roads.LANE_M))
    return drive, lanes


def edge_pattern(spec):
    """The outside line under IISR 114-4, or None where no edge is inferred."""
    if spec.kind != "paved":
        return None
    if freeway_link(spec):
        return TP3
    if motorway_mainline(spec):
        return T4
    if spec.urban or narrow(spec):
        return None
    if spec.cls == "motorway":
        return T4
    if spec.cls == "trunk" and spec.oneway:
        return T4
    if spec.cls in {"primary", "secondary", "trunk"} and spec.width >= 6.5:
        return T2
    return None


def single_lane_edge_pattern(spec, drive, lanes):
    """Broken edge guidance for an open through carriageway with a single traffic lane."""
    if (not spec.oneway or lanes != 1 or drive < 3.75 or spec.link
            or spec.cls not in THROUGH_CLASSES):
        return None
    if spec.kmh is not None:
        return T2 if spec.kmh >= 50 else None
    return T2 if not spec.urban and spec.cls in {"trunk", "primary", "secondary"} else None


def unit(spec):
    return .075 if spec.cls == "motorway" or freeway_link(spec) or spec.median or (spec.lanes or 0) >= 4 else \
        .06 if spec.cls in {"trunk", "primary"} else .05


def continuations(rows, lane_joins=None, merges=()):
    """Mutual straightest road ends; keep paint across an ordinary map split.

    Unlike the gravel-edge rule, crossing/T arms are not all continuations.
    Other junction arms still clip the markings normally.
    """
    import furniture
    result = set()
    for arms in furniture._arms(rows).values():
        best = {}
        for a in arms:
            options = [(float(dnp.matmul(a[2], b[2])), b[0]) for b in arms if a[0] != b[0]
                       and a[1].oneway == b[1].oneway
                       and (not a[1].oneway or furniture._outbound(a) != furniture._outbound(b))]
            if options:
                dot, other = min(options)
                if dot <= -dmath.cos(math.radians(20)):
                    best[a[0]] = other
        for a, b in best.items():
            if best.get(b) == a:
                result.add((a, b))
        if (lane_joins is not None and len(arms) == 2 and len(best) == 2
                and all(enabled(sp) and motorway_mainline(sp) and fid not in merges
                        for fid, sp, *_ in arms)):
            # A lane can end without any change to the asphalt width. In that
            # case the pavement taper alone cannot join the painted edges.
            widths = [sp.width - 2 * edge_inset(sp) for _, sp, *_ in arms]
            if abs(widths[0] - widths[1]) > .1:
                target = min(sum(widths) / 2., min(a[1].width for a in arms) - .5)
                for fid, sp, _, point, start, _ in arms:
                    lane_joins[fid, start, tuple(point[:2])] = target
    return result


def paint_widths(fid, spec, pts, ws, joins):
    """Ease the painted width only. Leave the road, AI and collision alone."""
    if not joins or not motorway_mainline(spec) or getattr(spec, "outside_lane", False):
        return ws
    import lanesections
    import roads

    width = spec.width if ws is None else np.asarray(ws)
    result = width
    for end in (0, -1):
        target = joins.get((fid, end == 0, tuple(pts[end, :2])))
        if target is None:
            continue
        correction = target + 2 * edge_inset(spec) - (spec.width if ws is None else ws[end])
        if abs(correction) < .01:
            continue
        ss = stations(pts)
        span = min(roads.TAPER_SHARE * ss[-1], max(roads.TAPER_M[0], 2 * abs(correction) * roads.TAPER_M_PER_M))
        reach = (span, 0.) if end == 0 else (0., span)
        result = result + correction * (1. - lanesections._ease(ss, ss[-1], reach, (0., 0.)))
    return ws if result is width else np.minimum(result, width + 2 * edge_inset(spec) - .5)


def stations(pts):
    return np.r_[0., np.cumsum(dnp.norm(np.diff(np.asarray(pts)[:, :2], axis=0), axis=1))]


def at(pts, s):
    """Position and horizontal forward tangent, with duplicate nodes removed."""
    p = np.asarray(pts, dtype=float)
    p = p[np.r_[True, dnp.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-6]]
    if len(p) < 2:
        return p[0].copy(), np.array([0., 1.])
    ss = stations(p)
    s = float(np.clip(s, 0., ss[-1]))
    i = min(int(np.searchsorted(ss, s, side="right")) - 1, len(p) - 2)
    t = (s - ss[i]) / (ss[i + 1] - ss[i])
    d = p[i + 1, :2] - p[i, :2]
    return p[i] * (1 - t) + p[i + 1] * t, d / dnp.norm(d)


def sample(pts, values):
    """Batch version of at, so long features cost O(vertices + samples)."""
    p = np.asarray(pts, float)
    p = p[np.r_[True, dnp.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-6]]
    values = np.asarray(values, float)
    if len(p) < 2:
        return np.tile(p[0], (len(values), 1)), np.tile([0., 1.], (len(values), 1))
    ss = stations(p)
    values = np.clip(values, 0., ss[-1])
    ii = np.clip(np.searchsorted(ss, values, side="right") - 1, 0, len(p) - 2)
    t = ((values - ss[ii]) / (ss[ii + 1] - ss[ii]))[:, None]
    q = p[ii] * (1 - t) + p[ii + 1] * t
    d = p[ii + 1, :2] - p[ii, :2]
    d /= dnp.norm(d, axis=1)[:, None]
    return q, d


def segment(pts, a, b):
    ss = stations(pts)
    return np.vstack([at(pts, a)[0], np.asarray(pts)[(ss > a) & (ss < b)], at(pts, b)[0]])


def bends(pts):
    """Pronounced bends, sampled on the whole road before any tile clipping.

    These are candidates, not a map of official dangerous-bend sign locations.
    Return (station m, signed turn radians); positive is left along the geometry.
    """
    length = stations(pts)[-1]
    ss = np.arange(30., length - 30., 10.)
    a, _ = sample(pts, ss - 30.)
    p, _ = sample(pts, ss)
    b, _ = sample(pts, ss + 30.)
    u, v = p[:, :2] - a[:, :2], b[:, :2] - p[:, :2]
    turns = dnp.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], np.sum(u * v, axis=1))
    keep = (np.minimum(dnp.norm(u, axis=1), dnp.norm(v, axis=1)) >= 10) & (np.abs(turns) >= math.radians(25))
    candidates = list(zip(ss[keep].tolist(), turns[keep].tolist()))
    # Keep the strongest sample of each bend; no row of signs on one curve.
    groups = []
    for event in candidates:
        if groups and event[0] - groups[-1][-1][0] <= 40 and event[1] * groups[-1][-1][1] > 0:
            groups[-1].append(event)
        else:
            groups.append([event])
    return [max(g, key=lambda e: abs(e[1])) for g in groups]


def mre_polygons(pts):
    """IISR D9 MRE: 10 cm half-width, 25 cm sides, 8 cm step, 120° angle.

    Two parallelograms per mark, 15 m apart. Their true 20 cm width is preserved
    through clipping and mesh export; these are not a stretched dash texture.
    """
    length = stations(pts)[-1]
    shear = .1 / math.sqrt(3)
    positions, directions = sample(pts, np.arange(7.5, length - .5, 15.))
    for p, d in zip(positions, directions):
        left = np.array([-d[1], d[0]])
        for x0, x1, step in ((-.1, 0., 0.), (0., .1, .08 + shear)):
            xy = [(x0, step), (x1, step + shear), (x1, step + shear + .25), (x0, step + .25)]
            q = np.tile(p, (4, 1))
            for i, (x, y) in enumerate(xy):
                q[i, :2] += left * x + d * (y - (.25 + .08 + 2 * shear) / 2)
            yield q


def recall_polygons(pts, s, direction, *, left_hand=False):
    """Approximate six-metre curved return arrow, bending to the driver's right.

    Convex pieces avoid concave-polygon triangulation ambiguities. Use only for
    an inferred end of an overtaking section, never as generic lane-turn arrows.
    """
    p, d = at(pts, s)
    d *= direction
    left = np.array([-d[1], d[0]]) * (-1 if left_hand else 1)
    t = np.linspace(0., 1., 9)
    xy = np.c_[.55 - .85 * t * t, -3. + 5. * t]

    def world(local):
        q = np.tile(p, (len(local), 1))
        local = np.asarray(local)
        q[:, :2] += local[:, 0, None] * left + local[:, 1, None] * d
        # The arrow follows the road's grade rather than floating horizontally.
        for k, y in enumerate(local[:, 1]):
            q[k, 2] = at(pts, s + direction * y)[0][2]
        return q

    for a, b in zip(xy[:-1], xy[1:]):
        n = np.array([b[1] - a[1], a[0] - b[0]])
        n = n / dnp.norm(n) * .075
        yield world([a - n, b - n, b + n, a + n])
    yield world([(-.76, 1.45), (-.5, 3.), (.12, 1.85)])


def source_phase(frame, feats, i, spec, pts, phase):
    """Keep motorway dash stations on the source alignment across deck cuts."""
    import mapgeom
    import rampmerges
    import roads

    if not (enabled(spec) and (motorway_mainline(spec) or freeway_link(spec))):
        return phase
    if not any(kind == "bridge" and (a > 0 or b < 1) for a, b, kind in roads.level_ranges(feats, i)):
        return phase
    rings = [ring for part in feats.parts(i) for ring in part if len(ring) >= 2]
    if len(rings) != 1:
        return phase
    east, north = mapgeom.enu_xy(feats, frame, rings[0])
    axis = np.c_[east, north, np.zeros(len(east))]
    station, _, _, _, distance = rampmerges.project(axis, pts[:1])
    if distance[0] > spec.width / 2:
        return phase
    return phase + max(0., float(station[0]))


def signed_taper(spec, ss, start_lane, sparse=True):
    """One widening profile for the signed lane split and the median clearance test."""
    import lanesections
    import roads
    extra = edge_inset(spec._replace(lanes=1)) - edge_inset(spec._replace(lanes=2))
    reach = min(start_lane, 2 * extra * roads.TAPER_M_PER_M)
    samples = ss
    if sparse and reach > 0. and not np.any((ss > start_lane - reach) & (ss < start_lane)):
        samples = np.unique(np.r_[ss, np.linspace(start_lane - reach, start_lane, 7)])
    taper = lanesections._ease(samples, start_lane, (0., reach), (0., 0.))
    return samples, extra * taper


def paint(spec, pts, osm=None, *, ws=None, phase=0., lane_growth=None, edge_axis=None, interchange=False,
          signed_approach=None, left_hand=False):
    """roads.extras tuples. Whole-road phases; geometry-inferred fallback is explicit.

    Where OSM describes overtaking, it wins for the entire mapped feature. Without
    that evidence, only pronounced bends receive estimated no-passing approaches.
    Observed local references are supplied by observed_lane_tags; their limits
    are documented separately from mapped passing restrictions.
    """
    import markings
    import roads
    import frmedians
    out = []
    if spec.kind != "paved":
        return out
    osm = {k: v for k, v in (osm or {}).items() if v is not None}
    source_tags = osm.copy() if not spec.oneway and not spec.urban else None
    if osm.get("overtaking") in {"forward", "backward"}:
        allowed = osm.pop("overtaking")
        osm.setdefault("overtaking:forward", "yes" if allowed == "forward" else "no")
        osm.setdefault("overtaking:backward", "yes" if allowed == "backward" else "no")
    if osm.get("divider") == "solid_line" and not any(k.startswith("overtaking") for k in osm):
        osm["overtaking"] = "no"
    elif osm.get("divider") == "dashed_line" and not any(k.startswith("overtaking") for k in osm):
        osm["overtaking"] = "yes"
    if osm.get("overtaking") == "both":
        osm["overtaking"] = "yes"
    if narrow(spec):
        # MRE guides an undivided road: OSM lane_markings=no is compatible.
        return [({"m": PAINT_MATERIAL, "tl": 1., "p": 5, "kind": "mre", "polygon": True}, 0., q)
                for q in mre_polygons(pts)]
    unmarked = {"no", "false", "0", "none"}
    no_lanes = str(osm.get("lane_markings", "")).strip().lower() in unmarked
    u = unit(spec)
    width = 2 * u
    ss = stations(pts)
    length = ss[-1]
    if length < .01:
        return out
    mainline = motorway_mainline(spec)
    split = frmedians.protected_link(spec)
    tapered = mainline or freeway_link(spec) or interchange or split
    if not tapered:
        ws, phase, lane_growth, edge_axis = None, 0., None, None
    wv = spec.width if ws is None else np.asarray(ws, np.float64)
    edge_axis = pts if edge_axis is None else edge_axis
    start_lane = 0.
    if signed_approach is not None:
        cut, tags = signed_approach
        start_lane = length * cut
        samples, inset = signed_taper(spec, ss, start_lane, sparse=ws is None)
        if samples is not ss:
            edge_axis = np.column_stack([dnp.interp(samples, ss, edge_axis[:, d]) for d in range(3)])
        spec = spec._replace(lanes=2)
        wv = wv - 2 * inset
        osm = {**osm, **tags}
        no_lanes = str(osm.get("lane_markings", "")).strip().lower() in unmarked
    drive, lanes = paint_layout(spec)
    scale = 1. if ws is None else np.maximum(drive + wv - spec.width, .5) / max(drive, .5)

    outside_lane = getattr(spec, "outside_lane", False)
    shift_out = 0. if outside_lane else expressway_shift(spec) * (spec.dir or 1)

    def line(kind, offset, pattern=None, a=0., b=None, side=None, arrows=None, room=None, stripe=None):
        if shift_out:
            offset = offset - shift_out
        axis = edge_axis if kind == "edge" else pts
        if not tapered:
            run = segment(pts, a, length if b is None else b)
        elif a > 0. or b is not None:
            start, end = a, length if b is None else b
            # Slice the unshifted and shifted runs at the same source stations.
            cuts = np.r_[start, ss[(ss > start) & (ss < end)], end]
            run = np.column_stack([dnp.interp(cuts, ss, axis[:, d]) for d in range(3)])
            if np.ndim(offset):
                offset = dnp.interp(cuts, ss, offset)
        else:
            run = axis
        if np.ndim(offset) or abs(offset) > 1e-8:
            run = roads.offset_polyline(run, offset)
        look = {"m": PAINT_MATERIAL, "tl": 1., "p": 5, "kind": kind}
        if tapered and pattern is not None:
            look["dash"] = True
        if side is not None:
            look["side"] = side
        stripe = stripe or (3 * u if kind == "edge" else width)
        for piece, before in (roads._lane_runs(run, room) if room is not None else [(run, 0.)]):
            for p in [piece] if pattern is None else markings.dashes(piece, pattern, phase=phase + a + before):
                if arrows is not None and any(
                    not arrows.visible(start, end, stripe / 2 + .025)
                    for start, end in zip(p[:-1], p[1:])
                ):
                    continue              # a recall arrow takes the place of the overlapping dash
                out.append((look.copy(), stripe, p))

    if split:
        # The shared physical plan takes precedence over an undivided
        # centreline. The two 3u boundaries follow the same offset as the
        # Jersey modules, including the asymmetric reserve on a 2+1.
        centre = frmedians.divider_offset(spec, left_hand)
        outer = wv / 2 - edge_inset(spec)
        for side in (1, -1):
            line("centre", centre + side * .65, stripe=3*u)
            line("edge", side * outer, side=side)
        if lanes == 3 and not no_lanes:
            side = -1 if (spec.forward == 2) != left_hand else 1
            line("lane", .5 * (centre + side*(.65+outer)), T1)
        return out

    plan = []
    allocated = None
    if not no_lanes and lanes == 3 and not spec.oneway:
        import frallocated
        if frallocated.eligible(spec):
            total = markings._count(source_tags.get("lanes")) or lanes
            profile = frallocated.profiles([(length, total, source_tags)])[0]
            osm = frallocated.plan_tags(osm, *profile[:2])
            allocated = frallocated.interior(spec, pts, osm, profile, left_hand)
    if allocated is not None:
        out.extend(allocated)
    elif not no_lanes:
        plan = markings.lane_plan(osm, not spec.oneway, drive, lanes, left_hand)
        if plan is None:
            plan = markings.lane_plan({"lanes:forward": str(lanes if spec.oneway else max(1, lanes // 2))},
                                      not spec.oneway, drive, lanes, left_hand)
    explicit = any(str(osm.get(k, "")).lower() in {"yes", "no", "both", "forward", "backward"}
                   for k in ("overtaking", "overtaking:forward", "overtaking:backward", "divider"))
    events = bends(pts) if plan and not explicit and not spec.urban and not spec.oneway and spec.width >= 5.2 else []
    for off, role, how in plan or []:
        if role == "lane":
            if outside_lane:
                outer = lanes == 3 and spec.dir * off < 0.
                line("lane", -spec.dir * 4. if outer else 0., None if how else T2 if outer else T1,
                     stripe=5*u if outer else width)
                continue
            pattern = None if how else (TP1 if spec.urban and not mainline else T1)
            stripe = width
            room = None
            if lane_growth is not None:
                side, turning, missing = lane_growth
                from_edge = drive / 2 - side * off
                room = from_edge - missing
                if from_edge <= turning * drive / lanes + 1e-5:
                    pattern = None if how else T2
                    stripe = 5 * u
                elif not how and mainline and turning and from_edge <= (turning+1) * drive / lanes + 1e-5:
                    # IISR 117-3 B. Discourage late changes at verified
                    # outgoing drops only, never on the mirrored merge.
                    if (missing[-1]-missing[0]) * spec.dir > .1:
                        pattern = T3
            if start_lane and not how:
                # A verified assigned split has 5u separation from the
                # first signed lane. Finish solid at the final board.
                import frentrygantries
                final = max(start_lane, length - frentrygantries.STATIONS[0])
                if final > start_lane:
                    line("lane", off * scale, T2, a=start_lane, b=final, room=room, stripe=5*u)
                line("lane", off * scale, a=final, room=room, stripe=5*u)
                continue
            line("lane", off * scale, pattern, a=start_lane, room=room, stripe=stripe)
        elif role == "centre" and spec.width >= 5.2:
            gap = (width + .1) / 2
            pattern = TP1 if spec.urban else T1
            if how == "double":
                line("centre", off * scale)
            elif how in {"solid_right", "solid_left"}:
                sign = -1 if (how == "solid_right") != left_hand else 1
                line("centre", off * scale + sign * gap)
                line("centre", off * scale - sign * gap, pattern)
            elif events:
                import signplacement

                recall = [
                    q
                    for s, _ in events
                    for direction in (1, -1)
                    for back in (210., 185., 160.)
                    if 4. <= s - direction * back <= length - 4.
                    for q in recall_polygons(pts, s - direction * back, direction)
                ]
                arrows = signplacement.Context(recall) if recall else None
                cuts = sorted({0., length} | {float(np.clip(s + d, 0, length))
                                             for s, _ in events for d in (-225., -150., -35., 35., 150., 225.)})
                for a, b in zip(cuts[:-1], cuts[1:]):
                    if b - a < .1:
                        continue
                    mid = (a + b) / 2
                    fwd = any(s - 150 <= mid <= s + 35 for s, _ in events)
                    bwd = any(s - 35 <= mid <= s + 150 for s, _ in events)
                    warning = any(s - 225 <= mid <= s - 150 or s + 150 <= mid <= s + 225 for s, _ in events)
                    if fwd and bwd:
                        line("centre", off * scale, a=a, b=b)
                    elif fwd or bwd:
                        sign = -1 if fwd else 1
                        line("centre", off * scale + sign * gap, a=a, b=b)
                        line("centre", off * scale - sign * gap, T3, a, b, arrows=arrows)
                    else:
                        line("centre", off * scale, T3 if warning else pattern, a, b, arrows=arrows)
                out.extend(({"m": PAINT_MATERIAL, "tl": 1., "p": 5, "kind": "recall", "polygon": True}, 0., q)
                           for q in recall)
            else:
                line("centre", off * scale, pattern)
        elif role == "twltl":
            # Preserve upstream's mapped shared turn lane, in French white.
            gap = (width + .1) / 2
            line("centre", off * scale + how * gap)
            line("centre", off * scale - how * gap, TP1 if spec.urban else T1)
    if outside_lane and lanes == 2 and not no_lanes and ws is not None:
        line("lane", -spec.dir * 4., T2, room=outside_width(wv)-.5, stripe=5*u)
    ep = None if no_lanes else edge_pattern(spec)
    if ep is None and not no_lanes and spec.oneway:
        ep = single_lane_edge_pattern(spec, drive, lanes)
        if ep is not None and roads.parking_width(spec):
            ep = None
    if spec.cls == "busway" and not no_lanes and not roads.has_sidewalks(spec):
        for side in (1, -1):
            line("edge", side * (wv / 2 - .22), side=side)
    if ep is not None and not roads.has_sidewalks(spec) and osm.get("_fr_edge") != "no":
        for side in (1, -1):
            inner = spec.oneway and side == (1 if spec.dir >= 0 else -1)
            # IISR 7e partie, arts. 114-2 and 114-4. A one-way motorway
            # has a solid median edge even when pairing fails at a map split.
            # In the absence of shoulder tags, require room for 3.5 m lanes,
            # a narrow left margin and at least 2 m of emergency shoulder.
            no_bau = (mainline or freeway_link(spec)) and spec.width < lanes * 3.5 + .5 + 2.
            pat = None if no_bau or (inner and (mainline or spec.median or freeway_link(spec))) else ep
            # Very close links may use more of the free outer shoulder.
            # Move the two stripes together, preserving the full lane width.
            if outside_lane:
                line("edge", side * (4. if inner else 4. + outside_width(wv)), pat, side=side)
                continue
            shift = spec.dir * getattr(spec, "outward", 0.) if freeway_link(spec) and spec.lanes == 1 else 0.
            line("edge", side * (wv / 2 - edge_inset(spec)) - shift, pat, side=side)
    return out

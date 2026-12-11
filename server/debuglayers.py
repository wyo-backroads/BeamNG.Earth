"""Read-only map debug providers. Never generate assets or fetch external data.

Each provider returns geographic polygons, a categorical legend and an honest
coverage note. This protocol is shared by cliff and future regional providers.
"""
import itertools
import json
import math
import dmath
from pathlib import Path
import numpy as np
import dnp
import clifftypes
import debugcontours

MAX_TILES = 96
MAX_FEATURES = 6000
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_QUERY_BYTES = 16 * 1024 * 1024
LAYERS = (
    {"id": "cliff_regions", "label": "Natural cliff regions"},
    {"id": "cliff_generated", "label": "Accepted cliff & road-cut cells"},
    {"id": "cliff_rocks", "label": "Cliff outcrops & rubble"},
    {"id": "cliff_confirmed_cuts", "label": "Confirmed road cuts"},
    {"id": "cliff_cuts", "label": "Road-cut material regions"},
)

COVERAGE_LAYER = {"id": "cliff_coverage", "label": "Cliff coverage diagnostics"}
COVERAGE_LEGEND = [
    {"id": 0, "label": "Rejected steep cells", "color": "#d89552"},
    {"id": 1, "label": "Accepted detector cells", "color": "#5ccbaa"},
]


def legend(context=None):
    # One renderer is reused for arid natural faces and road cuts. Context-specific
    # legends retain provenance; recorded family-only footprints use a shared label.
    rows = {}
    for r in clifftypes.TYPES:
        if context is None or r.context == context:
            rows[r.family] = {"id":r.family,"label":r.label,"color":r.color}
    return list(rows.values())

def footprint_grid(keep, families, xs, ys):
    """Compact rows from the existing coarse detector, not the refined render mesh.

    No work proportional to rendered polygon count. These are detection cells,
    deliberately labelled approximate: toe fitting/contours can adjust the rim.
    """
    families = np.broadcast_to(families, keep.shape)
    runs = []
    for y,x in zip(*np.nonzero(keep)):
        family = int(families[y,x])
        west,south,east,north = xs[x]/111320.,ys[y]/111320.,xs[x+1]/111320.,ys[y+1]/111320.
        if runs and runs[-1][0] == family and runs[-1][2] == south and runs[-1][3] == west:
            runs[-1][3] = east
        else:
            runs.append([family,west,south,east,north])
    return [[r[0], *[round(v,7) for v in r[1:]]] for r in runs]


def _box(msg):
    try:
        s,w,n,e = [float(msg[k]) for k in ("s","w","n","e")]
    except (ValueError, TypeError, KeyError):
        raise ValueError("Invalid debug map bounds") from None
    if not all(math.isfinite(x) for x in (s,w,n,e)) or not -90 <= s < n <= 90 or not 0 < e-w <= 360.001 or abs(w)>540 or abs(e)>540:
        raise ValueError("Invalid debug map bounds")
    return s,w,n,e

def _ring(s,w,n,e):
    return [[w,s],[e,s],[e,n],[w,n]]

def _overlap(lat, lon, bounds, pad=0):
    s,w,n,e = bounds
    lon = (lon-(w+e)/2+180)%360-180+(w+e)/2
    return s-pad <= lat <= n+pad and w-pad <= lon <= e+pad

def _generated(conn, bounds, *, cuts_only=False, rocks=False, coverage=False):
    """Only tiles already delivered to this connection; no scan of the world/cache."""
    from cliffsettings import SETTINGS
    if not SETTINGS.enabled or (cuts_only and not SETTINGS.road_cuts):
        return [], "This cliff category is disabled in the server startup settings."
    import geotiles
    import roads
    candidates = []
    tracker = conn.roads
    for x,y in list(tracker.sent):
        if getattr(tracker, "geo", False):
            lat,lon = geotiles.centre(x,y)
            name = f"rg_{geotiles.key(x,y)}.json"
        else:
            anchor = conn.s.anchors.get(conn.active)
            if anchor is None:
                continue
            frame = anchor.frame
            x0,y0,x1,y1 = roads.tile_bbox(x,y)
            lat,lon,_ = frame.enu_to_geodetic((x0+x1)/2,(y0+y1)/2,0)
            name = f"roads_{conn.active}_{x}_{y}.json"
        if _overlap(lat,lon,bounds, .01):
            centre_lat,centre_lon = (bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2
            delta_lon = (lon-centre_lon+180)%360-180
            candidates.append((dnp.sq(lat-centre_lat)+dnp.sq(delta_lon), name))
    candidates.sort()
    features, missing, read_bytes, byte_limited = [], 0, 0, False
    totals = dict(builtTriangles=0, meshParts=0, meshTriangles=0, meshBytes=0,
                  collisionParts=0, collisionTriangles=0, collisionBytes=0)
    for _,name in candidates[:MAX_TILES]:
        path = Path(conn.s.out_dir)/name
        try:
            size = path.stat().st_size
            if size > MAX_FILE_BYTES:
                missing += 1
                continue
            if read_bytes + size > MAX_QUERY_BYTES:
                byte_limited = True
                break
            read_bytes += size
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            missing += 1
            continue
        if coverage:
            counts = data.get("debugCliffMesh")
            if not isinstance(counts, dict):
                missing += 1
                continue
            for key in totals:
                totals[key] += counts.get(key, 0)
            debug = itertools.chain(([0, *row[1:]] for row in data.get("debugCliffRejected", ())),
                                    ([1, *row[1:]] for row in data.get("debugCliffs", ())))
        else:
            debug = data.get("debugCliffRocks" if rocks else "debugCliffCuts" if cuts_only else "debugCliffs")
        if debug is None:
            missing += 1
            continue
        if rocks:
            for kind,lon,lat,radius in debug:
                if _overlap(lat,lon,bounds,.001):
                    # Small round footprints avoid detector grid lines and distinguish
                    # actual placement records from broad geographic rule previews.
                    dy=max(radius,.5)/111320.; dx=dy/max(.01,dmath.cos(math.radians(lat)))
                    features.append({"type":kind,"ring":[[lon+dx*dmath.cos(a),lat+dy*dmath.sin(a)]
                        for a in np.linspace(0,2*math.pi,12,endpoint=False)]})
                if len(features)>=MAX_FEATURES: break
            if len(features)>=MAX_FEATURES: break
            continue
        for family,west,south,east,north in debug:
            if _overlap((south+north)/2,(west+east)/2,bounds,.001):
                features.append({"type":family,"ring":_ring(south,west,north,east)})
            if len(features) >= MAX_FEATURES:
                break
        if len(features) >= MAX_FEATURES:
            break
    note = "Accepted near faces and confirmed road cuts in tiles sent by the server. The overlay shows coarse detector cells."
    if coverage:
        note = ("Steep rejected cells and accepted detector cells are sampled on the coarse grid. "
                f"Tiles read for this view contain {totals['builtTriangles']:,} generated triangles, "
                f"{totals['meshTriangles']:,} serialized face triangles in {totals['meshParts']} render parts "
                f"({totals['meshBytes'] // 1024:,} KiB), and {totals['collisionTriangles']:,} collision triangles in "
                f"{totals['collisionParts']} parts ({totals['collisionBytes'] // 1024:,} KiB). "
                "Triangle counts exclude lower LODs and optional mesh caps.")
    if rocks:
        note = "Recorded embedded arid face outcrops using native large rock models, surrounding small rocks and loose cliff-toe rubble. Approximate rock extents; surface relief, road clearance, land cover and server startup settings gate placement."
    if cuts_only:
        note = "Confirmed road-cut detector footprints in loaded tiles, including profiled tapered banks and rural service-road cuts; slope, road-facing profile, crest, land cover and pavement clearance apply. Approximate cells, not exact mesh edges."
    if not features:
        note += " No recorded cliff cells in this view."
        if not coverage:
            note += " Start the server with BNE_CLIFFS_DEBUG=1 to record this overlay."
    if missing:
        note += " Some tiles have no cliff diagnostic metadata."
    if byte_limited or len(candidates)>MAX_TILES or len(features)>=MAX_FEATURES:
        note += " Display limited; zoom in for more coverage."
    if rocks: return features,note
    labels = {row["id"]: row["label"] for row in COVERAGE_LEGEND} if coverage else None
    return debugcontours.features([
        [f["type"], f["ring"][0][0], f["ring"][0][1], f["ring"][2][0], f["ring"][2][1]]
        for f in features], labels),note

def query(conn, msg):
    bounds = _box(msg)
    layer = msg.get("layer")
    result = {"layers":list(LAYERS), "legend":legend(), "features":[], "note":""}
    from cliffsettings import DEBUG, SETTINGS
    result["enabled"] = {"natural": SETTINGS.natural, "road_cuts": SETTINGS.road_cuts}
    if DEBUG:
        result["layers"].insert(2, COVERAGE_LAYER)
    elif layer == "cliff_coverage":
        result["note"] = "Start the server with BNE_CLIFFS_DEBUG=1 to record this overlay."
        return result
    disabled = ((layer == "cliff_regions" and not SETTINGS.natural) or
                (layer in ("cliff_cuts", "cliff_confirmed_cuts") and not SETTINGS.road_cuts) or
                (layer in ("cliff_generated", "cliff_rocks", "cliff_coverage") and not SETTINGS.enabled))
    if disabled:
        result["note"] = "This cliff category is disabled in the server startup settings."
        return result
    if layer == "cliff_regions":
        result.update(_sampled(layer,bounds))
        # Exact higher-priority canyon envelopes overlay the bounded climate preview.
        result["features"] += [{"type":rule.family,"ring":ring,"label":name,"outline":True}
            for rule in sorted(clifftypes.TYPES,key=lambda r:(r.priority,r.key)) if rule.context == "natural"
            for name,ring in rule.regions]
        result["legend"] = legend("natural")
        result["note"] = "Sampled arid climate rock; exact layered canyon envelopes take precedence. Appearance priors, not geology. Slope, land cover and settings still gate near and distant faces."
    elif layer == "cliff_coverage":
        result["features"], result["note"] = _generated(conn, bounds, coverage=True)
        result["legend"] = COVERAGE_LEGEND
    elif layer in ("cliff_generated", "cliff_confirmed_cuts", "cliff_rocks"):
        result["features"],result["note"] = _generated(conn,bounds, cuts_only=layer == "cliff_confirmed_cuts", rocks=layer == "cliff_rocks")
        if layer == "cliff_rocks":
            result["legend"] = [{"id":0,"label":"Loose toe rubble","color":"#d5bc88"},
                                {"id":1,"label":"Embedded arid outcrops","color":"#b580ca"},
                                {"id":2,"label":"Outcrop companion rocks","color":"#88bcca"}]
        if layer == "cliff_confirmed_cuts":
            result["legend"] = legend("road_cut")
    elif layer == "cliff_cuts":
        result.update(_sampled(layer,bounds))
    else:
        raise ValueError("Unknown debug layer")
    return result


def _sampled(layer, bounds):
    """Sample production material rules, without predicting actual cliff placement."""
    s,w,n,e = bounds
    edges_x,edges_y = np.linspace(w,e,41),np.linspace(s,n,25)
    lon,lat = np.meshgrid((edges_x[:-1]+edges_x[1:])/2,(edges_y[:-1]+edges_y[1:])/2)
    lo = (lon.ravel()+180)%360-180
    la = lat.ravel()
    if layer == "cliff_regions":
        values = clifftypes.select(la,lo)
        rows = legend("natural")
        note = "Natural cliff appearance from local climate and higher-priority canyon regions."
    elif layer == "cliff_cuts":
        import climate
        climates = np.array([climate.koppen_at(a,b) for a,b in zip(la,lo)])
        values = clifftypes.select(la,lo,context="road_cut",biomes=((climates>=4)&(climates<=7)).astype(int))
        rows = legend("road_cut")
        note = "Material choice for confirmed man-made cuts: arid climate vs limestone fallback. This does not predict where roads cut terrain."
    else:
        raise ValueError("Unknown cliff preview")
    present = set(values.tolist())
    rectangles = []
    for j in range(24):
        start = 0
        for i in range(1,41):
            if i < 40 and values[j*40+i] == values[j*40+start]:
                continue
            rectangles.append([int(values[j*40+start]), edges_x[start], edges_y[j], edges_x[i], edges_y[j+1]])
            start = i
    return {"features":debugcontours.features(rectangles, {r["id"]:r["label"] for r in rows}),
            "legend":[r for r in rows if r["id"] in present],
            "note":"Sampled regions; zoom in for boundary detail. " + note}

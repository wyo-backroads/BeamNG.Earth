"""France V4.2. Marshal existing source layers to earthfast's secondary vegetation pass.

The vegetation cell remains the owner. Field, garden, fence, cliff and mapped-tree
generators keep their original geometry. Distances here are in ground metres.
"""
import numpy as np

import dmath
import farmmask
import fast
import natural
import vegetation as veg

# Shared with frlandscape.rs. Bits can overlap, e.g. a hedge in a residential polygon.
BLOCK, SCRUB, HEDGE, MARGIN, WATER, WOOD, TOWN, PLANTED, LINE, HEATH, UNKNOWN, QUIET, PASTURE, POCKET = (
    1 << i for i in range(14))
LAYERS = ("unused", "low_verge", "bank", "scrub", "bocage", "field_grass", "river", "wood_edge", "gap",
          "planted_strip", "heath")
REASONS = ("candidates", "reserved_ground", "unsupported_cover", "steep", "occupied", "no_evidence", "patch_break",
           "line_body", "not_owned", "accepted", "unknown_canopy", "unknown_slope")
# Confirmed claims on the ground. Mask tracks and recreational surfaces separately from
# designated green strips. Do not confuse an encompassing aerodrome with a runway line.
HARD = ("aerodrome", "airfield", "runway", "taxiway", "apron", "helipad", "airport", "parking", "parking_space",
        "parking_entrance", "bicycle_parking", "bus_station", "platform", "station", "railway", "plaza", "pedestrian",
        "sports_centre", "track", "pitch", "playground", "schoolyard", "stadium", "golf_course", "cemetery",
        "grave_yard", "allotments", "recreation_ground", "quarry", "construction", "reservoir", "basin", "aquaculture",
        "substation", "transformer", "power_plant", "wastewater_plant", "water_works", "swimming_pool", "greenhouse")
OPENINGS = ("gate", "lift_gate", "swing_gate", "entrance", "parking_entrance", "crossing", "traffic_signals", "stop",
            "give_way", "traffic_sign", "stop_position", "bus_stop", "turning_circle", "bollard", "fire_hydrant",
            "power_pole", "power_tower", "street_lamp", "utility_pole", "charging_station", "transformer")
RESERVE_LINES = ("fence", "wall", "retaining_wall", "guard_rail", "guardrail", "handrail", "ditch", "drain",
                 "kerb", "bridge", "embankment", "platform")
ACCESS_LINES = ("rail", "tram", "light_rail", "railway", "busway", "track", "service", "driveway")
FIELDS = tuple(farmmask.CROP_CLASSES | farmmask.PERENNIALS | {"meadow", "pasture", "market_garden"})


def no_canopy(bounds):
    """Missing source, not a measured zero. A temporary grid only for independent evidence."""
    import maprasters

    w, s, e, n = bounds
    x0, y0 = veg._to3857(w, n)
    x1, y1 = veg._to3857(e, s)
    return maprasters.Raster(np.full((2048, 2048), 255, np.uint8), "EPSG:3857", x0, y0,
                             (x1 - x0) / 2048, (y0 - y1) / 2048, 255)


def mask_paths(feats, blocked, chm):
    """Reserve walks before canopy repulsion. A path may not become a new verge.

    Match the path grader's width. A mapped sidewalk, stairway or cycle crossing
    excluded from grading still reserves pedestrian space. The deck pass handles
    elevated spans separately. Never fill through a portal's ground approach.
    """
    import frpaths
    import roads

    cls = natural.classes(feats)
    if not len(cls):
        return
    lines = np.flatnonzero(np.isin(cls, tuple(veg.PATH_CLASSES)) & (feats.kind == 2))
    if not len(lines):
        return
    rings, widths = [], []
    for i in lines:
        if roads.unbuilt(feats, i):
            continue
        profile = frpaths.profile(feats, i)
        width = max(2., .95 + .5 * profile.width) if profile is not None else 2.
        for ring in roads.ground_parts(feats, i):
            if len(ring) >= 2:
                rings.append(ring)
                widths.append(width)
    if not rings:
        return
    # Batched degrees-to-grid projection. One ring per range. No Python per-pixel loop.
    offsets = np.cumsum([0] + [len(r) for r in rings], dtype=np.int64)
    index = np.arange(len(rings) + 1, dtype=np.int64)
    segs, hws = fast._ef.road_segments(np.ascontiguousarray(np.concatenate(rings), np.float64), offsets,
                                       index, index, index[:-1], np.array(widths), float(chm.x0), float(chm.y0),
                                       float(chm.dx), float(chm.dy), *blocked.shape)
    if len(hws):
        fast._ef.road_corridors(blocked, None, segs, hws)


def _worldcover(lc, mx, my):
    """Nearest cover sample at each CHM centre. Project two axes, not four million points."""
    if lc is None or not lc.data.size:
        return np.zeros((len(my), len(mx)), np.uint8)
    lon, lat = veg._to4326(mx, my)
    c = np.floor((lon - lc.x0) / lc.dx).astype(np.int64)
    r = np.floor((lc.y0 - lat) / lc.dy).astype(np.int64)
    h, w = lc.data.shape
    out = np.ascontiguousarray(lc.data[np.ix_(r.clip(0, h - 1), c.clip(0, w - 1))], np.uint8)
    out[(r < 0) | (r >= h), :] = 0
    out[:, (c < 0) | (c >= w)] = 0
    return out


def _slopes(builder, mx, my, pixel):
    # The same coarse DEM source as the established loose-rock filter. Sample once
    # per ~20m block. The high-resolution final contact check stays in tile_items.
    stride = max(1, round(20. / pixel))
    def centres(axis):
        return axis[np.minimum(np.arange(0, len(axis), stride) + stride // 2, len(axis) - 1)]
    x, y = np.meshgrid(centres(mx), centres(my))
    slope = builder._slope(x.ravel(), y.ravel()) if builder.dem is not None else None
    if slope is None:
        return stride, np.full(x.shape, -1., np.float32)
    return stride, np.ascontiguousarray(slope.reshape(x.shape), np.float32)


def _spots(mask, chm, pixel, x, y, radius):
    if len(x):
        c, r = (x - chm.x0) / chm.dx, (chm.y0 - y) / chm.dy
        fast._ef.road_corridors(mask, None, np.column_stack((c, r, c, r)), np.full(len(c), radius / pixel))


def _points(feats, select, mask, chm, pixel, radius):
    f = np.flatnonzero(select & (feats.kind == 1))
    if len(f):
        lo, la = feats.lonlat[feats.coord_off[feats.ring_off[feats.part_off[f]]]].T
        _spots(mask, chm, pixel, *veg._to3857(lo, la), radius)


def _area_tags(feats, cls):
    """Area=yes on a closed LineString is also an area. Never close an open fragment."""
    hedge = cls == "hedge"
    scrub = np.isin(cls, natural.SCRUB_CLASSES)
    attrs = feats.attrs.get("tags")
    area, not_area = np.zeros(len(cls), bool), np.zeros(len(cls), bool)
    if attrs is not None:
        candidates = np.flatnonzero((feats.kind >= 2) & (hedge | scrub | (np.char.find(attrs.astype(str), "hedge") >= 0)
                                                          | (np.char.find(attrs.astype(str), "scrub") >= 0)))
        if len(candidates):
            hedge[candidates] |= np.asarray(natural.tag_values(feats, candidates, "barrier")) == "hedge"
            scrub[candidates] |= np.asarray(natural.tag_values(feats, candidates, "natural")) == "scrub"
            values = np.asarray(natural.tag_values(feats, candidates, "area"))
            area[candidates], not_area[candidates] = values == "yes", values == "no"
    for i in np.flatnonzero(hedge & area & (feats.kind == 2)):
        a, b = feats.coord_off[feats.ring_off[feats.part_off[i:i+2]]]
        area[i] = b - a >= 4 and np.array_equal(feats.lonlat[a], feats.lonlat[b-1])
    polygons = hedge & (((feats.kind == 3) & ~not_area) | area)
    return scrub, polygons, hedge & ~polygons


def _wooded_strips(land_use, chm, hs, wild, claims, bands, cover, slopes, stride):
    """Preserve wooded park and employment edges without filling urban lawns."""
    cls = natural.classes(land_use)
    public = np.isin(cls, ("park", "industrial", "commercial", "retail"))
    if not public.any():
        return
    ok = np.zeros_like(wild)
    veg._mask_polys(land_use, ok, chm, 0., select=public)
    private = np.isin(cls, ("garden", "residential", "school", "hospital", "camp_site", "university",
                            "flowerbed", "sports_centre"))
    if private.any():
        protected = np.zeros_like(ok)
        veg._mask_polys(land_use, protected, chm, 0., select=private)
        ok &= ~protected
    ok &= ((claims & ~np.uint16(WOOD | PLANTED)) == TOWN) & ((cover == 10) | (cover == 20)) & (hs >= 1.5)
    r, c = np.nonzero(ok)
    grade = slopes[r // stride, c // stride]
    supported = (grade >= 0.) & (grade <= .85)
    r, c = r[supported], c[supported]
    claims[r, c] |= PLANTED
    # Keep the established edge beneath measured canopies. Near the safety
    # strip, allow only the low urban screening class.
    edge = (hs[r, c] >= veg.TREE_MIN_M) & (bands[r, c] > 20)
    wild[r[edge], c[edge]] = False


def prepare(builder, *, chm, hs, mx, my, lc, latitude, road, excluded, ground, lands, roads, waters, land_use,
            infrastructure, mapped):
    """Return claims for both native passes. Do not mutate the crop generator's exclusions."""
    fast.require(699, "landscape_cover")
    pixel = chm.dx * dmath.cos(dmath.radians(latitude))
    bands = fast._ef.landscape_bands(road.view(np.uint8), pixel)
    cover = _worldcover(lc, mx, my)
    stride, slopes = _slopes(builder, mx, my, pixel)
    claims = np.zeros(hs.shape, np.uint16)
    work = np.zeros(hs.shape, bool)
    no_growth = excluded.copy()
    # Never infer into an unknown road / property reserve. Build again with complete input.
    if land_use is None or infrastructure is None:
        no_growth.fill(True)
        builder._tl.dem_failed = True
    if chm.nodata is not None:
        claims[chm.data == chm.nodata] |= UNKNOWN

    def mark(bit):
        np.bitwise_or(claims, bit, out=claims, where=work)
        work.fill(False)

    def polygon(f, select, bit):
        if select.any():
            veg._mask_polys(f, work, chm, 0., select=select)
            mark(bit)

    for f in roads:
        cls = natural.classes(f)
        if len(cls):
            veg._mask_near(f, no_growth, chm, 2., select=np.isin(cls, ACCESS_LINES))
            veg._mask_near(f, no_growth, chm, 12., select=np.isin(cls, ("runway", "taxiway")))
    for f in waters:
        # A line-only drainage channel has no polygon interior. Reserve the channel
        # itself as well as the dry access strip. Leave occasional gravel between drifts.
        veg._mask_near(f, no_growth, chm, 1.8)
        cls = natural.classes(f)
        if len(cls):
            fresh = ~np.isin(cls, ("ocean", "sea", "bay", "tidal_channel"))
            if f.attrs.get("is_salt") is not None:
                fresh &= f.attrs["is_salt"] != 1
            veg._mask_near(f, work, chm, 12., select=fresh)
    mark(WATER)

    for f in (land_use, infrastructure, lands):
        cls = natural.classes(f)
        if not len(cls):
            continue
        scrub, area, line = _area_tags(f, cls)
        polygon(f, scrub, SCRUB)
        polygon(f, area, HEDGE)
        if (area & (f.kind == 2)).any():
            veg._mask_polys(f, work, chm, 0., kind=2, select=area)
            mark(HEDGE)
        if line.any():
            veg._mask_near(f, no_growth, chm, 1.15, select=line)
            veg._mask_near(f, work, chm, 2.7, select=line)
            mark(LINE)
        if f is lands:
            polygon(f, np.isin(cls, natural.FOREST_CLASSES), WOOD)
            polygon(f, cls == "heath", HEATH)
            polygon(f, np.isin(cls, natural.WET_CLASSES), WATER)
            veg._mask_near(f, no_growth, chm, 1.5, select=np.isin(cls, natural.CLIFF_CLASSES))
            _points(f, np.isin(cls, natural.ROCK_CLASSES), no_growth, chm, pixel, 1.6)
        else:
            hard = np.isin(cls, HARD)
            veg._mask_polys(f, no_growth, chm, 0., select=hard)
            veg._mask_near(f, no_growth, chm, 1.35, select=hard | np.isin(cls, RESERVE_LINES))
            veg._mask_near(f, no_growth, chm, 12., select=np.isin(cls, ("runway", "taxiway")))
            _points(f, np.isin(cls, OPENINGS), no_growth, chm, pixel, 3.0)
            _points(f, np.isin(cls, OPENINGS), work, chm, pixel, 7.5)
            mark(QUIET)
            polygon(f, np.isin(cls, tuple(farmmask.SETTLEMENT_CLASSES | {"garden", "park", "school", "hospital",
                                                                         "camp_site", "university"})), TOWN)
            polygon(f, np.isin(cls, ("grass", "flowerbed", "shrubbery")), PLANTED)
            # Land-use is clipped at the source cell. A margin is outside the field.
            # Do not treat the cut line through a field as a hedge or a new planting.
            fields = np.isin(cls, FIELDS)
            if fields.any():
                polygon(f, np.isin(cls, ("meadow", "pasture")), PASTURE)
                veg._mask_near(f, work, chm, 3.4, select=fields)
                field = np.zeros_like(work)
                veg._mask_polys(f, field, chm, 0., select=fields)
                work &= ~field
                mark(MARGIN)
    if mapped is not None:
        _spots(no_growth, chm, pixel, mapped[0], mapped[1], 1.6)
    # The additional native layer takes sole ownership of fine-scale mapped
    # patches, sensitive verges and proven gaps. Keep the old stone scatter.
    wild = no_growth.copy()
    if ground is not None:
        no_growth |= ground != 0
    claims[no_growth] |= BLOCK
    wild |= ((claims & (SCRUB | HEDGE | LINE | TOWN | QUIET | WATER | UNKNOWN)) != 0) | (bands <= 36)
    wild |= (cover == 10) & (hs < veg.BUSH_MIN_M)
    def slope_mask(mask):
        return np.repeat(np.repeat(mask, stride, 0), stride, 1)[:hs.shape[0], :hs.shape[1]]

    # Broad meadow polygons can include an entire wooded motorway bank.
    # Reconsider only a dry shoulder already corroborated by woody cover, the
    # measured canopy or a slope. Keep crop, gate, wet and access claims intact.
    r, c = np.nonzero((bands > 0) & (bands <= 75) & ((claims & ~np.uint16(WOOD | HEATH)) == PASTURE))
    if len(r):
        lc_near = cover[r, c]
        rise = slopes[r // stride, c // stride]
        eligible = ((lc_near == 10) | (lc_near == 20)
                    | ((lc_near == 30) & ((hs[r, c] > 1.5) | (rise >= .32))))
        claims[r[eligible], c[eligible]] &= ~np.uint16(PASTURE)

    wild |= slope_mask((slopes > .85) | ~np.isfinite(slopes))
    # A coarse slope across the pavement, shelf and cliff is not a root slope.
    # Offer a finer low candidate lattice where the cell has dry soil evidence.
    # Tile fitting still rejects unsupported regrading and samples actual roots.
    if np.any((slopes >= .32) & (slopes <= .85)):
        pocket = slope_mask((slopes >= .32) & (slopes <= .85))
        pocket &= (bands > 0) & (bands <= 75) & ((claims & ~np.uint16(WOOD | HEATH)) == 0)
        pocket &= (cover == 10) | (cover == 20) | (cover == 30)
        claims[pocket] |= POCKET
        wild |= pocket
        # Beyond the short maintained strip, keep V4's existing mixed-height
        # forest edge under measured crowns. Its roots are reserved before
        # the fine infill. Only POCKET's low growth can pass the cut recheck.
        wild[pocket & (bands > 20) & (hs >= veg.TREE_MIN_M)] = False
    _wooded_strips(land_use, chm, hs, wild, claims, bands, cover, slopes, stride)
    band = bands <= round(veg.EDGE_M * 10.)
    if ground is not None:
        band &= ground == 0
    return wild, band, (claims, bands, cover, slopes, stride, pixel)


def _reserved(parts):
    roots = []
    for it in parts:
        if not len(it):
            continue
        px, py = veg._to3857(it.lon, it.lat)
        tall = it.kind == veg.KIND_TREE
        radius = np.where(tall, 1.30, np.clip(it.radius, 1.04, 1.70))
        roots.append(np.column_stack((px, py, radius, np.where(tall, np.clip(it.radius + 1., 3., 5.), 1.8))))
    return np.concatenate(roots) if roots else np.empty((0, 4), np.float64)


def additions(builder, state, chm, hs, bounds, parts, latitude):
    claims, bands, cover, slopes, stride, pixel = state
    result, stats = fast._ef.landscape_cover(claims, bands, np.ascontiguousarray(hs, np.float32), cover,
                                             slopes, stride, _reserved(parts), (chm.x0, chm.y0, chm.dx), bounds, pixel)
    x, y, height, rank, layer, style, under, cls = result.T
    counts = np.bincount(layer.astype(np.uint8), minlength=len(LAYERS))
    builder._tl.fr_layers = dict(zip(REASONS, stats))
    builder._tl.fr_layers.update(zip(LAYERS[1:], map(int, counts[1:])))
    if not len(result):
        return veg._empty()
    trees = (style == 1) | (style == 3)
    lon, lat = veg._to4326(x, y)
    qx = np.rint(x * 100).astype(np.int64)
    qy = np.rint(y * 100).astype(np.int64)
    group = np.where(style == 2, veg.G_FR_BANK, veg.G_SHRUB).astype(np.uint8)
    if trees.any():
        group[trees] = veg.canopy_groups(height[trees], lat[trees], lon[trees], cls[trees],
                                          qx[trees], qy[trees], np.ones(trees.sum(), bool), reference_lat=latitude)
        group[style == 3] = veg.G_POPLAR
    builder._tl.fr_layers.update(young_trees=int(trees.sum()), low_soil=int((style == 2).sum()),
                                  poplar=int((style == 3).sum()))
    out = veg.Items(lon, lat, height.astype(np.float32), np.where(trees, .12 * height + 1., .6 * height).astype(np.float32),
                    np.where(trees, veg.KIND_TREE, veg.KIND_BUSH).astype(np.uint8), group, rank.astype(np.float32),
                    (360. * veg._hash01(qx, qy, 137)).astype(np.float32),
                    (.84 + .32 * veg._hash01(qx, qy, 138)).astype(np.float32))
    out = veg._regional_shrubs(out, cls, under.astype(bool))
    middle = (out.rank < .32) & (out.height >= 1.15)
    screen = middle & (out.group == veg.G_SHRUB)
    maquis = middle & (out.group == veg._OVERHAUL_INDEX["maquis"])
    out.group[screen] = veg.G_FR_SCREEN
    out.group[maquis] = veg.G_FR_MAQUIS
    builder._tl.fr_layers.update(screen=int(screen.sum()), maquis_screen=int(maquis.sum()))
    # Location derived from evidence, species from the regional mix, height inferred.
    return veg._sourced(out, natural.S_DERIVED, natural.S_PRIOR, natural.S_DEFAULT)

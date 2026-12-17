"""Texture palette for generated ground in metropolitan France."""
from functools import lru_cache

DIR = "/levels/beamng_earth/art/terrains/fr_ground/"
PALETTE = DIR + "palette.json"
ROAD_PREFIX = "bne_fr_surface_"
ASPHALT_REPEAT_M = 4.0
MILLAU_ASPHALT = "bne_millau_asphalt"
ASPHALT_PLANAR = {"road_asphalt_2lane", "bne_bridge_asphalt", MILLAU_ASPHALT}
ASPHALT_COLOR = (.71, .71, .73)
CURB_REPEAT_M = .85
WALK_CONCRETE = {"sidewalk_concrete", "sidewalk1", "gutter1", "curbs", "bne_eu_curb"}
CURB_MATERIALS = {"curbs", "bne_eu_curb"}
WALK_REPEAT = {
    "sidewalk_concrete": 1.6, "sidewalk1": 1.6, "gutter1": 1.6,
    "bne_eu_walk_concrete": 1.6,
    "bne_eu_asphalt_walk": 2., "bne_eu_walk_light_asphalt": 2.,
    "bne_eu_walk_slabs": 2.4, "bne_eu_walk_pavers": 2., "bne_eu_walk_pavers_mixed": 2.,
    "bne_eu_walk_stone": 2.5, "bne_eu_walk_gravel": 2.,
    "italy_sidewalk_tiles": 1.6, "eca_bld_bricks_dark": 1.8,
    "bne_sidewalk_brick": 1.2, "bne_sidewalk_sett": 1.2,
    **dict.fromkeys(CURB_MATERIALS, CURB_REPEAT_M),
}
# These names can also mean a carriageway. Limit their walk projection to the separate sidewalk mesh.
WALK_ONLY_REPEAT = {"road_asphalt_2lane": ASPHALT_REPEAT_M, "italy_cobblestone": 2.5,
                    "m_gm_concrete_plain": 1.6, "m_dirty_ground": 2., "m_dirt_road": 2.}

# (fine relief, large-scale grain). The French furrows retain their own detail.
GROUND = {
    "bngEarthGroundAsphalt": ("asphalt", "asphalt_macro"),
    "bngEarthGroundGrass": ("meadow", "meadow_macro"),
    "bngEarthGroundDusty": ("chalk", "soil_macro"),
    "bngEarthGroundLoose": ("gravel", "soil_macro"),
    "bngEarthGroundRock": ("limestone", "rock_macro"),
    "bngEarthGroundSnow": ("snow", "snow_macro"),
    "bngEarthGroundMud": ("mud", "soil_macro"),
    "bngEarthGroundCobble": ("setts", "asphalt_macro"),
    "bngEarthGroundLawn": ("meadow", "meadow_macro"),
    "bngEarthGroundGolfRough": ("meadow", "meadow_macro"),
    "bngEarthGroundGolfFairway": ("meadow", "meadow_macro"),
    "bngEarthGroundGolfGreen": ("meadow", "meadow_macro"),
    "bngEarthGroundGolfBunker": ("sand", "snow_macro"),
    "bngEarthGroundPavers": ("pavers", "asphalt_macro"),
    "bngEarthGroundBrick": ("brick", "asphalt_macro"),
    "beamngEarthDirt": ("loam", "soil_macro"),
    "bngEarthGroundForest": ("litter", "meadow_macro"),
    "bngEarthGroundDryGrass": ("dry_grass", "meadow_macro"),
    "bngEarthGroundCrop": (None, "soil_macro"),
    "bngEarthGroundSand": ("sand", "snow_macro"),
    "bngEarthGroundFrenchCrop": (None, "soil_macro"),
    "bngEarthGroundWet": ("mud", "soil_macro"),
    "bngEarthGroundLavender": (None, "soil_macro"),
    # Keep the packed layer table complete. Only NZ terrain paints this forest-floor slot.
    "bngEarthGroundBush": ("litter", "meadow_macro"),
}

# Mesh surfaces are aliased only as they are serialized, after deciding their render and collision geometry.
ROAD = {
    "road_asphalt_2lane": ("asphalt", ASPHALT_COLOR),
    "italy_cobblestone": ("setts", (.88, .86, .83)),
    "m_gm_concrete_plain": ("concrete", (.80, .79, .78)),
    "m_dirt_road": ("loam", (.81, .72, .61)),
    "sidewalk_concrete": ("concrete", (.94, .92, .88)),
    "curbs": ("concrete", (.92, .91, .87)),
    "bne_eu_curb": ("concrete", (.12, .115, .11)),
    "sidewalk1": ("concrete", (.92, .89, .85)),
    "gutter1": ("concrete", (.83, .81, .77)),
    "italy_sidewalk_tiles": ("pavers", (1.0, .96, .87)),
    "eca_bld_bricks_dark": ("brick", (.92, .68, .54)),
    "m_dirty_ground": ("loam", (.80, .72, .63)),
    "bne_bridge_asphalt": ("asphalt", ASPHALT_COLOR),
    MILLAU_ASPHALT: ("asphalt", (.61, .61, .61)),
    "bne_highway_concrete": ("concrete", (.85, .84, .82)),
    "bne_bridge_concrete": ("concrete", (.95, .93, .88)),
    "bne_deck_concrete": ("concrete", (.80, .79, .78)),
    "bne_tunnel_inner": ("concrete", (.63, .60, .56)),
    "bne_tunnel_stone": ("limestone", (.82, .80, .70)),
    "bne_tunnel_stone_in": ("limestone", (.58, .55, .48)),
    "bne_tunnel_soil": ("meadow", (.63, .72, .53)),
    "bne_wall_scree": ("limestone", (.77, .76, .72)),
    "bne_rail_ballast": ("gravel", (.89, .81, .78)),
    "bne_rail_ballast_weedy": ("litter", (.72, .78, .56)),
    "bne_rail_ballast_grown": ("dry_grass", (.78, .76, .64)),
    "bne_rail_sleeper": ("concrete", (.83, .82, .80)),
    "bne_rail_sleeper_old": ("loam", (.79, .72, .66)),
    "bne_dirt_variation_01": ("loam", (.87, .74, .63)),
    "bne_dirt_variation_02": ("chalk", (.91, .84, .73)),
    "bne_dirt_variation_03": ("gravel", (.88, .79, .72)),
    "bne_dirt_variation_04": ("mud", (.79, .70, .60)),
    "bne_dirt_gravel": ("gravel", (.97, .93, .85)),
    "bne_edge_gravel": ("gravel", (.93, .88, .81)),
    "ECA_road_edge_dirt": ("chalk", (.90, .82, .69)),
    "m_road_edge_dirt_grass": ("meadow", (.71, .78, .56)),
    "bne_wear_tread": ("asphalt", (.57, .57, .59)),
    "bne_wear_tread2": ("asphalt", (.63, .63, .65)),
    "bne_wear_var_01": ("asphalt", (.84, .83, .84)),
    "bne_wear_var_02": ("asphalt", (.66, .66, .68)),
    "bne_wear_patchstrip": ("asphalt", (.63, .63, .65)),
    "bne_wear_sealed": ("asphalt", (.41, .41, .42)),
    "bne_wear_cracks": ("asphalt", (.41, .41, .42)),
    "bne_crack_line": ("asphalt", (.39, .39, .39)),
    "bne_spot_patch": ("asphalt", (.61, .61, .63)),
    "bne_spot_pothole": ("gravel", (.48, .47, .46)),
    "bne_spot_oil": ("asphalt", (.41, .41, .42)),
    "bne_spot_leaves": ("litter", (.80, .68, .53)),
    "road_crack": ("asphalt", (.40, .40, .41)),
    "repair1_west_coast_usa": ("asphalt", (.67, .67, .68)),
}

# The texture retains the original ribbon repeat or the turn-arrow quad's selected cell.
MARKINGS = {
    "line_white": ("paint", (.98, .97, .94)),
    "line_yellow": ("paint", (1., .79, .24)),
    "line_dashed_long": ("long_dash", (.98, .97, .94)),
    "crossing_white": ("zebra", (.98, .97, .94)),
    "crossings": ("zebra", (.98, .97, .94)),
    "roadmarkings1": ("arrows", (.98, .97, .94)),
}

ROAD_MASK = {
    "bne_edge_gravel": "edge", "ECA_road_edge_dirt": "edge", "m_road_edge_dirt_grass": "edge",
    "bne_wear_tread": "tread", "bne_wear_tread2": "tread",
    "bne_wear_var_01": "variation", "bne_wear_var_02": "variation", "bne_wear_patchstrip": "patch",
    "bne_wear_sealed": "seam", "bne_wear_cracks": "cracks", "bne_crack_line": "seam",
    "bne_spot_patch": "patch", "bne_spot_pothole": "pothole", "bne_spot_oil": "stain", "bne_spot_leaves": "leaves",
    "road_crack": "seam", "repair1_west_coast_usa": "patch",
}


def road_material(name):
    return ROAD_PREFIX + name if name in ROAD or name in MARKINGS else name


@lru_cache(maxsize=1)
def _asphalt_frame():
    from geodesy import EnuFrame
    return EnuFrame(46.5, 2.5)


def asphalt_uv(mesh, frame, origin, *, materials=ASPHALT_PLANAR):
    """Project opaque asphalt onto a 4 m grid shared by bridge and road tiles.

    Strip-shaped maps such as paint and wear keep their original UVs, including any second UV for masking.
    """
    import dnp
    import numpy as np

    p, t, uv, mats, material = mesh[:5]
    names = [name.removeprefix(ROAD_PREFIX) for name in mats]
    planar = np.array([name in materials for name in names])
    if not planar.any():
        return mesh
    surface = np.full(len(t), planar[0]) if material is None else planar[np.asarray(material, np.int64)]
    if not surface.any():
        return mesh
    asphalt = np.zeros(len(p), bool)
    asphalt[t[surface]] = True
    used = np.flatnonzero(asphalt)
    others = np.zeros(len(p), bool)
    others[t[~surface]] = True
    shared = used[others[used]]

    if frame is None:
        xy = p[used, :2] + np.asarray(origin)[:2]
        datum = np.asarray(origin)[:2]
    else:
        grid = _asphalt_frame()
        basis = grid.rot[:2]
        project = dnp.matmul(frame.rot, basis.T)
        # All tile frames refer to the same world. Discard whole repeats at the tile origin to keep float32 UVs small.
        datum = dnp.matmul(basis, frame.origin - grid.origin) + dnp.matmul(np.asarray(origin), project)
        xy = dnp.matmul(p[used], project) + datum
    uv = np.array(uv, dtype=np.float64, copy=True)
    original = uv[shared]
    uv[used] = xy / ASPHALT_REPEAT_M - np.floor(datum / ASPHALT_REPEAT_M)
    if frame is not None and MILLAU_ASPHALT in names and MILLAU_ASPHALT in materials:
        from geotiles import world_xy_map

        # Bridge XY stores the location at zero height. Project that location consistently in both LODs.
        millau = np.array([name == MILLAU_ASPHALT for name in names])
        millau_faces = np.full(len(t), millau[0]) if material is None else millau[np.asarray(material, np.int64)]
        vertices = np.unique(t[millau_faces])
        ground = world_xy_map(frame, grid, p[vertices, :2] + np.asarray(origin)[:2])
        base = world_xy_map(frame, grid, np.asarray(origin)[None, :2])
        uv[vertices] = ground / ASPHALT_REPEAT_M - np.floor(base / ASPHALT_REPEAT_M)
    extra = mesh[5:]
    if len(shared):
        # A shared edge needs two UVs without moving either triangle or widening the render/collision geometry.
        t = np.array(t, copy=True)
        remap = np.arange(len(p))
        remap[shared] = len(p) + np.arange(len(shared))
        t[~surface] = remap[t[~surface]]
        p = np.concatenate((p, p[shared]))
        uv = np.concatenate((uv, original))
        extra = tuple(np.concatenate((a, a[shared])) if a is not None else None for a in extra)
    return p, t, uv, mats, material, *extra


def walk_uv(mesh, frame, origin, *, sidewalk_mesh=False):
    """Tile pedestrian surfaces in world metres and unfold curb walls onto a vertical plane."""
    import dnp
    import numpy as np

    p, t, uv, mats, material = mesh[:5]
    if not len(t) or not len(mats):
        return mesh
    names = [name.removeprefix(ROAD_PREFIX) for name in mats]
    only = WALK_ONLY_REPEAT if sidewalk_mesh else {}
    scale = np.array([WALK_REPEAT.get(name, only.get(name, 0.)) for name in names])
    if not scale.any():
        return mesh
    repeats = np.full(len(t), scale[0]) if material is None else scale[np.asarray(material, np.int64)]
    if not repeats.any():
        return mesh
    datum = np.asarray(origin, np.float64)
    if frame is None:
        rotation = np.eye(3)
    else:
        grid = _asphalt_frame()
        rotation = dnp.matmul(frame.rot, grid.rot.T)
        datum = dnp.matmul(grid.rot, frame.origin - grid.origin) + dnp.matmul(datum, rotation)

    groups = [(np.flatnonzero(repeats == m), (0, 1), m)
              for m in np.unique(repeats) if m > 0. and m != CURB_REPEAT_M]
    curb = np.flatnonzero(repeats == CURB_REPEAT_M)
    if len(curb):
        q = p[t[curb]]
        normals = dnp.matmul(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), rotation)
        planes = np.argmax(np.abs(normals), axis=1)
        groups.extend((curb[planes == axis], dims, CURB_REPEAT_M)
                      for axis, dims in enumerate(((1, 2), (0, 2), (0, 1))))

    # Vertices shared by two projections need separate UVs. Keep their positions and secondary UVs identical.
    t = np.array(t, copy=True)
    out_uv = np.array(uv, dtype=np.float64, copy=True)
    used = np.zeros(len(p), bool)
    used[t[repeats == 0.]] = True
    copies, values = [], []
    size = len(p)
    for faces, dims, repeat in groups:
        if not len(faces):
            continue
        vertices, inverse = np.unique(t[faces], return_inverse=True)
        local = dnp.matmul(p[vertices], rotation[:, dims])
        phase = (datum[list(dims)] / repeat) % 1.
        mapped = local / repeat + phase
        shared = used[vertices]
        out_uv[vertices[~shared]] = mapped[~shared]
        if shared.any():
            originals = vertices[shared].copy()
            copies.append(originals)
            values.append(mapped[shared])
            vertices[shared] = size + np.arange(len(originals))
            size += len(originals)
            t[faces] = vertices[inverse].reshape(-1, 3)
        used[vertices[~shared]] = True
    extra = mesh[5:]
    if copies:
        copies = np.concatenate(copies)
        p = np.concatenate((p, p[copies]))
        out_uv = np.concatenate((out_uv, *values))
        extra = tuple(np.concatenate((a, a[copies])) if a is not None else None for a in extra)
    return p, t, out_uv, mats, material, *extra


def frame_in_france(frame, box):
    """Decide by the tile centre rather than the position of the active car."""
    import franceroads
    if not franceroads.ON:
        return False
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic((x0 + x1) / 2, (y0 + y1) / 2, 0.0)
    return in_france(float(lat), float(lon))


def asphalt_cache_parts(frame, box=None):
    """Keep old road and sidewalk UVs out of the stale-generation cache."""
    french = in_france(frame.lat0, frame.lon0) if box is None else frame_in_france(frame, box)
    return ("fr-asphalt-uv-v1", "fr-walk-uv-v1") if french else ()


def palette():
    layers = {}
    for name, (detail, macro) in GROUND.items():
        fields = layers[name] = {}
        for slot, kind in (("Detail", detail), ("Macro", macro)):
            if kind:
                fields[f"baseColor{slot}Tex"] = f"{DIR}{kind}_b.png"
                fields[f"normal{slot}Tex"] = f"{DIR}{kind}_nm.png"
            fields[f"roughness{slot}Tex"] = f"{DIR}neutral.png"
            fields[f"ao{slot}Tex"] = f"{DIR}neutral.png"
    # These slots own seasonal plant placement, not the soil underneath. The terrain prefill and
    # the client's French palette must agree on both maps or the first block repacks the textures.
    for name in ("bngEarthGroundCrop", "bngEarthGroundLavender"):
        for channel, suffix in (("baseColor", "b"), ("normal", "nm")):
            layers[name][channel + "DetailTex"] = f"/levels/beamng_earth/art/terrains/bngEarth_fr_plowed_{suffix}.png"
    return layers


def in_france(lat, lon):
    """Use the tester's French scenery gate and the bundled national boundary."""
    import franceroads
    if not franceroads.ON or not (41.2 < lat < 51.2 and -5.6 < lon < 10.0):
        return False
    return _country(lat, lon) == "FR"


@lru_cache(maxsize=4096)
def _country(lat, lon):
    import countrybounds
    index = countrybounds.cached()
    if not isinstance(index, countrybounds.Absent):
        return index.at(lat, lon)
    # The tester can work offline with the checked-in departmental polygons.
    import house_regions
    try:
        return "FR" if house_regions.department(lat, lon) else None
    except OSError:
        return None

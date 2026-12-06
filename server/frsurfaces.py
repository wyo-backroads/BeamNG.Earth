"""Texture palette for generated ground in metropolitan France."""
from functools import lru_cache

DIR = "/levels/beamng_earth/art/terrains/fr_ground/"
PALETTE = DIR + "palette.json"
ROAD_PREFIX = "bne_fr_surface_"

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
    "bngEarthGroundCrop": ("loam", "soil_macro"),
    "bngEarthGroundSand": ("sand", "snow_macro"),
    "bngEarthGroundFrenchCrop": (None, "soil_macro"),
}

# Mesh surfaces are aliased only as they are serialized, after deciding their render and collision geometry.
ROAD = {
    "road_asphalt_2lane": ("asphalt", (.72, .72, .74)),
    "italy_cobblestone": ("setts", (.88, .86, .83)),
    "m_gm_concrete_plain": ("concrete", (.80, .79, .78)),
    "m_dirt_road": ("loam", (.81, .72, .61)),
    "sidewalk_concrete": ("concrete", (.94, .92, .88)),
    "curbs": ("concrete", (.92, .91, .87)),
    "sidewalk1": ("concrete", (.92, .89, .85)),
    "gutter1": ("concrete", (.83, .81, .77)),
    "italy_sidewalk_tiles": ("pavers", (1.0, .96, .87)),
    "eca_bld_bricks_dark": ("brick", (.92, .68, .54)),
    "m_dirty_ground": ("loam", (.80, .72, .63)),
    "bne_bridge_asphalt": ("asphalt", (.70, .70, .72)),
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


def frame_in_france(frame, box):
    """Decide by the tile centre rather than the position of the active car."""
    import franceroads
    if not franceroads.ON:
        return False
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic((x0 + x1) / 2, (y0 + y1) / 2, 0.0)
    return in_france(float(lat), float(lon))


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

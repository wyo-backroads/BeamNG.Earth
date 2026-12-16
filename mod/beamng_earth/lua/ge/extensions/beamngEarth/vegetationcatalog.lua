-- The optional stock vegetation palette from the biome-based stream. Legacy scene props keep their own catalogue.
local M = {}
local ECA = '/levels/east_coast_usa/art/shapes/'
local WCA = '/levels/west_coast_usa/art/shapes/'
local UT = '/levels/utah/art/shapes/'
local JV = '/levels/johnson_valley/art/shapes/'
local JRI = '/levels/jungle_rock_island/art/shapes/'
local IT = '/levels/italy/art/shapes/'
local ATT = '/levels/automation_test_track/art/shapes/'
local SIR = '/levels/small_island/art/shapes/rocks/groundcover_rocks/'

local STOCK = {
  deciduous = {
    { ECA .. 'trees/trees_oak/tree_oak_sml_a', 8.6 }, { ECA .. 'trees/trees_oak/tree_oak_sml_b', 9.5 },
    { ECA .. 'trees/trees_aspen/tree_aspen_small_a', 8.3 }, { ECA .. 'trees/trees_aspen/tree_aspen_small_c', 9.7 },
    { ECA .. 'trees/trees_beech/tree_beech_small_c', 9.9 },
    { ECA .. 'trees/trees_oak/tree_oak_large_b', 15.9 }, { ECA .. 'trees/trees_oak/tree_oak_large_c', 15.5 },
    { ECA .. 'trees/trees_oak/tree_oak_forest_a', 15.9 }, { ECA .. 'trees/trees_oak/tree_oak_forest_b', 16.0 },
    { ECA .. 'trees/trees_beech/tree_beech_large_c', 17.4 }, { ECA .. 'trees/trees_aspen/tree_aspen_forest_b', 18.5 },
    { ECA .. 'trees/trees_beech/tree_beech_forest_a', 20.2 }, { ECA .. 'trees/trees_beech/tree_beech_large_b', 21.1 },
    { ECA .. 'trees/trees_aspen/tree_aspen_small_low', 6.05 }, { ECA .. 'trees/trees_beech/tree_beech_bush_e', 6.51 },
    { ECA .. 'trees/trees_beech/tree_beech_bush_d', 7.23 }, { ECA .. 'trees/trees_aspen/tree_aspen_small_b', 8.18 },
    { ECA .. 'trees/trees_aspen/tree_aspen_small_d', 10.37 }, { ECA .. 'trees/trees_beech/tree_beech_small_b', 11.6 },
    { ECA .. 'trees/trees_beech/tree_beech_small_d', 13.32 }, { ECA .. 'trees/trees_beech/tree_beech_forest_b', 21.75 },
  },
  conifer = {
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_small_b', 11.2 }, { ECA .. 'trees/trees_douglasfir/tree_douglasfir_small_a', 13.4 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_c', 18.9 }, { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_a', 19.6 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_b', 21.4 }, { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_d', 21.7 },
    { IT .. 'trees/trees_italy/scots_pine', 18.9 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_small_d', 5.01 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_small_c', 7.78 },
  },
  shrub = {
    { ECA .. 'trees/ECA_coast_bush/generibush', 1.8 }, { ECA .. 'trees/trees_aspen/tree_aspen_bush_a', 2.2 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_bush_a', 2.7 }, { ECA .. 'trees/trees_oak/tree_oak_bush_c', 3.1 },
    { ECA .. 'trees/trees_beech/tree_beech_bush_b', 3.3 }, { ECA .. 'trees/trees_beech/tree_beech_bush_c', 3.9 },
    { ECA .. 'trees/trees_oak/tree_oak_bush_b', 4.1 },
    { ECA .. 'trees/trees_beech/tree_beech_bush_a', 1.2 }, { ECA .. 'trees/trees_oak/tree_oak_bush_a', 1.26 },
    { ECA .. 'trees/ECA_coast_bush/generibush_small', 2.09 },
    { ECA .. 'trees/trees_aspen/tree_aspen_bush_b', 2.47 },
    { ECA .. 'trees/trees_aspen/tree_aspen_bush_c', 3.27 },
  },
  rock = {
    { ECA .. 'rocks/eca_rock_small', 0.6 }, { ECA .. 'rocks/rock_01_a_large_a', 0.7 }, { ECA .. 'rocks/eca_rock_small_2', 0.9 },
    { ECA .. 'rocks/eca_rock_medium_1', 1.5 }, { ECA .. 'rocks/eca_rock_medium_2', 1.6 }, { ECA .. 'rocks/eca_rock_big_narrow', 1.9 },
    { ECA .. 'rocks/eca_rock_big_wide', 1.9 },
    { SIR .. 'GC_rock_01_a_small_a', 0.18 }, { SIR .. 'GC_rock_boulder_01', 0.25 }, { SIR .. 'GC_rock_boulder_02', 0.27 },
  },
  pine_west = {
    { WCA .. 'trees/trees_conifer/pine_radiata_small', 8.6 }, { WCA .. 'trees/trees_conifer/pine_radiata_forest', 13.3 },
    { WCA .. 'trees/trees_conifer/pine_radiata_large', 13.2 }, { WCA .. 'trees/trees_conifer/pine_radiata_weathered', 13.2 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_a', 19.6 }, { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_d', 21.7 },
    { IT .. 'trees/trees_italy/scots_pine', 18.9 }, { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_b', 21.4 },
  },
  redwood = {
    { WCA .. 'trees/trees_conifer/redwood_split', 38.1 }, { WCA .. 'trees/trees_conifer/redwood_tall', 38.5 },
    { WCA .. 'trees/trees_conifer/redwood_broad', 38.5 },
  },
  palm = {
    { JRI .. 'trees/trees_palm/palm_tiny', 3.0 },
    { JRI .. 'trees/trees_palm/palm_small', 8.9 }, { JRI .. 'trees/trees_palm/palm_short', 9.1 },
    { JRI .. 'trees/trees_palm/palm_bend_sml', 10.24 }, { JRI .. 'trees/trees_palm/palm_medium', 18.0 },
    { JRI .. 'trees/trees_palm/palm_bend', 18.8 }, { JRI .. 'trees/trees_palm/palm_tall', 25.3 },
  },
  juniper = {
    { UT .. 'trees/Juniper/Juniper_bush_large_01', 2.6 }, { UT .. 'trees/Juniper/Juniper_tree_04', 4.5 },
    { UT .. 'trees/Juniper/Juniper_tree_03', 5.2 }, { UT .. 'trees/Juniper/Juniper_tree_01', 6.3 },
    { UT .. 'trees/Juniper/Juniper_tree_02', 7.4 }, { UT .. 'trees/Juniper/Juniper_ancient_01', 7.5 },
    { UT .. 'trees/Juniper/Juniper_bush_large_dry_01', 2.65 },
    { UT .. 'trees/Juniper/Juniper_bush_small_dry_03', 2.85 }, { UT .. 'trees/Juniper/Juniper_bush_large_dry_02', 2.89 },
  },
  desert_shrub = {
    { UT .. 'groundcover/s_gc_utah_grey_bush_01', 0.7 }, { JV .. 'groundcover/s_gc_jv_dry_bush_01', 0.7 },
    { UT .. 'groundcover/s_gc_utah_grey_bush_03', 1.0 },
    { JV .. 'groundcover/s_gc_jv_dry_bush_03', 1.0 }, { UT .. 'trees/Juniper/Juniper_bush_small_01', 1.2 },
    { UT .. 'trees/Juniper/Juniper_bush_small_dry_01', 2.0 }, { UT .. 'trees/Juniper/Juniper_bush_medium_01', 2.4 },
    { JV .. 'trees/deserttrees/deserttree_bush_medium', 2.9 },
    { UT .. 'trees/Juniper/Juniper_bush_small_02', 2.15 }, { JV .. 'trees/deserttrees/deserttree_bush_medium_dead', 2.5 },
    { UT .. 'groundcover/s_gc_dead_bush_02', 0.71 }, { JV .. 'groundcover/s_gc_jv_dry_bush_04', 1.06 },
    { WCA .. 'trees/grassclump_large', 1.2 },
    { UT .. 'trees/Juniper/Juniper_bush_small_dry_02', 2.15 },
    { UT .. 'groundcover/s_gc_dead_bush_01', 0.37 }, { UT .. 'groundcover/s_gc_utah_grey_bush_02', 0.71 },
    { JV .. 'groundcover/s_gc_jv_dry_bush_02', 0.71 }, { UT .. 'groundcover/s_gc_dry_plant_03', 0.99 },
    { UT .. 'groundcover/s_gc_utah_grey_bush_04', 1.06 },
    { UT .. 'trees/Juniper/Juniper_dead_branch_01', 1.28 },
    { UT .. 'trees/Juniper/Juniper_bush_small_dry_03', 2.85 }, { UT .. 'trees/Juniper/Juniper_bush_large_dry_02', 2.89 },
    { JV .. 'groundcover/s_gc_dry_grass_01', 0.71 }, { JV .. 'groundcover/s_gc_dry_grass_02', 1.06 },
    { UT .. 'groundcover/s_gc_dry_plant_01', 0.71 }, { JV .. 'groundcover/s_gc_jv_dry_plant_03', 0.99 },
    { UT .. 'groundcover/s_gc_white_flower_02', 0.48 }, { UT .. 'groundcover/s_gc_white_flower_01', 0.74 },
  },
  desert_rock = {
    { UT .. 'rocks/rock_01_a_small_a', 0.3 }, { UT .. 'rocks/utah_rock_flat_a', 0.5 }, { UT .. 'rocks/utah_boulder_5', 0.6 },
    { JV .. 'rocks/s_rocks_desert_small_01', 0.9 }, { JV .. 'rocks/s_rocks_desert_medium_03', 1.4 },
    { UT .. 'rocks/utah_boulder_3', 1.7 }, { UT .. 'rocks/utah_boulder_1', 1.9 }, { JV .. 'rocks/s_rocks_desert_medium_01', 2.1 },
    { UT .. 'groundcover/pebbles/s_cg_pebble_01', 0.13 }, { SIR .. 'GC_rock_boulder_01', 0.25 },
    { UT .. 'groundcover/pebbles/s_cg_pebble_05', 0.45 }, { UT .. 'groundcover/pebbles/s_cg_pebble_03', 0.7 },
    { UT .. 'groundcover/pebbles/s_cg_pebble_02', 0.65 }, { UT .. 'groundcover/pebbles/s_cg_pebble_04', 0.73 },
  },
  mediterranean = {
    { IT .. 'trees/trees_italy/olive', 4.3 }, { IT .. 'trees/trees_italy/cypress_tree', 7.2 },
    { IT .. 'trees/trees_italy/cork_oak_medium', 11.2 }, { IT .. 'trees/trees_italy/maritime_pine_2', 11.9 },
    { IT .. 'trees/trees_italy/maritime_pine', 12.0 }, { IT .. 'trees/trees_italy/cork_oak_large_1', 13.9 },
    { IT .. 'trees/trees_italy/maritime_pine_bush', 5.05 },
    { IT .. 'trees/trees_italy/scraggly_2', 8.52 }, { IT .. 'trees/trees_italy/scraggly', 9.55 },
    { IT .. 'trees/trees_italy/cork_oak_filler_small', 10.1 }, { IT .. 'trees/trees_italy/scraggly_tree_filler_1', 10.7 },
    { IT .. 'trees/trees_italy/cork_oak_filler_large', 13.42 },
  },
  savanna = {
    { JV .. 'trees/deserttrees/deserttree_bush_medium', 2.9 },
    { IT .. 'trees/trees_italy/scraggly_2', 8.52 }, { IT .. 'trees/trees_italy/scraggly', 9.55 },
    { JRI .. 'trees/trees_tropical_2/tro_tree_2_filler', 20.2 },
    { JRI .. 'trees/trees_tropical_1/tro_tree_1_huge', 20.6 },
    { JV .. 'trees/deserttrees/deserttree_dead', 10.61 },
  },
  laurel = {
    { JRI .. 'trees/trees_tropical_2/tro_tree_2_tiny', 6.13 },
    { IT .. 'trees/trees_italy/cork_oak_medium', 11.2 }, { IT .. 'trees/trees_italy/cork_oak_large_1', 13.9 },
    { JRI .. 'trees/trees_tropical_2/tro_tree_2_medium', 18.53 },
  },
  pine_maritime = {
    { IT .. 'trees/trees_italy/maritime_pine_bush', 5.05 }, { IT .. 'trees/trees_italy/maritime_pine_2', 11.9 },
    { IT .. 'trees/trees_italy/maritime_pine', 12.0 }, { IT .. 'trees/trees_italy/scots_pine', 18.9 },
  },
  conifer_clump = { { ECA .. 'trees/trees_douglasfir/tree_douglasfir_group_low', 22.6 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_group', 23.09 } },
  deciduous_clump = {
    { ECA .. 'trees/trees_oak/tree_oak_forest_group', 18.4 }, { ECA .. 'trees/trees_beech/tree_beech_forest_group', 23.8 },
    { ECA .. 'trees/trees_beech/tree_beech_small_forest_group', 14.17 }, { ECA .. 'trees/trees_aspen/tree_aspen_forest_group', 20.1 },
  },
  mediterranean_clump = { { IT .. 'trees/trees_italy/cork_oak_filler_center', 14.14 } },
  poplar = { { ATT .. 'trees/trees_poplar/s_poplar_large_01', 16.5 }, { ATT .. 'trees/trees_poplar/s_poplar_large_02', 23.1 },
    { ATT .. 'trees/trees_poplar/s_poplar_large_03', 23.03 } },
  creosote = { { ATT .. 'trees/trees_shrub/shrub_c', 1.15 }, { ATT .. 'trees/trees_shrub/shrub_b', 1.63 },
    { WCA .. 'trees/spanishbayonet1', 1.6 }, { WCA .. 'trees/spanishbayonet2', 1.6 },
    { ATT .. 'trees/trees_shrub/shrub_a', 2.43 },
    { WCA .. 'trees/trees_shrub/shrub_e', 3.18 }, { WCA .. 'trees/trees_shrub/shrub_f', 3.21 },
    { WCA .. 'trees/trees_shrub/shrub_d', 3.78 }, { WCA .. 'trees/trees_shrub/shrub_g', 5.02 } },
  birch = {
    { ECA .. 'trees/trees_aspen/tree_aspen_small_low', 6.05 }, { ECA .. 'trees/trees_aspen/tree_aspen_small_b', 8.18 },
    { ECA .. 'trees/trees_aspen/tree_aspen_small_a', 8.3 }, { ECA .. 'trees/trees_aspen/tree_aspen_small_c', 9.7 },
    { ECA .. 'trees/trees_aspen/tree_aspen_small_d', 10.37 }, { ECA .. 'trees/trees_aspen/tree_aspen_large_b', 10.43 },
    { ECA .. 'trees/trees_aspen/tree_aspen_large_a', 10.45 }, { ECA .. 'trees/trees_aspen/tree_aspen_forest_a', 15.62 },
    { ECA .. 'trees/trees_aspen/tree_aspen_forest_b', 18.5 },
    { ECA .. 'trees/trees_aspen/tree_aspen_small_low_group', 6.03 },
  },
  oak = {
    { ECA .. 'trees/trees_oak/tree_oak_sml_a', 8.6 }, { ECA .. 'trees/trees_oak/tree_oak_sml_b', 9.5 },
    { ECA .. 'trees/trees_oak/tree_oak_large_c', 15.5 },
    { ECA .. 'trees/trees_oak/tree_oak_large_b', 15.9 }, { ECA .. 'trees/trees_oak/tree_oak_forest_a', 15.9 },
    { ECA .. 'trees/trees_oak/tree_oak_forest_b', 16.0 },
  },
  beech = {
    { ECA .. 'trees/trees_beech/tree_beech_bush_e', 6.51 }, { ECA .. 'trees/trees_beech/tree_beech_bush_d', 7.23 },
    { ECA .. 'trees/trees_beech/tree_beech_small_c', 9.9 }, { ECA .. 'trees/trees_beech/tree_beech_small_b', 11.6 },
    { ECA .. 'trees/trees_beech/tree_beech_small_d', 13.32 }, { ECA .. 'trees/trees_beech/tree_beech_large_c', 17.4 },
    { ECA .. 'trees/trees_beech/tree_beech_forest_a', 20.2 }, { ECA .. 'trees/trees_beech/tree_beech_large_b', 21.1 },
    { ECA .. 'trees/trees_beech/tree_beech_forest_b', 21.75 },
  },
  pine_eu = {
    { WCA .. 'trees/trees_conifer/pine_radiata_small', 8.6 },
    { WCA .. 'trees/trees_conifer/pine_radiata_large', 13.2 }, { WCA .. 'trees/trees_conifer/pine_radiata_weathered', 13.2 },
    { IT .. 'trees/trees_italy/scots_pine', 18.9 },
    { IT .. 'trees/trees_italy/scots_pine_filler', 14.21 },
  },
  spruce = {
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_small_d', 5.01 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_small_c', 7.78 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_small_b', 11.2 }, { ECA .. 'trees/trees_douglasfir/tree_douglasfir_small_a', 13.4 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_c', 18.9 }, { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_a', 19.6 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_b', 21.4 }, { ECA .. 'trees/trees_douglasfir/tree_douglasfir_large_d', 21.7 },
  },
  snag_broad = { { ECA .. 'trees/trees_oak/tree_oak_dead_b', 8.7 }, { ECA .. 'trees/trees_oak/tree_oak_dead_a', 12.54 } },
  snag_conifer = { { ECA .. 'trees/trees_douglasfir/tree_douglasfir_dead_02', 13.96 } },
  oak_veteran = { { ECA .. 'trees/trees_oak/tree_oak_large_a', 13.22 } },
  tro_giant = { { JRI .. 'trees/trees_tropical_2/tro_tree_2_filler_04', 24.26 } },
  palm_dry = {
    { WCA .. 'trees/trees_palm/fanpalm_short', 10.6 }, { WCA .. 'trees/trees_palm/fanpalm_skirt', 11.7 },
    { IT .. 'trees/trees_italy/italy_palm_1_short', 11.74 }, { WCA .. 'trees/trees_palm/fanpalm_full', 13.8 },
    { IT .. 'trees/trees_italy/italy_palm_1', 13.77 }, { WCA .. 'trees/trees_palm/fanpalm_tall', 18.5 },
    { WCA .. 'trees/trees_palm/fanpalm_slim', 20.8 },
  },
  birch_clump = { { ECA .. 'trees/trees_aspen/tree_aspen_forest_group', 20.1 } },
  maquis = {
    { UT .. 'groundcover/s_gc_utah_grey_bush_01', 0.7 }, { UT .. 'groundcover/s_gc_utah_grey_bush_03', 1.0 },
    { UT .. 'trees/Juniper/Juniper_bush_small_01', 1.2 },
    { UT .. 'trees/Juniper/Juniper_bush_medium_01', 2.4 },
    { IT .. 'trees/trees_italy/cork_oak_bush_medium', 3.04 }, { IT .. 'trees/trees_italy/scraggly_bush', 3.8 },
    { IT .. 'trees/trees_italy/cork_oak_bush_large', 5.7 }, { IT .. 'trees/trees_italy/tall_plant_bush', 5.93 },
  },
  shrub_north = {
    { UT .. 'trees/Juniper/Juniper_bush_small_01', 1.2 },
    { ECA .. 'trees/trees_aspen/tree_aspen_bush_a', 2.2 }, { ECA .. 'trees/trees_aspen/tree_aspen_bush_b', 2.47 },
    { UT .. 'trees/Juniper/Juniper_bush_large_01', 2.6 }, { ECA .. 'trees/trees_douglasfir/tree_douglasfir_bush_a', 2.7 },
    { ECA .. 'trees/trees_aspen/tree_aspen_bush_c', 3.27 },
  },
  shrub_tropical = {
    { JRI .. 'trees/trees_palm/palm_tiny', 3.0 }, { JRI .. 'trees/bush_tropical_1/tro_tree_1_bush_large', 3.38 },
    { JRI .. 'trees/bush_tropical_1/tro_bush_small', 3.9 }, { JRI .. 'trees/trees_tropical_2/tro_tree_2_bush_huge', 3.95 },
  },
  tro_understory = {
    { JRI .. 'trees/tropical_wide_leaves/tropical_plant_02_a', 2.77 }, { JRI .. 'trees/trees_palm/palm_tiny', 3.0 },
    { JRI .. 'trees/tropical_wide_leaves/tropical_plant_03_e', 3.19 }, { JRI .. 'trees/tropical_wide_leaves/tropical_plant_03_a', 3.33 },
    { JRI .. 'trees/tropical_wide_leaves/tropical_plant_01_b', 3.64 },
    { JRI .. 'trees/vines/vine_bush_small', 0.55 }, { JRI .. 'trees/vines/vine_bush_wide', 0.92 },
    { JRI .. 'trees/vines/vine_bush_large', 1.25 }, { JRI .. 'trees/tropical_wide_leaves/tropical_plant_03_b', 2.5 },
    { JRI .. 'trees/vines/vine_bush_wide_b', 1.12 },
    { JRI .. 'trees/tropical_wide_leaves/tropical_plant_02_b', 3.2 }, { JRI .. 'trees/tropical_wide_leaves/tropical_plant_03_d', 4.48 },
    { JRI .. 'trees/tropical_wide_leaves/tropical_plant_01_a', 5.99 }, { JRI .. 'trees/tropical_wide_leaves/tropical_plant_03_c', 6.21 },
    { JRI .. 'trees/tropical_wide_leaves/tropical_plant_01_c', 6.41 },
  },
  tro_thicket = { { JRI .. 'trees/bush_tropical_2/tro_bush_2_small', 6.6 } },
  deadwood_tropical = {
    { JRI .. 'trees/trees_palm/deadpalm_03', 1.0 }, { JRI .. 'trees/trees_palm/deadpalm_02', 1.25 },
    { JRI .. 'trees/trees_palm/deadpalm_01', 1.5 }, { JRI .. 'trees/vines/vine_ground_medium', 1.6 },
    { JRI .. 'trees/vines/vine_ground_large', 1.75 }, { JRI .. 'trees/vines/vine_ground_small', 1.1 },
    { JRI .. 'trees/trees_tropical_2/deadbranch_02', 2.0 }, { JRI .. 'trees/trees_tropical_2/deadbranch_04', 2.25 },
    { JRI .. 'trees/trees_tropical_2/deadbranch_03', 2.5 }, { JRI .. 'trees/trees_tropical_2/deadbranch_01', 2.75 },
    { JRI .. 'trees/trees_tropical_1/tro_tree_1_fallen', 2.95 },
  },
  deadwood = {
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_chopped', 1.0 }, { ECA .. 'trees/trees_douglasfir/fir_dead_branches', 1.51 },
    { ECA .. 'trees/trees_beech/tree_beech_dead_a', 2.07 }, { ECA .. 'trees/trees_beech/tree_beech_dead_b', 2.98 },
    { ECA .. 'trees/trees_douglasfir/tree_douglasfir_dead', 2.9 },
  },
  oak_clump = { { ECA .. 'trees/trees_oak/tree_oak_forest_group', 18.4 } },
  beech_clump = { { ECA .. 'trees/trees_beech/tree_beech_forest_group', 23.8 },
    { ECA .. 'trees/trees_beech/tree_beech_small_forest_group', 14.17 } },
  tropical = {
    { JRI .. 'trees/bush_tropical_1/tro_bush_huge', 5.5 },
    { JRI .. 'trees/trees_tropical_2/tro_tree_2_filler', 20.2 }, { JRI .. 'trees/trees_tropical_1/tro_tree_1_huge', 20.6 },
    { JRI .. 'trees/trees_tropical_1/tro_tree_1_filler', 33.0 },
    { JRI .. 'trees/bush_tropical_2/tro_bush_2_tiny', 5.19 }, { JRI .. 'trees/trees_tropical_2/tro_tree_2_tiny', 6.13 },
    { JRI .. 'trees/bush_tropical_2/tro_bush_2_tiny_b', 6.45 },
    { JRI .. 'trees/trees_tropical_2/tro_tree_2_medium', 18.53 }, { JRI .. 'trees/trees_tropical_1/tro_tree_1_filler_02', 29.62 },
    { JRI .. 'trees/trees_tropical_2/tro_tree_2_tall', 32.28 },
    { JRI .. 'trees/trees_tropical_2/tro_tree_2_tall_02', 26.98 },
    { JRI .. 'trees/trees_tropical_2/tro_tree_2_filler_03', 30.15 }, { JRI .. 'trees/trees_tropical_2/tro_tree_2_filler_02', 33.11 },
    { JRI .. 'trees/trees_tropical_2/tro_tree_2_large', 20.88 },
  },
}

M.FAR_RINGS = { { 300, 1.0 }, { 700, 0.6 }, { 1500, 0.35 }, { 2500, 0.2 }, { 4000, 0.12 }, { 1e9, 0.07 } }
M.FAR_ONLY = { birch_clump = true, oak_clump = true, beech_clump = true }
M.NEAR_CAPS = { fr_bank = 250, fr_screen = 430, fr_maquis = 430, maquis = 250, shrub_north = 250, shrub_tropical = 250, tro_understory = 250, deadwood = 150,
  deadwood_tropical = 150, tro_thicket = 250, desert_shrub_hot = 250 }
local EXTRA_MATERIALS = { JRI .. 'trees/tropical_wide_leaves', JRI .. 'trees/vines', UT .. 'groundcover/pebbles', SIR }

-- Trees that need a forest around their roots or stripped trunks are excluded from the open variants.
local FOREST_ONLY = { '_forest', 'filler', 'tree_oak_large_', 'douglasfir_large_c', 'douglasfir_large_d',
  'douglasfir_small_a', 'pine_radiata_weathered' }
local FOREST_ONLY_NAMES = { tro_tree_1_huge = true, tro_tree_2_medium = true, tro_tree_2_tall = true }
function M.forestOnly(shape)
  if FOREST_ONLY_NAMES[shape:match('([^/]+)$') or ''] then return true end
  for _, name in ipairs(FOREST_ONLY) do
    if shape:find(name, 1, true) then return true end
  end
  return false
end

local function selectShapes(source, omit)
  local out = {}
  for _, v in ipairs(source) do
    if not omit or not omit(v[1]) then out[#out + 1] = { v[1], v[2] } end
  end
  return out
end

function M.build(legacy)
  local groups = {}
  for g, list in pairs(STOCK) do groups[g] = selectShapes(list) end
  -- Share the same stock meshes and materials. A small stable subset of
  -- the taller shrubs keeps the silhouette when the low plants fall away.
  groups.fr_bank = { groups.shrub[1] }
  groups.fr_screen = { groups.shrub[1], groups.shrub[2] }
  groups.fr_maquis = { groups.maquis[1], groups.maquis[2] }
  groups.olive = selectShapes(legacy.olive)
  groups.holm_oak = selectShapes(legacy.holm_oak)
  for _, g in ipairs({ 'deciduous', 'oak', 'birch', 'beech', 'pine_west', 'mediterranean', 'tropical', 'conifer',
    'spruce', 'pine_eu' }) do
    groups[g .. '_open'] = selectShapes(groups[g], M.forestOnly)
  end
  groups.desert_shrub_hot = selectShapes(groups.desert_shrub, function(shape) return shape:find('/Juniper/', 1, true) end)
  return groups
end

M.VARIANT_WINDOWS = { { 0.8, 1.25 }, { 0.75, 1.5 }, { 0.75, 1.8 } }
M.MIN_VARIANTS = 3
local function frac(x) return x - math.floor(x) end
function M.variedHeight(h, rank)
  local tri = frac(rank * 15485.863) + frac(rank * 32452.843) - 1.0
  return h * (1.0 + 0.15 * tri)
end

local CONIFERS = { conifer = true, conifer_open = true, spruce = true, spruce_open = true, pine_eu = true,
  pine_eu_open = true, pine_west = true, pine_west_open = true, redwood = true, pine_maritime = true,
  snag_conifer = true, conifer_clump = true }
local BUSHES = { fr_bank = true, fr_screen = true, fr_maquis = true, shrub = true, maquis = true, shrub_north = true, shrub_tropical = true, tro_understory = true,
  fern = true, desert_shrub = true, desert_shrub_hot = true, creosote = true }
function M.lean(group, rank)
  if group == 'deadwood' or group == 'deadwood_tropical' then return 0, 0 end
  local maxDeg = CONIFERS[group] and 1.2 or BUSHES[group] and 5.0 or 3.0
  local u = frac(rank * 48611.27)
  local a, dir = math.rad(maxDeg * u * u), 2 * math.pi * frac(rank * 70001.913)
  return a * math.cos(dir), a * math.sin(dir)
end

-- Keep evergreen and tinted variants independent of the stock maps' material names. The copied material is in place
-- before a shape imports, so its distant imposter also uses the new color. Stock files come from the game's VFS.
M.HOLM_OAK_MATS = { oak_leaves_01 = 'bne_holm_oak_leaves_01', oak_leaves_02 = 'bne_holm_oak_leaves_02',
  m_oak_leaves_distant = 'bne_holm_oak_leaves_distant', m_oak_leaves_02_distant = 'bne_holm_oak_leaves_02_distant' }
local ITM = IT .. 'trees/trees_italy/main.materials.json'
local COPY = '/temp/beamngEarth/shapes/'
M.SHAPE_COPIES = {
  { stock = IT .. 'trees/trees_italy/holm_oak_city_small', out = COPY .. 'holm_oak_city_small_v1', h = 5.6,
    group = 'mediterranean_open', matfile = ITM, mats = M.HOLM_OAK_MATS },
  { stock = IT .. 'trees/trees_italy/holm_oak_city_tall', out = COPY .. 'holm_oak_city_tall_v1', h = 9.7,
    group = 'mediterranean_open', matfile = ITM, mats = M.HOLM_OAK_MATS },
  -- (2026-11-24, the user: "we can fix it the same way") the holm oak woods (the encinares, the macchia, Dalmatia's
  -- coast): Italy's holm oak in the woods and in the open, its crowd-grown fillers in the woods only (their names keep
  -- the filler mark), its young bushes in the maquis, its filler group as the far clump beside the cork oaks'
  { stock = IT .. 'trees/trees_italy/holm_oak', out = COPY .. 'holm_oak_v1', h = 12.86,
    group = { 'mediterranean', 'mediterranean_open' }, matfile = ITM, mats = M.HOLM_OAK_MATS },
  { stock = IT .. 'trees/trees_italy/holm_oak_filler_2', out = COPY .. 'holm_oak_filler_2_v1', h = 11.17,
    group = 'mediterranean', matfile = ITM, mats = M.HOLM_OAK_MATS },
  { stock = IT .. 'trees/trees_italy/holm_oak_filler_1', out = COPY .. 'holm_oak_filler_1_v1', h = 16.32,
    group = 'mediterranean', matfile = ITM, mats = M.HOLM_OAK_MATS },
  { stock = IT .. 'trees/trees_italy/holm_oak_bush', out = COPY .. 'holm_oak_bush_v1', h = 5.86,
    group = 'maquis', matfile = ITM, mats = M.HOLM_OAK_MATS },
  { stock = IT .. 'trees/trees_italy/holm_oak_bush_huge', out = COPY .. 'holm_oak_bush_huge_v1', h = 7.14,
    group = 'maquis', matfile = ITM, mats = M.HOLM_OAK_MATS },
  { stock = IT .. 'trees/trees_italy/holm_oak_filler_center', out = COPY .. 'holm_oak_filler_center_v1', h = 13.91,
    group = 'mediterranean_clump', matfile = ITM, mats = M.HOLM_OAK_MATS },
  { stock = IT .. 'trees/trees_italy/fluffy_bush', out = COPY .. 'fluffy_bush_v1', h = 2.47, group = 'maquis',
    matfile = ITM, mats = { fluffy = 'bne_fluffy_v1' }, tint = { bne_fluffy_v1 = { 0.74, 0.8, 0.62 } } },
  -- (replace: the copy stands for the stock shape in every group) Italy's olive: a silvery grey-green (~0.44 0.50
  -- 0.31), right near, but its far imposter has no shade of its own crown and shone off the hills (the user,
  -- 2026-11-23): its leaves a little darker, its distant LOD's more
  { stock = IT .. 'trees/trees_italy/olive', out = COPY .. 'olive_v1', matfile = ITM,
    mats = { olive = 'bne_olive_v1', m_olive_distant = 'bne_olive_distant_v1' },
    tint = { bne_olive_v1 = { 0.85, 0.87, 0.8 }, bne_olive_distant_v1 = { 0.78, 0.8, 0.72 } } },
}

-- A DAE's stock materials renamed by exact material token.
function M.copyDae(dae, mats)
  if type(dae) ~= 'string' then return nil end
  local n = 0
  for from, to in pairs(mats) do
    local c
    dae, c = dae:gsub('%f[%w_]' .. from:gsub('_', '%%_') .. '%f[^%w_]', to)
    n = n + c
  end
  return n > 0 and dae or nil
end
-- Pure: the renamed materials from the stock materials file's table: each as the stock one (name, mapTo; no
-- persistentId), its first stage's baseColorFactor times tint[new name] when given; nil when one is missing.
function M.copyMaterials(stock, mats, tint)
  if type(stock) ~= 'table' then return nil end
  local out = {}
  for from, to in pairs(mats) do
    local m = stock[from]
    if type(m) ~= 'table' then return nil end
    local c = {}
    for k, v in pairs(m) do c[k] = v end
    c.name, c.mapTo, c.persistentId = to, to, nil
    local t = tint and tint[to]
    if t and type(m.Stages) == 'table' then
      local stages = {}
      for k, v in pairs(m.Stages) do stages[k] = v end
      local s1 = {}
      for k, v in pairs(stages[1] or {}) do s1[k] = v end
      local f = type(s1.baseColorFactor) == 'table' and s1.baseColorFactor or { 1, 1, 1, 1 }
      s1.baseColorFactor = { (f[1] or 1) * t[1], (f[2] or 1) * t[2], (f[3] or 1) * t[3], f[4] or 1 }
      stages[1] = s1
      c.Stages = stages
    end
    out[to] = c
  end
  return out
end
local function copyShape(o)
  local mat, dae = o.out .. '.materials.json', o.out .. '.dae'
  if not FS:fileExists(mat) then
    local mats = M.copyMaterials(jsonDecode(readFile(o.matfile) or ''), o.mats, o.tint)
    if not mats then return false end
    writeFile(mat, jsonEncode(mats))
    if not FS:fileExists(mat) then return false end
  end
  loadJsonMaterialsFile(mat)
  if not FS:fileExists(dae) then
    local text = M.copyDae(readFile(o.stock .. '.dae'), o.mats)
    if not text then return false end
    writeFile(dae, text)
  end
  return FS:fileExists(dae)
end

function M.prepare(groups)
  for _, path in ipairs(EXTRA_MATERIALS) do
    local file = path .. '/main.materials.json'
    if FS and FS:fileExists(file) then pcall(loadJsonMaterialsFile, file) end
  end
  if not (FS and readFile and writeFile and jsonDecode and jsonEncode and loadJsonMaterialsFile) then return end
  for _, o in ipairs(M.SHAPE_COPIES) do
    local ok, made = pcall(copyShape, o)
    if ok and made then
      if o.group then
        for _, g in ipairs(type(o.group) == 'table' and o.group or { o.group }) do
          groups[g][#groups[g] + 1] = { o.out, o.h }
        end
      end
      for _, list in pairs(groups) do
        for _, entry in ipairs(list) do if entry[1] == o.stock then entry[1] = o.out end end
      end
    else
      log('W', 'beamngEarth.trees', 'shape copy ' .. o.out .. ': ' .. tostring(made))
    end
  end
end

return M

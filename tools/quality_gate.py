#!/usr/bin/env python3
"""Bounded foundation regression gate. Uses synthetic data, not a gameplay benchmark.

Run after installing server/requirements.txt, lupa and scipy and building tools/build_native.py.
The existing full server suite remains available through tools/run_tests.py.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "test_localization", "test_protocol", "test_protocol_agreement", "test_geodesy", "test_cache",
    "test_budget", "test_class_grid", "test_install", "test_updates", "test_selfupdate", "test_bmplaunch",
    "test_launcher_linux", "test_launcher_lifecycle", "test_launcher_update", "test_process_lifecycle", "test_srvrestart",
    "test_connection_cleanup", "test_initial_loading", "test_tile_ownership", "test_matslots", "test_stream_reconnect",
    "test_netfetch", "test_mapdata", "test_rangeread", "test_grading", "test_deck_ground", "test_roadz", "test_roadz_inputs",
    "test_road_seams", "test_drivability", "test_determinism", "test_npyguard", "test_roadgeo", "test_fast", "test_snowpack", "test_restart",
    "test_revisit", "test_revisit_side", "test_revisitpack", "test_plancache", "test_bake_formats", "test_chunkcache", "test_pools",
    "test_plan_neutral", "test_seamprobe", "test_ground_rules", "test_cip_pin",
    "test_prefetch_chain", "test_demand", "test_roadwidth", "test_roadcorners",
    "test_sketchfab_assets", "test_subsea_tunnels", "test_tunnels",
    "test_host_package", "test_carriageway_solver",
    "test_portugal_imagery",
    "test_rail_crossing_assets",
    "test_native_stress",
    "test_bridge_level_spans",
    "test_container",
    "test_designs", "test_de_signs", "test_germany", "test_lane_rules", "test_regionaldata", "test_bdtopo",
    "test_fr_landmark_buildings", "test_fr_landmark_families", "test_fr_church_runtime",
    "test_fr_cathedral_data", "test_fr_cathedral_measurements_build", "test_fr_cathedral_sources",
    "test_fr_backyards", "test_fr_backyard_decor", "test_street_frontages",
    "test_fr_addon_references", "test_fr_advance_cantilevers", "test_fr_gantry_sharing",
    "test_fr_highway_composition", "test_fr_local_directions", "test_french_sign_face_depth",
    "test_fr_safetyboards", "test_fr_scenery", "test_fr_expressway_sources", "test_fr_sign_overlay", "test_fr_motorway_decor",
    "test_fr_distanceboards", "test_fr_service_areas", "test_fr_rappel", "test_fr_regulatory",
    "test_fr_median_signs", "test_fr_motorway_entry", "test_fr_overtaking", "test_fr_speed_median",
    "test_fr_crops", "test_fr_pasture", "test_fr_wrongway", "test_fr_interchange_warnings",
    "test_fr_toll_mesh", "test_fr_toll_sites", "test_fr_toll_source", "test_fr_toll_plazas_native",
    "test_sign_packaging",
    "test_check_locales_tool", "test_i18n_readable",
    "test_species",
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--par", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600, help="seconds per Python test module")
    args = ap.parse_args()
    if args.par < 1 or args.timeout < 1:
        ap.error("--par and --timeout must be positive")
    # Optional cached-world tests must not silently change the CI workload on a developer's machine.
    os.environ.pop("BNGE_UPDATE_GOLDEN", None)
    os.environ["BNGE_QUALITY_GATE"] = "1"
    os.environ["BNGE_ROADGEO_REAL"] = "0"
    # Fail before tests instead of accepting skipped native/data-provider coverage.
    sys.path.insert(0, str(ROOT / "server"))
    import fast
    import duckdb
    import fsspec
    import lupa.luajit21
    import lupa.lua53
    import scipy.optimize       # test-only independent reference for the native carriageway QP
    fast.require_far_lease("quality gate")     # (the server's startup guard: names the far lease and species interfaces)
    print(f"Python {sys.version.split()[0]}, earthfast {fast._ef.VERSION}, "
          f"DuckDB {duckdb.__version__}, fsspec {fsspec.__version__}", flush=True)
    commands = [
        [sys.executable, "tools/check_locales.py", "--require-all"],
        [sys.executable, "tools/run_tests.py", *MODULES, "--par", str(args.par),
         "--timeout", str(args.timeout), "--logs", "build/quality-tests"],
        [sys.executable, "tools/run_lua_tests.py"],
        ["node", "--test", "mod/tests/test_mapmath.mjs", "server/tests/test_mapmath.mjs", "mod/tests/test_ui_lifecycle.mjs",
         "mod/tests/test_restart_box.mjs", "mod/tests/test_mainmenu_tile.mjs", "mod/tests/test_mapstops.mjs", "mod/tests/test_airconsent.mjs", "mod/tests/test_i18n.mjs"],
        ["cargo", "test", "--locked", "--manifest-path", "native/serverlist/Cargo.toml"],
        [sys.executable, "tools/package.py", "--beammp", "--out", "build/quality-packages"],
    ]
    for command in commands:
        print("+ " + " ".join(command), flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())

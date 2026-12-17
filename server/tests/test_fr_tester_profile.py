"""France profile tests exercise the actual controller paths without starting the game."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'server'))
import cliffsettings
import cpupin
import experimental
import frtester
import install
import launcher
import start


class FranceProfileTest(unittest.TestCase):
    def test_only_one_generator_scatters_french_cut_boulders(self):
        import franceroads
        import roads
        with patch.object(roads, "SLOPE_ROCKS_ON", True), patch.object(franceroads, "ON", True), \
                patch.object(cliffsettings, "SETTINGS") as cliffs:
            cliffs.road_cuts = True
            self.assertFalse(roads._slope_rock_owner("FR"))
            self.assertTrue(roads._slope_rock_owner("NZ"))
            cliffs.road_cuts = False
            self.assertTrue(roads._slope_rock_owner("FR"))

    def test_blank_or_old_prefs_do_not_turn_on_unscoped_drop_rails(self):
        for raw in ({}, {"version": 4, "roadSigns": False, "expWinter": False}, {"version": "bad"}):
            env = {frtester.PROFILE: "quality"}
            applied = frtester.overlay(raw, env)
            experimental.apply(env, "", d=applied)
            self.assertFalse(experimental.env_effective(env, "expDropRails"))
            self.assertTrue(experimental.env_effective(env, "expWinter"))
            self.assertEqual(env["BNE_FR_ROADS"], "on")
            self.assertEqual(env["BNE_ROADSIGNS"], "on")

    def test_revamped_roads_by_default_and_bundle_is_atomic(self):
        group = dict((name, flags) for name, flags, _ in experimental.FEATURES)["expRoadRevamp"]
        for mode in ("quality", "preview", "classic"):
            env = {frtester.PROFILE: mode, "BNE_ROADSYS": "surface", "BNE_ROADSHAPE_DEBUG": "yes",
                   "BNE_TOWNSIGNS": "on", "BNE_SURFACE_V2": "on", "BNE_DROP_RAILS": "on"}
            saved = {"expRoadRevamp": mode == "classic", "version": 5, "roadSigns": False}
            conf = frtester.overlay(saved, env)
            experimental.apply(env, "", d=conf)
            self.assertEqual({k: env[k] for k in group if k in env}, group if mode != "classic" else {})
            self.assertEqual(env["BNE_TOWNSIGNS"], "off")
            self.assertFalse(set(env) & {"BNE_DROP_RAILS", "BNE_ROADSHAPE_DEBUG", "BNE_SURFACE_V2"})
            self.assertFalse(saved["roadSigns"])
            self.assertIn("roadSigns", env[frtester.CHANGES])

    def test_comparison_modes_and_ordinary_sessions(self):
        for env in ({}, {frtester.PROFILE: "saved"}):
            saved = {"groundGrid": "2"}
            initial = dict(env)
            self.assertIs(frtester.overlay(saved, env), saved)
            self.assertEqual(env, initial)
        env = {frtester.PROFILE: "quality", "BNE_FR_COVER": "off", "BNE_VEG_OVERHAUL": "off"}
        self.assertFalse(frtester.overlay({}, env)["expVegOverhaul"])
        self.assertEqual(env["BNE_FR_COVER"], "off")

    def test_installer_and_both_supervisors_agree_without_saving(self):
        with tempfile.TemporaryDirectory(prefix="France V4.2 ") as folder:
            file = Path(folder).joinpath(*experimental.SETTINGS_FILE)
            file.parent.mkdir()
            original = '{"version":5,"groundGrid":"2","cliffDetail":"low","expRoadRevamp":false,"roadSigns":false}'
            file.write_text(original, encoding="utf8")
            base = {frtester.PROFILE: "quality", "BNGE_SERVER_ENV": "BNE_CLIFFS=off BNE_ROADSYS=surface",
                    "BNGE_GROUND_SQUARE": "2", "BNE_ROADSIGNS": "off", "BNE_VEG_OVERHAUL": "on"}
            with patch.dict(os.environ, base, clear=True):
                served, _ = launcher.server_options(folder, ["--offline", "--regional-poles", "europe"])
                self.assertIsNone(served.refused)
                (settings, ok, text, frozen), env = launcher.first_start(folder, served)
                direct, _ = start.server_env(folder, base)
                installed = install.freeze_cliff_choice(folder)
            self.assertTrue(ok)
            self.assertEqual(json.loads(text), settings)
            self.assertEqual(json.loads(direct[cpupin.SNAPSHOT_ENV]), settings)
            self.assertEqual(json.loads(frozen)["cliffDetail"], "high")
            for e in (direct, installed, env):
                self.assertEqual(e[cliffsettings.CHOICES_ENV], frozen)
                self.assertEqual(e["BNE_FR_COVER"], "dense")
                self.assertEqual(e["BNE_CLIFFS"], "on")
                self.assertEqual(e["BNGE_GROUND_SQUARE"], "1")
                self.assertEqual(e["BNE_ROADSIGNS"], "on")
                self.assertEqual(e["BNE_ROADSYS"], "surface")
                self.assertTrue(experimental.env_effective(e, "expRoadRevamp"))
            self.assertEqual(file.read_text(encoding="utf8"), original)

    def test_comparison_beats_stale_developer_flags(self):
        with patch.dict(os.environ, {frtester.PROFILE: "quality", "BNE_FR_MAPPED_TREES": "off",
                "BNE_FR_COVER": "scatter", "BNE_VEG_OVERHAUL": "on",
                "BNGE_SERVER_ENV": "BNE_FR_COVER=off BNE_FR_MAPPED_TREES=on BNE_VEG_OVERHAUL=off BNE_3DMR=off"}):
            env = launcher.server_base_env()
            first = frtester.overlay({"cliffDetail": "low"}, env)
            frtester.overlay(first, env)
            self.assertEqual(env["BNE_FR_COVER"], "scatter")
            self.assertEqual(env["BNE_FR_MAPPED_TREES"], "off")
            self.assertEqual(env["BNE_VEG_OVERHAUL"], "on")
            self.assertNotIn("BNE_3DMR", env)
            self.assertIn("cliffDetail", env[frtester.CHANGES])
            self.assertIn("BNE_3DMR", env[frtester.CHANGES])

    def test_oversize_saved_data_preserves_quality_and_cliff_freeze(self):
        with patch.dict(os.environ, {frtester.PROFILE: "quality"}), patch.object(
                experimental, "read_settings", return_value={"other": "h" * 100000}):
            env, _ = start.server_env("", {frtester.PROFILE: "quality"})
            conf, ok, raw = launcher.start_settings("")
            self.assertTrue(ok)
            self.assertEqual(json.loads(raw), conf)
            self.assertEqual(json.loads(env[cpupin.SNAPSHOT_ENV]), conf)
            self.assertFalse(experimental.env_effective(env, "expDropRails"))
            self.assertEqual(conf["cliffDetail"], "high")

    def test_tester_does_not_enable_unrelated_mods(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "settings", "settings.json")
            path.parent.mkdir()
            raw = '{"disableModsAfterUpdate":true,"other":"unchanged"}'
            path.write_text(raw, encoding="utf8")
            self.assertFalse(install.ensure_mods_not_disabled(folder, tester=True))
            self.assertEqual(path.read_text(encoding="utf8"), raw)

    def test_windows_launch_passes_one_renderer_and_matching_folder(self):
        user = os.path.join("Tester Folder", "current")
        options = '-gfx dx11 -userpath "different old folder" -bngetest example'
        with patch.dict(os.environ, {frtester.PROFILE: "quality", "BNGE_GAME_ARGS": options}), \
                patch.object(launcher, "IS_WIN", True), patch.object(launcher.apppaths, "saved_game_dir", return_value=None), \
                patch.object(launcher, "windows_game_dir", return_value="Game Folder"), \
                patch.object(launcher.subprocess, "Popen") as spawn:
            launcher.start_game(False, gfx="vk", user_dir=user)
        self.assertEqual(spawn.call_args.args[0][1:],
                         ["-gfx", "vk", "-bngetest", "example", "-userpath", "Tester Folder"])

    def test_server_log_summary_visible_without_info_noise(self):
        lines = ["[France] V4.2 installed", "2026-12-10 INFO earthd: internal detail"]
        self.assertEqual(launcher.echo_lines(lines, {}), lines[:1])

    def test_conflicting_background_server_rejected_before_deployment(self):
        with patch.dict(os.environ, {frtester.PROFILE: "quality"}), patch.object(launcher, "server_port_busy",
                return_value=True), patch.object(install, "install_mod") as deploy, patch.object(sys, "argv",
                ["start.py", "--user-dir", str(ROOT)]):
            with self.assertRaises(SystemExit) as result:
                start.main()
            self.assertNotEqual(result.exception.code, 0)
            deploy.assert_not_called()

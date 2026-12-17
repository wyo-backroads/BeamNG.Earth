"""The overhaul starts explicitly and changes only the cache namespaces that use it."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import experimental
import fast
import revisit
import srvrestart
import vegoverhaul


class VegetationOverhaulSettingsTest(unittest.TestCase):
    def test_launch_with_saved_settings_and_explicit_overrides(self):
        variable = "BNE_VEG_OVERHAUL"
        with tempfile.TemporaryDirectory() as folder:
            settings = Path(folder) / "settings" / "beamngEarth.json"
            settings.parent.mkdir()
            modes = []
            for saved, manual in ((None, None), (True, None), (False, None), (False, "on"), (True, "off")):
                values = {"version": 5}
                if saved is not None:
                    values["expVegOverhaul"] = saved
                settings.write_text(json.dumps(values), encoding="utf-8")
                base_env = {key: value for key, value in os.environ.items() if key != variable}
                if manual is not None:
                    base_env[variable] = manual
                env = dict(base_env)
                experimental.apply(env, folder)
                srvrestart.supervisor_env(env, values, base_env)
                output = subprocess.check_output(
                    [sys.executable, "-c",
                     "import json, srvrestart, vegoverhaul; "
                     "v, fixed = srvrestart.start_view(None); "
                     "print(json.dumps([vegoverhaul.ON, v['expVegOverhaul'], 'expVegOverhaul' in fixed]))"],
                    cwd=Path(vegoverhaul.__file__).resolve().parent, env=env, text=True,
                )
                modes.append(json.loads(output))
        self.assertEqual(modes, [[False, False, False], [True, True, False], [False, False, False],
                                 [True, True, True], [False, False, True]])
        self.assertFalse(revisit.keyed_env(variable))

    def test_missing_species_kernels_only_block_enabled_mode(self):
        with mock.patch.object(fast, "_ef", None):
            with mock.patch.object(vegoverhaul, "ON", False):
                vegoverhaul.require_native()
            with mock.patch.object(vegoverhaul, "ON", True):
                with self.assertRaisesRegex(fast.NativeMissing, "species kernels: .*BNE_VEG_OVERHAUL=off"):
                    vegoverhaul.require_native()
        kernels = {name: lambda: None for name in vegoverhaul._SPECIES_KERNELS}
        with mock.patch.object(fast, "_ef", SimpleNamespace(**kernels)), mock.patch.object(vegoverhaul, "ON", True):
            vegoverhaul.require_native()

    def test_streamed_geotile_cache_distinguishes_mode_and_species_map(self):
        import blockworker
        import geotiles
        import vegetation

        gx, gy = geotiles.tile_of(43.6, 5.2)
        state = SimpleNamespace(md=SimpleNamespace(versions=lambda: ("md",)), cache_dir="cache",
                                dem=None, surface=None, widths=None)
        seen = []
        with (mock.patch.object(blockworker, "_s", state),
              mock.patch.object(blockworker, "_md_versions", return_value=("md",)),
              mock.patch.object(blockworker, "_ground_rules", return_value=()),
              mock.patch.object(revisit, "ON", True), mock.patch.object(revisit, "load", return_value=None) as load,
              mock.patch.object(blockworker, "_veg_geo", return_value=None)):
            for enabled, digest in ((False, "original"), (True, "original"), (True, "updated"), (False, "updated")):
                with mock.patch.object(vegoverhaul, "ON", enabled), mock.patch.object(vegetation, "data_key", return_value=digest):
                    blockworker.veg_geo(1, 43.6, 5.2, 15, int(gx), int(gy), ".", "vfs", True)
                    seen.append(load.call_args.args[2])
        self.assertEqual(seen[0], seen[3])
        self.assertEqual(len(set(seen)), 3)

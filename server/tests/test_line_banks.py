"""Dry shoulders of sloping River channels in the French tester."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import franceroads
import heightmap
import mapcells
import seacarve


class Channel(seacarve.SeaCarver):
    """Two curving sloping channels around an island, crossing a cell edge."""
    def __init__(self, lat, lon):
        super().__init__(None)
        key = mapcells.cell_of(lat, lon)
        self.x = key.x * seacarve.CELL_PX
        self.y = (key.y + 0.5) * seacarve.CELL_PX
        self.scale = seacarve._px_m(lat)
        self.cells = {}

    def points(self, x, y):
        return seacarve._lonlat(self.x + x / self.scale, self.y + y / self.scale)

    def ready(self, x, y):
        return True

    def land_raster(self, x, y):
        if (x, y) not in self.cells:
            n = seacarve.CELL_PX + 2 * seacarve.PAD_PX
            origin = np.array([x, y]) * seacarve.CELL_PX - seacarve.PAD_PX
            level = np.full((n, n), np.nan, np.float32)
            d = np.zeros_like(level)
            seen = np.zeros_like(d, bool)
            xx = np.arange(-180., 181., 10.)
            for side in (-1, 1):
                yy = .32 * xx + side * np.maximum(0., 24. - .16 * abs(xx))
                q = np.column_stack((xx, yy)) / self.scale + [self.x, self.y] - origin
                self._carve_run(q, np.full_like(xx, 14.), 100. - xx / 40., n, self.scale,
                                d, level, np.zeros_like(seen), seen)
            r = self._finish(np.zeros_like(seen), d, level, seen, *origin, n, self.scale, False)
            self.cells[x, y] = seacarve._in_blocks(r[:3])
        return self.cells[x, y], True


class LineBanks(unittest.TestCase):
    def setUp(self):
        self.sc = Channel(46., 3.)

    def test_ground_caps_without_changing_flow_or_wet_bed(self):
        for pitch in (1, 2):
            for phase in (0., .375):
                xx, yy = np.meshgrid(*(np.arange(-64., 64., pitch) + phase for _ in range(2)))
                la, lo = self.sc.points(xx, yy)
                z = 107. - xx / 40. + .06 * np.sin(yy)
                d, lv = self.sc.water(la, lo)
                with patch.object(franceroads, 'ON', False):
                    old = self.sc.carve(la, lo, z)
                with patch.object(franceroads, 'ON', True):
                    after = self.sc.carve(la, lo, z)
                    # Read the eastern and western chunks in reverse order,
                    # including their shared node, from fresh cell rasters.
                    again = Channel(46., 3.)
                    for cols in (slice(len(xx)//2, None), slice(None, len(xx)//2 + 1)):
                        got = again.carve(la[:, cols], lo[:, cols], z[:, cols])
                        np.testing.assert_array_equal(got, after[:, cols])
                self.assertGreater((after > old + 2).sum(), 15)
                self.assertTrue((after >= old).all() and (after <= z).all())
                np.testing.assert_array_equal(after[d >= 0], old[d >= 0])
                island = (abs(yy - .32 * xx) < 2) & (abs(xx) < 48)
                np.testing.assert_array_equal(after[island], z[island])
                self.assertGreater(np.ptp(lv[d > 0]), 2.5)
                for expected, got in zip((d, lv), self.sc.water(la, lo)):
                    np.testing.assert_array_equal(expected, got)
                # Read the actual TerrainBlock file used by drawing and physics.
                with tempfile.TemporaryDirectory() as temp:
                    path = Path(temp)
                    _, base, height, q = heightmap.write_png(str(path/'ground.png'), after)
                    heightmap.write_ter(str(path/'ground.ter'), q, None, ['test'])
                    received = np.fromfile(path/'ground.ter', '<u2', q.size, offset=5).reshape(q.shape)
                    np.testing.assert_array_equal(received, q)
                    rendered = heightmap.heights(received, base, height)
                self.assertLessEqual(abs(after-rendered).max(), heightmap.Q_DEFAULT / 2)
                # Lost support previously cut a second trench along the
                # landward edge, even behind an uncut interior sample.
                def drops(h):
                    return np.maximum(np.minimum(h[2:], h[:-2]) - h[1:-1], 0.)
                self.assertGreater(drops(old).max(), 1.)
                self.assertLess(drops(rendered).max(), .25)

    def test_unchanged_without_regional_evidence_or_outside_france(self):
        for sc, mask in ((self.sc, False), (Channel(49., 13.), True)):
            la, lo = sc.points(*np.meshgrid(np.arange(-40., 40.), np.arange(-50., 50.)))
            with patch.object(franceroads, 'ON', False):
                old = sc.carve(la, lo, 108.)
            with patch.object(franceroads, 'ON', True):
                if mask:
                    got = sc.carve(la, lo, 108.)
                else:
                    with patch('house_regions.departments', side_effect=OSError('missing')):
                        got = sc.carve(la, lo, 108.)
                np.testing.assert_array_equal(old, got)

    def test_road_core_and_foundation_win_over_dry_bank(self):
        """A bank crossing a road grade and a confirmed industrial footing."""
        import geodesy
        import grading
        import sportsgrade
        lat, lon = self.sc.points(0., 0.)
        frame = geodesy.EnuFrame(float(lat), float(lon))
        x, y = np.meshgrid(np.arange(-8., 9.), np.arange(-42., 43.))
        la, lo, _ = frame.enu_to_geodetic(x, y, np.zeros_like(x))
        z = np.full_like(x, 109.)
        core = abs(y+34.) < 1.5
        slab = (abs(x) < 6.) & (abs(y-34.) < 2.)
        plan = grading.Plan(np.array([[-18., -34.], [18., -34.]]), np.full(2, 110.), half=3.)
        pack = grading.PlanPack([plan])
        outline = [[-6., 32.], [6., 32.], [6., 36.], [-6., 36.]]
        pad = sportsgrade.Grade(frame, [(48., 108., .85, [outline], 1.5)])

        def finish(base):
            level = grading.grade_points(x.ravel(), y.ravel(), base.ravel(), pack).reshape(x.shape)
            return pad.wrap(lambda a, b: level)(la, lo)

        with patch.object(franceroads, 'ON', False):
            old = self.sc.carve(la, lo, z)
        with patch.object(franceroads, 'ON', True):
            new = self.sc.carve(la, lo, z)
        before, after, ceiling = map(finish, (old, new, z))
        for mask in (core, slab):
            self.assertTrue((new[mask]-old[mask] > 1.).any())
            np.testing.assert_array_equal(before[mask], after[mask])
        self.assertTrue((before <= after + 1.e-8).all())
        self.assertTrue((after <= ceiling + 1.e-8).all())

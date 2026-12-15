"""Regression checks for whole-bay ownership in freight yards."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

import areaprops
import fast
import frindustrialyards as yards
import furniture
import signplacement
import worldprops
from test_areaprops import FakeMD, flat
from test_fr_industrial_yards import BOX, FRAME, SITE, ROAD, polygon


class FreightStorageTests(TestCase):
    def setUp(self):
        lookup = patch('countrybounds.bundled')
        borders = lookup.start().return_value
        self.addCleanup(lookup.stop)
        borders.at.return_value = 'FR'
        borders.codes_at.side_effect = lambda coords: ['FR'] * len(coords)

    def yard(self, *, site=SITE, box=BOX, tags='{"industrial":"container_terminal"}', roads=(ROAD,),
             ground=flat, blockers=(), access=(), **extra):
        land = polygon('land_use', 'industrial', site, tags)
        md = FakeMD(land_use=land, **extra)
        surfaces = areaprops.yard_surfaces((), (), access, (), (), ())
        return areaprops.tile_rows(FRAME, box, md, flat, roads, 'FR', keys=['k'], french_yards=surfaces,
                                   obstacles=signplacement.Context(blockers), yard_ground=ground)

    def test_dense_serviced_terminal_limits_load_and_failed_ground_retries(self):
        from test_areaprops import rect
        site = rect(-126., -126., 126., 126.)
        roads = [('service', ROAD[1], np.array([[x, -128., 0.], [x, 128., 0.]]), None)
                 for x in (-93., -23., 47., 117.)]
        calls = []

        def unsupported(x, y):
            calls.append(len(x))
            return np.asarray(x) + np.asarray(y)

        def run(ground):
            return self.yard(site=site, ground=ground, roads=roads, box=(-128., -128., 128., 128.))

        placed = run(flat)
        self.assertEqual(len(placed), yards.CARGO_TILE_LIMIT)
        self.assertEqual(placed, run(flat))
        self.assertEqual({r[0] for r in placed}, yards.CARGO_GROUPS)
        self.assertFalse(run(unsupported))
        self.assertEqual(len(calls), yards.CARGO_PROBE_LIMIT)

    def test_explicit_terminal_and_warehouse_alignment_seams_and_reload(self):
        rows = self.yard()
        self.assertGreater(len(rows), 3)
        self.assertEqual({r[0] for r in rows}, yards.CARGO_GROUPS)
        self.assertTrue(all(abs(r[1]+44.) > 6. and r[4] % 180. == 0. for r in rows))
        self.assertEqual(self.yard(), rows)
        east = self.yard(box=(0., -90., 100., 90.))
        west = self.yard(box=(-100., -90., 0., 90.))
        self.assertEqual(sorted(east+west), sorted(rows))
        self.assertTrue(self.yard(tags='{"industrial":"warehouse"}'))
        self.assertFalse(self.yard(tags='{"industrial":"port"}'))
        self.assertFalse(self.yard(tags='{"industrial":"container_terminal","disused":"yes"}'))

    def test_access_and_grade_are_mandatory(self):
        self.assertFalse(self.yard(roads=()))
        self.assertFalse(self.yard(ground=None))
        self.assertFalse(self.yard(ground=lambda x, y: x * .12))
        narrow = ('drive', SimpleNamespace(cls='service', kind='paved', width=2.), *ROAD[2:])
        self.assertFalse(self.yard(roads=[narrow]))
        outside = (*ROAD[:2], ROAD[2]+[141., 0., 0.], None)
        self.assertFalse(self.yard(roads=[outside]))
        row = self.yard()[0]
        x0, y0 = row[1:3]
        def hollow(x, y):
            return np.where(np.hypot(x-x0, y-y0) < .65, -.9, 0.)
        self.assertNotIn(row, self.yard(ground=hollow))

    def test_water_buildings_rails_footpaths_and_protected_overlays(self):
        for layer, land in [('infrastructure', 'parking'), ('water', 'pond'), ('buildings', 'warehouse'),
                            ('infrastructure', 'wetland'), ('infrastructure', 'camp_site'),
                            ('infrastructure', 'farmland')]:
            with self.subTest(land=land):
                self.assertFalse(self.yard(**{layer: polygon(layer, land, SITE)}))
        self.assertFalse(self.yard(blockers=[SITE]))
        self.assertFalse(self.yard(access=[(ROAD[2], 100.)]))

    def test_small_internal_hole_blocks_even_without_corner_hit(self):
        pts = np.asarray(SITE, float)
        access = areaprops._segments([ROAD])
        def grid(v, off):
            return fast._ef.freight_slots(v, np.asarray(off, np.int64), access, access,
                                          np.empty((0, 2)), np.zeros(1, np.int64), BOX, True)
        x, y = grid(pts, [0, 4])[0, :2]
        hole = [[x+1., y], [x+1., y+.09], [x+1.08, y+.09], [x+1.08, y]]
        other = grid(np.vstack((pts, hole)), [0, 4, 8])
        self.assertTrue(np.all(np.hypot(other[:, 0]-x, other[:, 1]-y) > 1.))

    def test_stock_scatter_outside_france_kept(self):
        land = polygon('land_use', 'industrial', SITE)
        with patch('franceroads.ON', True):
            self.assertFalse(worldprops._yards(FRAME, land)[0])
            with patch('worldprops._french_water', return_value=False):
                self.assertTrue(worldprops._yards(FRAME, land)[0])

    def test_two_lods_and_one_box_match_road_clearance(self):
        root = Path(__file__).resolve().parents[2] / 'mod/beamng_earth'
        models = root / 'levels/beamng_earth/art/shapes/beamngEarth/fr_industrial_yards'
        catalogue = (root / 'lua/ge/extensions/beamngEarth/trees.lua').read_text()
        ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
        for group, height, (x, y) in yards.CARGO:
            tree = ElementTree.parse(models / f'bne_{group}.dae')
            geometries = tree.findall('.//c:geometry', ns)
            self.assertEqual(len(geometries), 3)
            totals = [sum(int(t.attrib['count']) for t in g.findall('.//c:triangles', ns)) for g in geometries]
            self.assertLessEqual(totals[1], 40)
            self.assertEqual(totals[2], 12)
            self.assertIn(group, catalogue)
            self.assertEqual(furniture.COLLISION_BOXES[group], (height, ((-x, -y, 0., x, y, height),)))

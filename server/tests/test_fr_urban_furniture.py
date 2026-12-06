"""French street furniture uses finished sidewalks and keeps public routes clear."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree

import numpy as np

import frurbanfurniture as urban
import furniture
import geodesy
import junctions
import roads
import streetfront


FRAME = geodesy.EnuFrame(48.1978, 3.2830)
BOX = (-52., -20., 52., 20.)
LINE = np.array([[-50., 0., 0.], [0., 0., 0.], [50., 0., 0.]])
SPEC = roads.Spec(7.6, 'paved', True, 'tertiary', False)
STREETS = [('road', SPEC, LINE, None)]
BUILDINGS = [np.array([[-55., 8.], [55., 8.], [55., 14.], [-55., 14.]])]


def ground(x, y):
    return np.zeros_like(x)


def walk():
    return {'fid': 'road', 'pts': LINE + (0., 5.25, 0.), 'side': 1, 'w': 2.9, 'caps': (False, False),
            'height': .12, 'europe': True}


def street_rows(box=BOX, footway=None, props=(), drives=(), spots=(), clearance=None):
    return urban.augment(FRAME, box, [], [footway or walk()], BUILDINGS, STREETS, drives, spots, [], [], ground,
                         list(props), clearance=clearance)


class FrenchUrbanFurnitureTest(TestCase):
    def test_production_frontage_emits_french_rows_only_in_france(self):
        for country in ('FR', 'BE'):
            props = []
            streetfront.tile(FRAME, BOX, [], [walk()], BUILDINGS, [], STREETS, [], [], ground, country, False,
                             props=props)
            self.assertEqual({r[0] for r in props}, {urban.BOLLARD, urban.TREE} if country == 'FR' else set())
        self.assertTrue(all(5.9 <= r[6] <= 7.7 for r in street_rows() if r[0] == urban.TREE))

    def test_stations_are_owned_once_and_do_not_fill_ramps_drives_or_parking(self):
        whole = street_rows()
        halves = street_rows((BOX[0], BOX[1], 0., BOX[3])) + street_rows((0., BOX[1], BOX[2], BOX[3]))
        self.assertEqual(sorted(whole), sorted(halves))
        footway = walk()
        footway['ramps'] = [(40., 60.)]
        driveway = [{'n': [[20., 2., 0.], [20., 12., 0.]], 'w': 4.}]
        spots = [(-32., 5., 0., 0., False, 2., 4.8)]
        protected = street_rows(footway=footway, drives=driveway, spots=spots)
        self.assertTrue(protected)
        self.assertLess(len(protected), len(whole))
        self.assertTrue(all(abs(r[1]) >= 10. for r in protected))
        self.assertTrue(all(abs(r[1] - 20.) >= 2.0 for r in protected))
        self.assertTrue(all(abs(r[1] + 32.) >= 2.5 for r in protected))
        self.assertEqual(street_rows(footway={**walk(), 'bay_shifted': True}), [])

    def test_close_bollard_rows_on_town_streets_preserve_a_clear_footway(self):
        for road_class, spacing in (('tertiary', 3.2), ('residential', 4.)):
            with self.subTest(road_class=road_class):
                footway = {**walk(), 'w': 1.8, 'pts': LINE + (0., 4.7, 0.)}
                streets = [('road', SPEC._replace(cls=road_class), LINE, None)]
                props = urban.augment(FRAME, BOX, [], [footway], BUILDINGS, streets, [], [], [], [], ground, [])
                positions = np.array([r[1:3] for r in props if r[0] == urban.BOLLARD])
                self.assertGreaterEqual(len(positions), 22)
                np.testing.assert_allclose(np.diff(positions[:, 0]), spacing, atol=.011)
                self.assertTrue(all(5.6 - y - urban.BOLLARD_RADIUS_M >= 1.4 - .01 for y in positions[:, 1]))
        standard = {**walk(), 'w': 1.65, 'pts': LINE + (0., 4.625, 0.)}
        traffic = furniture.RoadClearance([(SPEC.width / 2, LINE)], bounds=BOX)
        row = street_rows(footway=standard, clearance=traffic)
        self.assertGreaterEqual(len(row), 22)
        self.assertTrue(all(5.45 - r[2] - urban.BOLLARD_RADIUS_M >= 1.4 - .01 for r in row))
        narrow = {**walk(), 'w': 1.60, 'pts': LINE + (0., 4.60, 0.)}
        self.assertEqual(street_rows(footway=narrow), [])

    def test_french_tiles_replace_mailbox_and_bench_assets_at_serialization(self):
        props = [['postbox_eu', 3., 2., .15, 280., 1., 1.6, 0.], ['bench', 5., 2., .15, 10., 1., .9, 0.]]
        with TemporaryDirectory() as directory:
            for french in (False, True):
                name, _ = roads.write_tile(directory, '/world', 1, 0, 0, [], props=props, french_surfaces=french)
                stored = json.loads((Path(directory) / Path(name).name).read_text())['props']
                groups = [stored['groups'][row[0]] for row in stored['items']]
                self.assertEqual(groups, ['fr_postbox', 'fr_park_bench'] if french else ['postbox_eu', 'bench'])
                self.assertEqual([row[1:6] for row in stored['items']], [prop[1:6] for prop in props])
                self.assertEqual(stored['items'][1][6], .88 if french else .9)

    def test_mapped_furniture_and_canopy_clearance_keep_open_space(self):
        first = next(r for r in street_rows() if r[0] == urban.TREE)
        old = [furniture.G_STREET_TREE, *first[1:]]
        together = street_rows(props=[old])
        self.assertNotIn(old, together)
        # A full-height building/deck obstruction removes the tree while the
        # lower bollards on the same walk remain available.
        overpass = [(np.array([[-51., 4.5, 5.0], [51., 4.5, 5.0]]), 2., 1.0)]
        shared = furniture.RoadClearance([], overpass, bounds=BOX)
        clear = street_rows(clearance=shared)
        self.assertFalse(any(r[0] == urban.TREE for r in clear))
        self.assertTrue(any(r[0] == urban.BOLLARD for r in clear))

    def test_corner_panels_fit_the_corner_grade_and_respect_crossing_ramps(self):
        spec = SPEC._replace(width=6.)
        paths = [('east', spec, LINE, None), ('north', spec, LINE[:, [1, 0, 2]], None)]
        corners, *_ = junctions.find(paths, lambda _: True, 2.8)
        walks = [{'corner': c, 'height': .12} for c in corners]
        rings = [np.array([(x*9, y*9), (x*18, y*9), (x*18, y*18), (x*9, y*18)])
                 for x in (-1, 1) for y in (-1, 1)]
        box = (-60., -60., 60., 60.)

        def place(walks):
            return urban.augment(FRAME, box, [], walks, rings, paths, [], [], [], [], lambda x, y: .06*x, [])

        rows = place(walks)
        self.assertGreaterEqual(len(rows), len(corners))
        self.assertLessEqual(len(rows), 2 * len(corners))
        self.assertTrue(all(r[0] in (urban.RAIL, urban.YELLOW_RAIL) and len(r) == 17 for r in rows))
        for row in rows:
            basis = np.array(row[8:]).reshape(3, 3)
            np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1.e-7)
            self.assertAlmostEqual(row[3], row[1] * .06 + .08, delta=.011)
        with_ramp = deepcopy(walks)
        with_ramp[0]['corner']['ramps'] = [(0., 25.)]
        self.assertIn(len(rows) - len(place(with_ramp)), (1, 2))

    def test_original_meshes_include_two_lods_and_collision(self):
        root = Path(__file__).resolve().parents[2] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth'
        lods = {urban.BOLLARD: (24, 3), urban.RAIL: (24, 3), urban.YELLOW_RAIL: (24, 3),
                'fr_postbox': (36, 6), 'fr_park_bench': (36, 6)}
        for group, (near, far) in lods.items():
            name = f'bne_{group}'
            mesh = ElementTree.parse(root / 'fr_urban_furniture' / f'{name}.dae')
            nodes = {n.get('name') for n in mesh.iterfind('.//{*}node')}
            self.assertTrue({f'{name}{near}', f'{name}{far}', f'Colmesh_{name}-1'} <= nodes)

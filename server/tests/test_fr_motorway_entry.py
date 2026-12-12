"""French C207 advance signs follow a real, unambiguous motorway entrance."""
import unittest
from unittest.mock import patch

import numpy as np

import exitsigns
import frhighwaysigns
import frmotorwayentry as entry
import frroadmesh
import geodesy
import mapgeom
import signmesh
import signroads


FRAME = geodesy.EnuFrame(50.94, 1.90)
BOX = (-1300., -150., 130., 150.)


def fixture(rows):
    ids, classes, geometry, connectors, directions, links = [], [], [], [], [], []
    for i, (ident, kind, path, nodes, direction, link) in enumerate(rows):
        x, y = np.asarray(path).T
        lat, lon, _ = FRAME.enu_to_geodetic(x, y, np.zeros(len(x)))
        geometry.append((mapgeom.LINE, [[np.c_[lon, lat]]]))
        ids.append(ident)
        classes.append(kind)
        connectors.extend((i, node, [at, at]) for at, node in nodes)
        if direction:
            directions.append((i, direction, (0., 1.)))
        if link:
            links.append((i, 'link', (0., 1.)))
    features = mapgeom.build('roads', np.asarray(ids), geometry)
    features.attrs.update({'class': np.asarray(classes), 'subtype': np.full(len(rows), 'road')})
    features.rules['connectors'] = mapgeom.rule_table(connectors, 'text')
    features.rules['oneway'] = mapgeom.rule_table(directions, 'float')
    features.rules['subclass'] = mapgeom.rule_table(links, 'text')
    return features, signroads.Context(lambda _: features)


def row(ident, kind, points, first, last, direction=1, link=False):
    return ident, kind, points, ((0., first), (1., last)), direction, link


def base():
    return [row('approach', 'trunk', [(-1150., 0.), (0., 0.)], 'start', 'boundary', 0),
            row('mainline', 'motorway', [(0., 0.), (310., 0.)], 'boundary', 'after')]


def place(rows, box=BOX, chunks=(), occupied=()):
    features, context = fixture(rows)
    with patch('frmotorwayentry.euguardrails.country_at', return_value='FR'):
        return entry.placements(FRAME, context, features, box, lambda lat, lon: np.zeros_like(lat),
                                chunks=chunks, occupied=occupied)


class MotorwayEntryTest(unittest.TestCase):
    def test_c207_face_measured_distance_and_safe_single_shoulder_support(self):
        sign, = place(base())
        self.assertEqual((sign['kind'], sign['distance'], sign['advance_m']), ('motorway_entry', '900 m', 900.))
        np.testing.assert_allclose(sign['road_point'], [-900., 0.], atol=.003)
        self.assertLess(sign['centre'][1], -5.)
        self.assertGreater(sign['bottom']-sign['centre'][2], 1.55)
        features, context = fixture(base())
        o = exitsigns._outlines(context.pavements(FRAME, features.lonlat))
        self.assertTrue(exitsigns._clear(np.asarray(sign['centre'][:2]), sign['width']/2+.5, o))
        with (patch.object(frroadmesh, 'pictogram', wraps=frroadmesh.pictogram) as pictogram,
              patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as lettering):
            vertices, triangles, _, _, ink = entry.mesh([sign], (0., 0., 0.))
        self.assertEqual(pictogram.call_args.args[1], 'motorway')
        self.assertEqual(lettering.call_args.args[1], '900 m')
        self.assertTrue({frhighwaysigns.BLUE, signmesh.WHITE, signmesh.METAL} <= set(ink))
        self.assertTrue(np.isfinite(vertices[triangles]).all())
        self.assertLess(vertices[:, 2].min(), sign['centre'][2]-.25)

    def test_primary_to_motorway_transition_gets_one_c207_across_three_segments_and_tiles(self):
        approach = [row('local', 'primary', [(-1180., 0.), (-720., 0.)], 'west', 'join', 0),
                    row('middle', 'primary', [(-720., 0.), (-295., 0.)], 'join', 'east', 0),
                    row('final', 'trunk', [(-295., 0.), (0., 0.)], 'east', 'boundary')]
        crossing = [*approach, base()[1]]
        west = place(crossing, (-1280., -110., -760., 110.))
        east = place(crossing, (-760., -110., 130., 110.))
        self.assertEqual(len(west), 1)
        self.assertFalse(east)
        self.assertEqual(west[0]['distance'], '900 m')
        self.assertGreater(west[0]['travel'][0], .99)
        vertices, triangles, _, _, _ = entry.mesh(west, (0., 0., 0.))
        self.assertGreater(len(triangles), 0)
        self.assertTrue(np.isfinite(vertices[triangles]).all())
        # A short classification interruption within a motorway is not a second entry.
        prior = row('prior', 'motorway', [(-1100., 0.), (-295., 0.)], 'previous', 'east')
        self.assertFalse(place([prior, approach[-1], base()[1]]))

    def test_bridge_at_nominal_station_moves_board_and_updates_its_plaque(self):
        bridge = {'deck': True, 'n': [[-920., 0., 8.], [-880., 0., 8.]], 'w': 18.}
        shifted, = place(base(), chunks=[bridge])
        self.assertEqual((shifted['distance'], shifted['advance_m']), ('850 m', 850.))
        np.testing.assert_allclose(shifted['road_point'], [-850., 0.], atol=.003)

    def test_geometry_alone_and_wrong_direction_do_not_prove_motorway_entry(self):
        way, motorway = base()
        split = row('mainline', 'motorway', [(0., 0.), (310., 0.)], 'different', 'after')
        self.assertFalse(place([way, split]))
        backwards = (*motorway[:4], -1, False)
        self.assertFalse(place([way, backwards]))
        fork = row('fork', 'primary', [(0., 0.), (160., 35.)], 'boundary', 'fork-end')
        self.assertFalse(place([way, motorway, fork]))

    def test_signed_ramp_must_be_fed_by_non_motorway_network(self):
        _, motorway = base()
        link = row('ramp', 'motorway', [(-260., 0.), (0., 0.)], 'ramp-start', 'boundary', link=True)
        feeder = row('trunk', 'trunk', [(-1130., 0.), (-260., 0.)], 'local-start', 'ramp-start')
        board, = place([feeder, link, motorway])
        self.assertEqual(board['distance'], '900 m')
        external = row('other-motorway', 'motorway', feeder[2], 'local-start', 'ramp-start')
        self.assertFalse(place([external, link, motorway]))
        # A motorway exit ramp runs away from the motorway and cannot announce its entry.
        exit_link = (*link[:4], -1, True)
        self.assertFalse(place([feeder, exit_link, motorway]))

    def test_measures_curve_over_two_source_edges_and_chooses_one_tile_owner(self):
        rows = [row('west', 'trunk', [(-1010., -50.), (-800., -20.), (-500., 0.)], 'start', 'joint'),
                row('east', 'trunk', [(-500., 0.), (-300., 80.), (0., 0.)], 'joint', 'boundary'), base()[1]]
        full = place(rows)
        sign, = full
        self.assertGreater(sign['road_point'][0], -890.)
        west = (-1300., -150., -900., 150.)
        east = (-900., -150., 130., 150.)
        self.assertEqual(len(place(rows, west)), 0)
        other, = place(rows, east)
        np.testing.assert_array_equal(other['centre'], sign['centre'])
        self.assertEqual(other['distance'], sign['distance'])

    def test_mainline_carries_through_a_separate_exit_link(self):
        straight = [row('west', 'trunk', [(-1170., 0.), (-455., 0.)], 'start', 'junction'),
                    row('east', 'trunk', [(-455., 0.), (0., 0.)], 'junction', 'boundary'), base()[1]]
        slip = row('slip', 'trunk', [(-455., 0.), (-405., -10.), (-360., -90.)],
                   'junction', 'slip-end', link=True)
        sign, = place([*straight, slip])
        self.assertEqual(sign['distance'], '900 m')
        ambiguous = (*slip[:5], False)
        closer, = place([*straight, ambiguous])
        self.assertEqual(closer['distance'], '350 m')

    def test_no_extra_source_download_for_motorways_without_directed_entrances(self):
        motorway = base()[1]
        crossing = row('through-trunk', 'trunk', [(-180., -150.), (-180., 150.)], 'cross-origin', 'cross-end')
        features, context = fixture([crossing, motorway])
        with patch.object(context, 'around', wraps=context.around) as expanded:
            found = entry.placements(FRAME, context, features, BOX, lambda a, b: np.zeros_like(a))
        self.assertFalse(found)
        expanded.assert_not_called()

    def test_neighbouring_graph_reuses_unchanged_connector_edges(self):
        features, context = fixture(base())
        first = entry.Graph(FRAME, features, context, BOX, BOX)
        expected, = entry._entrances(first, BOX)
        with patch('frmotorwayentry.roads.road_specs', side_effect=AssertionError('already cached')):
            second = entry.Graph(FRAME, features, context, BOX, BOX)
            actual, = entry._entrances(second, BOX)
        self.assertEqual(actual[:2], expected[:2])
        self.assertIs(actual[2][0], expected[2][0])


if __name__ == '__main__':
    unittest.main()

"""Check final French bench footprints on painted roads and separate decks."""
from types import SimpleNamespace
import unittest

import numpy as np

import frbenches
import furniture
import roads


def bench(x, y, z=0., yaw=0.):
    return ['bench', x, y, z, yaw, 1., .9, .15]


class FinishedBenchClearanceTest(unittest.TestCase):
    def test_roadway_takes_mapped_and_inferred_benches_without_removing_clear_seats(self):
        line = np.array([[-100., 0., 0.], [100., 0., 0.]])
        road_rows = [('town-road', SimpleNamespace(cls='secondary', kind='paved', width=8.), line, 0.)]
        native = furniture.RoadClearance([(4., line)])
        # The fill extends outside the straight road width into a wider corner.
        painted_corner = [(11.7, 4.25), (12.3, 4.25), (12.3, 4.8), (11.7, 4.8)]
        # The drive's mouth was made after the initial road clearance pass.
        driveway = {'n': [(24., 4.0, 0.), (24., 8.0, 0.)], 'w': 2., **roads.LOOK['paved']}
        in_lane, over_corner, in_drive = bench(0., 3.8), bench(12., 5.5, yaw=90.), bench(24., 6.)
        sidewalk, unrelated = bench(19., 5.5, yaw=180.), ['bin', 12., 4.5, 0., 0., 1., 1.1, 0.]
        self.assertTrue(native.clear(over_corner))
        self.assertTrue(native.clear(in_drive))
        self.assertEqual(frbenches.clear_roadway([in_lane, over_corner, sidewalk, in_drive, unrelated], (), road_rows,
                                               [driveway], [painted_corner], native), [sidewalk, unrelated])

    def test_seat_below_bridge_survives_while_seat_on_deck_is_removed(self):
        line = np.array([[-100., 0., 11.], [100., 0., 11.]])
        bridge = {'n': line, 'w': 8., 'deck': True, 'fixed': True, **roads.LOOK['paved']}
        native = furniture.RoadClearance([], [(line, 4., 1.6)])
        underneath, blocking = bench(0., 0.), bench(12., 0., z=11.)
        self.assertEqual(frbenches.clear_roadway([underneath, blocking], [bridge], (), (), (), native), [underneath])

    def test_overlapping_sources_keep_the_mapped_seat_and_separate_levels(self):
        guessed = bench(10.25, 10.)
        surveyed = frbenches.MappedBenchRow(bench(10., 10., yaw=180.))
        upper = bench(10., 10., z=4.)
        neighbour = bench(10., 11.65)
        bin_row = ['bin', 10., 10., 0., 0., 1., 1.1, 0.]
        self.assertEqual(frbenches.clear_roadway([guessed, upper, bin_row, surveyed, neighbour], (), (), (), (), None),
                         [upper, bin_row, surveyed, neighbour])

"""Lane destinations and safe placement for signed motorway entry forks."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exitsigns
import frentrygantries
import frhighwaysigns
import geodesy
import signroads


FRAME = geodesy.EnuFrame(44.1365, 3.0245)
BOX = (-160., -160., 160., 160.)
MILLAU = 476392354


def flat(lat, lon):
    return np.zeros_like(lat)


def millau():
    return next(r['entry'] for r in frentrygantries.catalogue()[1].query(3.02, 44.13, 3.03, 44.14)
                if r['entry']['way'] == MILLAU)


def context(lanes=2, way=MILLAU, link=True):
    path = exitsigns._xy(FRAME, millau()['approach'])
    spec = signroads.Spec(7.9, 'motorway', True, 1, link, lanes=lanes, drive_width=7.9)
    rows = signroads.Pavements([(f'osm:w{way}:road', spec, np.c_[path, np.zeros(len(path))], 7.9)])
    return SimpleNamespace(pavements=lambda *args: rows)


class EntryGantriesTest(unittest.TestCase):
    def test_millau_photo_assigns_one_panel_to_each_signed_lane(self):
        placed = frentrygantries.placements(FRAME, context(), BOX, flat)
        sign, = placed
        self.assertEqual(sign['id'], -MILLAU)
        self.assertEqual(sign['fr_support'], 'cantilever')
        self.assertGreaterEqual(sign['bottom']-sign['centre'][2], 6.)
        left, right = sign['panels']
        self.assertLess(left['offset'], right['offset'])
        self.assertEqual(left['fr_plan']['routes'], ['A75'])
        self.assertEqual(right['fr_plan']['routes'], ['A75'])
        through, = left['fr_plan']['panels']
        arrow, branch = right['fr_plan']['panels']
        self.assertEqual(through['names'], ['MONTPELLIER'])
        self.assertTrue(through['toll'])
        self.assertEqual(through['arrow_lanes'], 1)
        self.assertEqual(arrow['entry_arrow'], 1)
        self.assertEqual(branch['names'], ['CLERMONT-Fᵈ', 'CAHORS', 'MENDE', 'RODEZ'])
        self.assertFalse(branch.get('toll', False))
        self.assertEqual(branch['arrow_lanes'], 0)
        points = frhighwaysigns.build([], placed, (0., 0., 0.))[0]
        self.assertTrue(len(points) and np.isfinite(points).all())

    def test_one_owner_and_existing_guide_takes_precedence(self):
        context_ = context()
        sign, = frentrygantries.placements(FRAME, context_, BOX, flat)
        x, _, _ = sign['centre']
        self.assertEqual(frentrygantries.placements(FRAME, context_, (-160., -160., x, 160.), flat), [])
        self.assertEqual(frentrygantries.placements(FRAME, context_, (x, -160., 160., 160.), flat), [sign])
        self.assertEqual(frentrygantries.placements(FRAME, context_, BOX, flat, existing=[sign]), [])

    def test_missing_way_wrong_lane_count_and_mainline_do_not_spawn(self):
        for candidate in (context(way=1), context(lanes=1), context(link=False)):
            self.assertEqual(frentrygantries.placements(FRAME, candidate, BOX, flat), [])
        self.assertEqual(frentrygantries.placements(FRAME, context(), BOX, flat, left_hand=True), [])

    def test_exact_directed_source_alias_can_identify_an_already_rendered_two_lane_link(self):
        source = context(way=114)
        fid, spec, path, width = source.pavements()[0]
        alias = spec._replace(way_ids=frozenset({MILLAU}))
        source.pavements = lambda *args: signroads.Pavements([(fid, alias, path, width)])
        sign, = frentrygantries.placements(FRAME, source, BOX, flat)
        self.assertEqual(sign['id'], -MILLAU)
        narrow = alias._replace(lanes=1)
        source.pavements = lambda *args: signroads.Pavements([(fid, narrow, path, width)])
        self.assertEqual(frentrygantries.placements(FRAME, source, BOX, flat), [])


if __name__ == '__main__':
    unittest.main()

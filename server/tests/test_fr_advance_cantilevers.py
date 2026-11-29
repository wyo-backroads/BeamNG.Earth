"""One-sided French exit-advance supports and the clear-ground fallback."""
import unittest

import numpy as np

from test_sign_layout import BOX, FRAME, fixture, flat
import exitsigns
import frhighway_refs
import frhighwaysigns
import geodesy
import highwaysigns
import signmesh


class AdvanceCantileverTest(unittest.TestCase):
    def setUp(self):
        objs, self.rows, self.context = fixture()
        self.source = objs[1]
        self.source['exit']['main_tags'] = {'highway': 'motorway', 'ref': 'A630'}

    def layout(self, *, box=BOX, chunks=()):
        return highwaysigns.guide_layout(FRAME, [self.source], self.context, box, flat,
                                         chunks=chunks, mph=False, french=True)

    def test_numbered_advance_uses_one_clear_right_post_and_raised_face(self):
        self.source['exit']['label'] = {'ref': '18', 'names': [
            'LÉOGNAN', 'CADAUJAC', "VILLENAVE D'ORNON"], 'routes': []}
        roadside, _ = self.layout()
        signs = [s for s in roadside if s['kind'] == 'advance']
        self.assertEqual({s['distance'] for s in signs}, {'500 m', '1000 m'})
        for s in signs:
            arm = s['fr_advance_arm']
            centre = np.asarray(s['centre'][:2])
            direction = np.asarray(s['travel'])
            right = np.array([direction[1], -direction[0]])
            post = centre+right*arm['post']
            self.assertFalse(exitsigns._clear(centre, 0., exitsigns._outlines(self.rows)))
            self.assertTrue(exitsigns._clear(post, .8, exitsigns._outlines(self.rows)))
            self.assertGreaterEqual(s['bottom']-exitsigns._ground_z(FRAME, flat, s['road_point']), 6.-1e-6)
            self.assertGreater(arm['post'], s['width']/2)
            self.assertLess(arm['post']-arm['left'], 10.01)
            pts, _, _, _, mats = frhighwaysigns.build([s], [], (0., 0., 0.))
            self.assertIn(signmesh.METAL, mats)
            ground = pts[pts[:, 2] < s['bottom']-1.]
            self.assertTrue(len(ground))
            self.assertTrue(np.all(np.linalg.norm(ground[:, :2]-post, axis=1) < .8))

    def test_unnumbered_service_area_keeps_legend_and_single_tile_owner(self):
        self.source['exit']['label'] = {'ref': '', 'names': ['AIRE DE THOUARS NORD'], 'routes': []}
        sides, _ = self.layout()
        sign = next(s for s in sides if s['distance'] == '1000 m')
        self.assertIn('fr_advance_arm', sign)
        panel = frhighwaysigns.compose(sign['label'], True, sign['distance'], roadside=True)['panels'][0]
        self.assertEqual(panel['ref'], '')
        self.assertEqual(panel['distance'], '1000 m')
        tiled = [s for a, b in ((-1300., -1000.), (-1000., -850.))
                 for s in self.layout(box=(a, -60., b, 60.))[0]
                 if s['distance'] == '1000 m']
        self.assertEqual(tiled, [sign])

    def test_deck_across_arm_keeps_original_shoulder_board(self):
        self.source['exit']['label'] = {'ref': '', 'names': ['AIRE DE THOUARS NORD'], 'routes': []}
        deck = {'deck': True, 'n': [[-503., -3.4, 7.], [-497., -3.4, 7.]], 'w': 1.}
        sides, _ = self.layout(chunks=[deck])
        sign = next(s for s in sides if s['distance'] == '500 m')
        self.assertNotIn('fr_advance_arm', sign)
        self.assertTrue(exitsigns._clear(np.asarray(sign['centre'][:2]), sign['width']/2+.5,
                                         exitsigns._outlines(self.rows)))

    def test_thouars_fixture_fills_missing_index_row_and_leaves_live_names_alone(self):
        frame = geodesy.EnuFrame(44.78516, -.59265)
        box = (-100., -100., 100., 100.)
        fallback = frhighway_refs.supplement([], frame, box)
        row = next(row for row in fallback if row['exit']['ramp_id'] == 1249930850)
        self.assertEqual(row['exit']['label']['names'], ['Aire de Thouars Nord'])
        live = dict(row, exit=dict(row['exit'], fr_bundled=False))
        self.assertEqual(frhighway_refs.supplement([live], frame, box), [live])
        self.assertEqual(frhighway_refs.enrich([live]), [live])


if __name__ == '__main__':
    unittest.main()

import json
import unittest
from unittest.mock import patch

import numpy as np

import frbridgerails
import geodesy
import guardrails
import mapgeom
import roadmesh
import roads


FRAME = geodesy.EnuFrame(46.142, 5.625)
MOTORWAY = roads.Spec(14., 'paved', False, 'motorway', True, dir=1)
PROFILE = np.array(((0., 0., 20.), (47., 0., 23.), (94., 2., 25.)))


def parts(spec=MOTORWAY, profile=PROFILE):
    return [('span', spec, profile[:, :2], profile[:, 2], 5.625)]


def geometry(box, source=None):
    source = parts() if source is None else source
    chunks = roads._deck_chunks([(fid, spec, np.c_[xy, z], lon) for fid, spec, xy, z, lon in source], box)
    shown, nearby = ([c for c in chunks if bool(c.get('ctx')) == state] for state in (False, True))
    runs = roadmesh.parapet_runs(shown, nearby)
    frbridgerails.plan(FRAME, box, runs, source)
    return shown, nearby, runs


@patch('euguardrails.country_at', return_value='FR')
@patch('euguardrails.enabled', return_value=True)
class FrenchBridgeRailTest(unittest.TestCase):
    @staticmethod
    def _surface(span=20., refine=True):
        edge = np.array([[0., 7.45], [span, 7.45]])
        norm = np.array([[0., 1.], [0., 1.]])
        run = dict(edge=edge, z=np.array([20., 21.]), out=norm, mid=edge,
                   inner=edge - norm * roadmesh.PARAPET_W, line=edge - norm * roadmesh.PARAPET_W * .5,
                   ends=edge.tolist(), nose=False, v=None)
        return dict(deck_runs=[run], fr_edge_clearance=refine, fixed=True,
                    xy=np.array([[0., -7.45], [span, -7.45], [span, 7.45], [0., 7.45]]),
                    deck_z=np.array([20., 21., 21., 20.]), deck_depth=1.0, rs_face=True,
                    T=np.array([[0, 1, 2], [2, 3, 0]]))

    @staticmethod
    def _crossing(x, z=20.):
        return dict(n=[[x, -10., z], [x, 20., z]], w=6., m="asphalt")

    def test_surface_clearance_retains_the_unblocked_part_of_a_long_edge(self, *_):
        deck = self._surface()
        approach = self._crossing(20.)
        runs = roadmesh.parapet_runs([deck], ground=[approach])
        self.assertEqual(len(runs), 1)
        edge = runs[0]["edge"]
        np.testing.assert_allclose(edge[:, 0], [0., 16.])
        np.testing.assert_allclose(runs[0]["z"], [20., 20.8])
        self.assertEqual(len(deck["deck_runs"][0]["ends"]), 2)
        source = parts(profile=np.array([[0., 0., 20.], [20., 0., 21.]]))
        frbridgerails.plan(FRAME, (-1., -9., 21., 9.), runs, source)
        mesh = roadmesh.deck([deck], (0., 0., 0.), parapets=runs)
        self.assertIn(frbridgerails.RAIL_STEEL, mesh[3])
        self.assertTrue(np.isfinite(mesh[0]).all())
        self.assertLess(mesh[1].max(), len(mesh[0]))

    def test_surface_interior_opening_preserves_access_but_ignores_a_lower_crossing(self, *_):
        deck = self._surface()
        runs = roadmesh.parapet_runs([deck], ground=[self._crossing(10.)])
        self.assertEqual(len(runs), 2)
        np.testing.assert_allclose([r["edge"][:, 0] for r in runs], [[0., 6.], [14., 20.]])
        # Probe rows do not add triangles to untouched spans.
        runs = roadmesh.parapet_runs([deck], ground=[self._crossing(10., z=10.)])
        self.assertEqual(len(runs), 1)
        np.testing.assert_array_equal(runs[0]["edge"], deck["deck_runs"][0]["edge"])
        self.assertEqual(roadmesh.parapet_runs([self._surface(refine=False)], ground=[self._crossing(20.)]), [])

    def test_box_rails_share_both_end_sections_and_posts_have_one_owner(self, *_):
        groups = []
        for box in ((-1., -25., 47., 25.), (47., -25., 96., 25.)):
            chunks, context, runs = geometry(box)
            self.assertEqual(len(runs), 2)
            self.assertTrue(all('fr_rail' in r for r in runs))
            dmesh = roadmesh.deck(chunks, (0., 0., 0.), context=context, parapets=runs)
            self.assertIn(frbridgerails.RAIL_STEEL, dmesh[3])
            end_faces, post_centres = [], []
            for run in runs:
                curb = np.full(len(run['z']), roadmesh.BRIDGE_CURB_H)
                meshes = list(frbridgerails.geometry(run, run['z'], curb))
                self.assertEqual(len(meshes), 8)
                for _, (p, _, _) in meshes[:2]:
                    end = run['edge'][np.argmin(abs(run['edge'][:, 0]-47.))]
                    end_faces.append(p[np.linalg.norm(p[:, :2]-end, axis=1) < .3])
                post_centres.append(frbridgerails._post_rows(run, run['z'], curb)[0][:, 0])
            groups.append((end_faces, post_centres))
        for left, right in zip(groups[0][0], groups[1][0]):
            np.testing.assert_allclose(np.unique(np.round(left, 5), axis=0), np.unique(np.round(right, 5), axis=0))
        for left, right in zip(groups[0][1], groups[1][1]):
            self.assertEqual((abs(left-47.) < .25).sum()+(abs(right-47.) < .25).sum(), 1)

    def test_short_ramp_and_local_street_decks_use_the_french_rail(self, *_):
        box = (-1., -25., 96., 25.)
        for source in (parts(profile=PROFILE[:2]), parts(MOTORWAY._replace(urban=True, cls='residential')),
                       parts(MOTORWAY._replace(link=True)), parts(MOTORWAY._replace(kind='gravel', cls='track'))):
            with self.subTest(spec=source[0][1]):
                chunks, context, runs = geometry(box, source)
                self.assertEqual(len(runs), 2)
                self.assertTrue(all('fr_rail' in r for r in runs))
                mesh = roadmesh.deck(chunks, (0., 0., 0.), context=context, parapets=runs)
                self.assertIn(frbridgerails.RAIL_STEEL, mesh[3])

    def test_mapped_special_styles_keep_precedence_on_their_deck_edge(self, *_):
        box = (-1., -25., 96., 25.)
        _, _, runs = geometry(box)
        q = runs[0]['line'][:len(runs[0]['line'])//2]
        la, lo, _ = FRAME.enu_to_geodetic(q[:, 0], q[:, 1], 0.)
        mapped = mapgeom.build('infrastructure', np.array(['barrier']), [(mapgeom.LINE, [[np.c_[lo, la]]])])
        mapped.attrs['tags'] = np.array([json.dumps({'barrier': 'jersey_barrier', 'bridge': 'yes'})])
        clean = np.c_[PROFILE[:, :2], PROFILE[:, 2]]
        guardrails._mapped_forest_rows(FRAME, lambda _: mapped, box, lambda la, lo: np.full(np.shape(la), 20.),
                                      decks=[{'n': clean, 'w': 14.}], parapets=runs, bridge_rails=True)
        self.assertNotIn('fr_rail', runs[0])
        self.assertIn('fr_rail', runs[1])


if __name__ == '__main__':
    unittest.main()

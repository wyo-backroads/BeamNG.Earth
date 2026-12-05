"""A mapped French school gets a warning and paint in the approaching lanes."""

from unittest.mock import patch
import unittest

import numpy as np

import frpavementtext
import frregulatorysigns
import frschoolzones as schools
import frwarningsmesh
import geodesy
import mapdata
import mapgeom
import roadmesh
import roads
import signmesh as sm
import signplacement


FRAME = geodesy.EnuFrame(47.35, 5.13)
BOX = (-80., -60., 80., 60.)


def _street(cls='residential', *, oneway=False):
    spec = roads.Spec(7., 'paved', True, cls, oneway=oneway, dir=1, kmh=30., lanes=2)
    return ('street', spec, np.array(((-72., 0., 0.), (72., 0., 0.))), FRAME.lon0)


def _place(name='École Les Tilleuls', category='elementary_school', status='open'):
    lat, lon, _ = FRAME.enu_to_geodetic(0., 16., 0.)
    source = mapgeom.build('places', np.array(['school']), [(mapgeom.POINT, [[np.array([[lon, lat]])]])])
    source.attrs.update({'basic_category': np.array([category]), 'confidence': np.array([.90]),
                         'name': np.array([name]), 'operating_status': np.array([status])})
    return source


def _build(street=None, places=None, country='FR', **kwargs):
    sign = sm.Mesh()
    paint = []
    records = schools.add(FRAME, [_street() if street is None else street], BOX, sign,
                          places=(_place(),) if places is None else places, country_at=lambda *_: country,
                          paint_out=paint, **kwargs)
    return records, sign, paint


class FrenchSchoolZonesTest(unittest.TestCase):
    def test_place_compaction_keeps_evidence_and_both_approaches(self):
        with patch('euguardrails.enabled', return_value=True):
            place = mapdata.slim_places(_place())
        self.assertEqual(schools.place_candidates(place), (0,))
        self.assertEqual(place.attrs, {})
        records, mesh, paint = _build(places=(place,))
        self.assertEqual({(tuple(r['into']), r['style']) for r in records},
                         {((1., 0.), 'triangle'), ((-1., 0.), 'triangle')})
        self.assertIn(sm.print_ink(sm.GLYPH), mesh.tm)
        west = np.vstack([m['poly'] for m in paint if m['poly'][0][0] < 0.])
        east = np.vstack([m['poly'] for m in paint if m['poly'][0][0] > 0.])
        self.assertEqual(len(west), len(east))
        self.assertGreater(len(west), 20)
        np.testing.assert_allclose(west, -east, atol=.001)
        self.assertTrue(np.all((-3.5 < west[:, 1]) & (west[:, 1] < 0.)))
        self.assertTrue(all(m['layer'] == 'mark' and m['m'] == 'line_bne_fr_white' for m in paint))

    def test_only_valid_school_context_gets_signs_and_paint(self):
        for kwargs in ({'places': ()}, {'country': 'BE'}, {'street': _street('motorway')},
                       {'places': (_place('Auto-école de la Gare', 'school'),)},
                       {'places': (_place(status='permanently_closed'),)}, {'roundabouts': {'street'}}):
            self.assertEqual(_build(**kwargs)[::2], ([], []))
        records, mesh, paint = _build(street=_street('secondary', oneway=True))
        self.assertEqual([(r['into'], r['style']) for r in records], [([1., 0.], 'yellow')])
        self.assertIn(sm.YELLOW, mesh.tm)
        self.assertTrue(all(p['poly'][0][0] < 0. for p in paint))

    def test_existing_crosswalk_and_a13a_do_not_get_duplicate_scenery(self):
        zebra = {'a': (-13., 3.5), 'b': (-13., -3.5), 'w': 3.5}
        mapped = {'codes': ['A13A'], 'pos': [-22., -4.7, 0.], 'into': [1., 0.]}
        records, _, paint = _build(crosswalks=(zebra,), records=(mapped,))
        self.assertEqual([r['into'] for r in records], [[-1., 0.]])
        self.assertTrue(all(abs(x+13.) > 1.75 for piece in paint for x, _ in piece['poly']))
        (face,) = frregulatorysigns._faces('FR:A13a;M9z[ecole]')
        self.assertEqual((face.code, face.plate), ('A13A', ('M9Z', 'ÉCOLE')))

    def test_symbols_stay_inside_faces_and_paint_pieces_are_convex(self):
        for yellow, size, z in ((True, .71, 1.89), (False, .72, 2.01)):
            mesh = sm.Mesh()
            schools._draw(mesh, (0., 0., 0.), (0., 1.), yellow)
            points = np.asarray(mesh.p)
            _, _, inside = frwarningsmesh._triangle_rings()
            white = inside*size+(0., z)
            black = np.unique(np.asarray(mesh.t)[np.asarray(mesh.tm) == sm.print_ink(sm.BLACK)])
            self.assertGreater(len(black), 10)
            self.assertTrue(all(signplacement.inside(p, white) and signplacement.distance(p, white) > .02
                                for p in points[black][:, (0, 2)]))
        for word in ('BUS', 'ÉCOLE'):
            for poly in frpavementtext.word(word, 2.04, 1.2):
                edges = np.roll(poly, -1, axis=0)-poly
                turns = signplacement.cross(edges, np.roll(edges, -1, axis=0))
                self.assertTrue((turns >= -1e-8).all() or (turns <= 1e-8).all())

    def test_road_mesh_drapes_pavement_legend_onto_a_grade(self):
        _, _, paint = _build()

        def grade(lat, lon):
            e, _, _ = FRAME.geodetic_to_enu(lat, lon, 0.)
            return 10.+e*.075

        p, triangles, _, materials, _ = roadmesh.build(FRAME, paint, grade, (0., 0., 0.))
        self.assertEqual(materials, ['line_bne_fr_white'])
        self.assertGreater(np.ptp(p[:, 2]), 1.5)
        np.testing.assert_allclose(p[:, 2], 10.+p[:, 0]*.075+roadmesh.LIFT['mark'], atol=.001)
        a, b, c = p[triangles].transpose(1, 0, 2)
        self.assertTrue(np.all(np.cross(b-a, c-a)[:, 2] > 0.))


if __name__ == '__main__':
    unittest.main()

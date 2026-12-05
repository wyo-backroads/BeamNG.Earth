"""French interchange warnings respect actual curvature and mapped controls."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import exitsigns
import frhighwaysigns
import frinterchangewarnings as warnings
import frregulatory
import geodesy
import mapgeom
import signmesh
import signroads


FRAME = geodesy.EnuFrame(50.77, 2.43)
BOX = (-132., -130., 132., 132.)
RAMP = signroads.Spec(5.2, 'trunk', True, 1, link=True, kmh=70)
MAIN = signroads.Spec(10., 'trunk', True, 1, kmh=90)


def _ll(points):
    xy = np.asarray(points)
    lat, lon, _ = FRAME.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
    return np.c_[lon, lat]


def fixture(rows, infra=(), connections=(), rings=()):
    ids = np.asarray([name for name, _, _ in rows])
    features = mapgeom.build('roads', ids, [(mapgeom.LINE, [[_ll(path)]]) for _, _, path in rows])
    features.attrs['class'] = np.asarray([s.cls for _, s, _ in rows])
    features.attrs['osm_junction'] = np.asarray(['roundabout' if name in rings else '' for name in ids])
    features.rules['connectors'] = mapgeom.rule_table(connections, 'text')
    features.rules['subclass'] = mapgeom.rule_table([(i, 'link', (0., 1.)) for i, (_, s, _) in enumerate(rows) if s.link], 'text')
    pavement = signroads.Pavements([(name, spec, np.c_[path, np.zeros(len(path))], spec.width)
                                    for name, spec, path in rows])
    infra_ids = ['mapped-'+str(i) for i in range(len(infra))]
    points = mapgeom.build('infrastructure', np.asarray(infra_ids, str),
                           [(mapgeom.POINT, [[_ll([point])]]) for _, point, _ in infra])
    points.attrs['class'] = np.asarray([kind for kind, _, _ in infra])
    points.attrs['tags'] = np.asarray([json.dumps(tags) for _, _, tags in infra])
    md = SimpleNamespace(cell=lambda *_args, **_kwargs: SimpleNamespace(layers={'infrastructure': points}))
    return md, features, pavement


def plan(data, box=BOX, occupied=(), regulatory=()):
    md, features, pavement = data
    context = SimpleNamespace(pavements=lambda *_: pavement)
    with patch('frinterchangewarnings.euguardrails.country_at', return_value='FR'):
        return warnings.placements(md, FRAME, context, features, box, lambda a, b: np.zeros_like(a),
                                   occupied=occupied, regulatory=regulatory)


def bend(side=1):
    return [(-118., 0.), (-47., 0.), (-17., -side), (0., -5.*side), (11., -14.*side),
            (16., -35.*side), (18., -72.*side), (20., -100.*side)]


class InterchangeWarningTest(unittest.TestCase):
    def test_opposite_curves_select_mirrored_warning_and_outer_j4(self):
        for side in (-1, 1):
            rows = [('ramp', RAMP, bend(side))]
            data = fixture(rows)
            signs = plan(data)
            self.assertEqual([(s['kind'], s['side']) for s in signs], [('bend', side), ('j4', side), ('j4', side)])
            warning, marker, repeat = signs
            self.assertLess(warning['road_point'][0], marker['road_point'][0])
            self.assertGreater(side*(marker['centre'][1]-marker['road_point'][1]), 1.)
            self.assertGreater(np.linalg.norm(marker['road_point']-repeat['road_point']), 15.)
            self.assertTrue(exitsigns._clear(np.asarray(marker['centre'][:2]), marker['width']/2+.55,
                                           exitsigns._outlines(data[2])))
            vertices, triangles, _, _, ink = warnings.mesh(signs, (0., 0., 0.))
            self.assertTrue(np.isfinite(vertices[triangles]).all())
            self.assertTrue({frhighwaysigns.BLUE, signmesh.RED, signmesh.WHITE,
                             signmesh.print_ink(signmesh.BLACK)} <= set(ink))

    def test_a_bend_can_share_the_correct_ramp_speed_post(self):
        data = fixture([('ramp', RAMP, bend())])
        speed = dict(id='ramp', kind='exit_speed', centre=(-68., -8., 0.), travel=(1., 0.),
                     road_point=(-68., 0.), bottom=2., width=frregulatory.DIAMETER, height=1.25, post_offset=.12)
        shared, *_ = plan(data, occupied=[speed], regulatory=[speed])
        self.assertTrue(shared['shared'])
        self.assertEqual(shared['centre'], speed['centre'])
        self.assertEqual(shared['post_offset'], .12)
        self.assertAlmostEqual(shared['bottom'], speed['bottom']+speed['height']+.12)
        no_share, *_ = plan(data, regulatory=[dict(speed, id='another-ramp')])
        self.assertFalse(no_share.get('shared'))

    def test_yield_requires_an_explicit_node_and_same_connector(self):
        rows = [('ramp', RAMP, [(-118., -35.4), (0., 0.)]),
                ('through', MAIN, [(-95., 0.), (0., 0.), (98., 0.)])]
        junction = [(0, 'merge', (1., 1.)), (1, 'merge', (.49, .49))]
        node = ('give_way', (-15., -4.5), {'direction': 'forward'})
        self.assertFalse(plan(fixture(rows, connections=junction)))
        self.assertFalse(plan(fixture(rows, [node])))
        data = fixture(rows, [node], junction)
        sign, = plan(data)
        self.assertEqual(sign['kind'], 'yield')
        vertices, triangles, _, _, ink = warnings.mesh([sign], (0., 0., 0.))
        plaque = vertices[triangles[ink == signmesh.print_ink(signmesh.GLYPH)], 2]
        red = vertices[triangles[ink == signmesh.RED], 2]
        self.assertGreaterEqual(plaque.min(), sign['bottom'])
        self.assertLess(plaque.max(), red.min())
        self.assertFalse(plan(fixture(rows, [node], junction, rings=['through'])))
        self.assertFalse(plan(fixture(rows, [node, ('stop', (-12., -3.6), {})], junction)))
        self.assertFalse(plan(data, occupied=[dict(sign, kind='give_way')]))

    def test_b2_side_needs_explicit_signed_evidence(self):
        rows = [('ramp', RAMP, [(-118., -26.), (80., -26.)])]
        allowed = ('road_sign', (-70., -26.), {'traffic_sign': 'FR:B2b', 'direction': 'forward'})
        denied = ('road_sign', (-70., -26.), {'traffic_sign': 'FR:B2b', 'direction': 'backward'})
        self.assertFalse(plan(fixture(rows, [('road_sign', (-70., -26.), {'traffic_sign': 'FR:C1'})])))
        self.assertFalse(plan(fixture(rows, [denied])))
        sign, = plan(fixture(rows, [allowed]))
        self.assertEqual((sign['kind'], sign['side']), ('no_right', 1))
        _, _, _, _, ink = warnings.mesh([sign], (0., 0., 0.))
        self.assertIn(signmesh.print_ink(signmesh.RED), ink)

    def test_neighbouring_tiles_emit_one_canonical_warning_and_marker(self):
        data = fixture([('ramp', RAMP, bend())])
        whole = plan(data)
        pair = plan(data, (-132., -130., -20., 132.))+plan(data, (-20., -130., 132., 132.))
        signature = lambda signs: [(s['kind'], s['id'], tuple(s['centre'])) for s in signs]
        self.assertCountEqual(signature(whole), signature(pair))

    def test_unavailable_optional_infrastructure_does_not_erase_bends(self):
        data = fixture([('ramp', RAMP, bend())])
        with patch.object(data[0], 'cell', side_effect=OSError('optional layer unavailable')):
            self.assertEqual([s['kind'] for s in plan(data)], ['bend', 'j4', 'j4'])


if __name__ == '__main__':
    unittest.main()

"""SOS advance scenery uses the same phone and its verified ground approach."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
import os
os.environ.setdefault("BNE_REGIONAL_DIR", str(Path(__file__).resolve().parent/"fixtures"/"regional"))

import frroadmesh
import frsos
import frtollsites
import geodesy
import mapgeom
import poleprofiles
import roadphones
import roads
import signmesh
import signplacement
import signroads
import signstream


FRAME = geodesy.EnuFrame(48.6, 7.7)
BOX = (-128., -50., 256., 50.)
MAIN = signroads.Spec(12., 'motorway', True, 1)


def flat(lat, lon):
    return np.zeros_like(lat)


def road(fid, spec, points):
    return fid, spec, np.column_stack((points, np.zeros(len(points)))), spec.width


def phone(x=210., y=-8.5):
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return dict(id=41, lat=float(lat), lon=float(lon), point=np.array((x, y, 0.)))


class FrenchSosTest(TestCase):
    def test_advance_reaches_the_same_phone_across_a_tile_seam(self):
        rows = signroads.Pavements([
            road('east', MAIN, [(-300., 0.), (78., 0.)]),
            road('phone', MAIN, [(78., 0.), (330., 0.)]),
            road('west', MAIN._replace(dir=-1, width=9.), [(-300., 16.), (330., 16.)]),
        ])
        context = SimpleNamespace(pavements=lambda *_: rows)
        tiles = [(-128., -50., 10., 50.), (10., -50., 256., 50.)]
        with (mock.patch.object(roadphones, 'nearby', return_value=[phone()]),
              mock.patch.object(frtollsites, '_approach_ends', wraps=frtollsites._approach_ends) as graph):
            (matched,) = roadphones.on_highways(FRAME, rows, BOX)
            signs = [sign for tile in tiles for sign in frsos.placements(None, FRAME, tile, flat, context)]
        graph.assert_called_once_with(rows)
        self.assertEqual(matched['road_id'], 'phone')
        self.assertEqual(len(signs), 1)
        (sign,) = signs
        self.assertEqual(sign['id'], matched['id'])
        self.assertEqual(sign['distance_m'], 200)
        np.testing.assert_allclose(sign['road_point'], (10., 0.), atol=1e-6)
        np.testing.assert_allclose(sign['centre'][:2], (10., -7.6), atol=1e-6)
        np.testing.assert_allclose(sign['travel'], (1., 0.))

    def test_phone_match_keeps_the_exact_reach_and_wide_road_clearance(self):
        main = road('main', MAIN, [(0., 0.), (400., 0.)])
        secondary = MAIN._replace(cls='secondary', width=71.)
        edge = road('wide', secondary, [(175., -58.), (250., -58.)])
        blocked = road('wide', secondary._replace(width=72.), [(175., -58.), (250., -58.)])
        candidates = [phone(y=-22.)]
        (match,) = roadphones.on_highways(FRAME, [main, edge], BOX, phones=candidates)
        self.assertEqual(match['road_id'], 'main')
        self.assertEqual(roadphones.on_highways(FRAME, [main, blocked], BOX, phones=candidates), [])
        self.assertEqual(roadphones.on_highways(FRAME, [main], BOX, phones=[phone(y=-22.001)]), [])

    def test_indexed_clearance_normalizes_nearby_polygons_and_preserves_ring_indices(self):
        square = np.array([(-1., -1.), (-1., 1.), (1., 1.), (1., -1.), (-1., -1.)])
        invalid = np.array([(-1., 0.), (0., 0.), (1., 0.), (-1., 0.)])
        outlines = signroads.Outlines([invalid, square, square + 400.])
        with mock.patch.object(signplacement, 'ring_of', wraps=signplacement.ring_of) as normalize:
            context = signplacement.Context(outlines)
            normalize.assert_not_called()
            self.assertFalse(context.clear((0., 0.)))
            self.assertFalse(context.visible((-3., 0.), (3., 0.)))
            self.assertEqual(normalize.call_count, 2)
            (index,) = context._near((-2., -2.), (2., 2.))
            self.assertEqual(index, 0)
            self.assertEqual(len(context.rings), 2)
            self.assertEqual(normalize.call_count, 3)
        np.testing.assert_array_equal(context.rings[index], signplacement.ring_of(square))

    def test_unrelated_phone_unverified_fork_and_overpass_are_omitted(self):
        lower = road('east', MAIN, [(-320., 0.), (140., 0.), (330., 0.)])
        bypass = road('bypass', MAIN._replace(link=True), [(140., 0.), (170., -40.)])
        bridge = {'deck': True, 'n': np.array([(10., -28.), (10., 5.)]), 'w': 5.}
        cases = [([lower], phone(y=8.5), ()), ([lower, bypass], phone(), ()), ([lower], phone(), [bridge])]
        for rows, mapped, decks in cases:
            context = SimpleNamespace(pavements=lambda *_: signroads.Pavements(rows))
            with mock.patch.object(roadphones, 'nearby', return_value=[mapped]):
                self.assertEqual(frsos.placements(None, FRAME, BOX, flat, context, decks), [])

    def test_guardrail_moves_the_post_outward_at_the_same_200_m_station(self):
        rows = signroads.Pavements([road('phone', MAIN, [(-300., 0.), (330., 0.)])])
        context = SimpleNamespace(pavements=lambda *_: rows)
        barrier = signplacement.pavement([(0.16, np.array([(-15., -7.6), (40., -7.6)]))])
        with (mock.patch.object(roadphones, 'nearby', return_value=[phone()]),
              mock.patch.object(frtollsites, '_mapped_barriers', return_value=barrier)):
            (sign,) = frsos.placements(None, FRAME, BOX, flat, context)
        self.assertEqual(sign['distance_m'], 200)
        np.testing.assert_allclose(sign['centre'][:2], (10., -8.4), atol=1e-6)

    def test_ce2a_and_distance_tab_are_valid_sign_tile_geometry(self):
        rows = signroads.Pavements([road('phone', MAIN, [(-300., 0.), (330., 0.)])])
        context = SimpleNamespace(pavements=lambda *_: rows)
        with (mock.patch.object(roadphones, 'nearby', return_value=[phone()]),
              mock.patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as lettering,
              TemporaryDirectory() as tmp):
            mesh = frsos.build(None, FRAME, BOX, flat, context, (), False, (0., 0., 0.))
            self.assertIsNotNone(mesh)
            self.assertEqual([call.args[1] for call in lettering.call_args_list], ['S.O.S.', '200 m'])
            self.assertTrue({signmesh.BLUE, signmesh.WHITE, signmesh.print_ink(signmesh.BLACK)} <= set(mesh[4]))
            self.assertTrue(np.isfinite(mesh[0]).all())
            self.assertEqual(signstream.write_tile(tmp, '/qa', 1, 0, 0, (mesh,))[1], 1)

    def test_empty_catalogue_neighbourhood_does_not_read_roads(self):
        context = SimpleNamespace(pavements=mock.Mock())
        with mock.patch.object(roadphones, 'nearby', return_value=[]):
            self.assertEqual(frsos.placements(None, FRAME, BOX, flat, context), [])
        context.pavements.assert_not_called()

    def test_phone_streams_with_both_town_sign_paths(self):
        x = np.array([-160., 410.])
        y = np.full(2, 65.)
        lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
        layer = mapgeom.build('roads', np.array(['a26']),
                              [(mapgeom.LINE, [[np.column_stack((lon, lat))]])])
        layer.attrs.update({'class': np.array(['motorway']), 'subtype': np.array(['road'])})
        recorded = phone(x=100., y=53.)
        with (mock.patch.object(roadphones, 'nearby', return_value=[recorded]),
              mock.patch('euguardrails.enabled', return_value=True),
              mock.patch('frlocaldirections.nearby', return_value=[]),
              mock.patch('townsigns.place', wraps=__import__('townsigns').place) as legacy):
            for towns in (None, mock.Mock(return_value=[])):
                with self.subTest(application_town_signs=towns is not None):
                    posts, walks, deferred = [], [], []
                    chunks = roads.build_tile(FRAME, 0, 0, [layer], flat, signs=[], walks=walks, props=posts,
                                              pole_profile=poleprofiles.FR_KIT, towns=towns,
                                              ground=lambda x, y: np.full_like(x, .75), roadside_jobs=deferred)
                    self.assertFalse(any(r[0] == 'fr_sos_phone' for r in posts))
                    for finish in deferred:
                        finish(())
                    (row,) = [r for r in posts if r[0] == 'fr_sos_phone']
                    np.testing.assert_allclose(row[1:4], [100., 53., .75])
                    with TemporaryDirectory() as tmp:
                        vfs, _ = roads.write_tile(tmp, '/qa', 1, 0, 0, chunks, props=posts)
                        data = json.loads((Path(tmp) / Path(vfs).name).read_text())
                    kinds = (data['props']['groups'][int(r[0])] for r in data['props']['items'])
                    self.assertEqual(list(kinds).count('fr_sos_phone'), 1)
            legacy.assert_called_once()

    def test_phone_tile_ownership_and_deck_clearance(self):
        rows = [road('phone', MAIN, [(-100., 0.), (340., 0.)])]
        own = (0., -40., 210., 40.)
        other = (210., -40., 400., 40.)
        deck = [(np.array([(210., -28.), (210., 5.)]), 2.5)]
        with mock.patch.object(roadphones, 'nearby', return_value=[phone()]):
            self.assertEqual(roadphones.forest_props(FRAME, rows, own, flat), [])
            self.assertEqual(roadphones.forest_props(FRAME, rows, other, flat, decks=deck), [])
            self.assertEqual(len(roadphones.forest_props(FRAME, rows, other, flat)), 1)
            bands = SimpleNamespace(intersects=mock.Mock(return_value=True))
            self.assertEqual(roadphones.forest_props(FRAME, rows, other, flat, bands=bands), [])
            bands.intersects.assert_called_once()

    def test_mapped_precedence_exact_way_and_direction_for_refuge_estimates(self):
        rows = [road('east', MAIN, [(-300., 0.), (330., 0.)])]
        anchor = dict(phone(y=0.), id='refuge', inferred=True, travel=[1., 0.], ways=[20])
        for mapped in ([anchor, phone()], [phone(), anchor]):
            (result,) = roadphones.on_highways(FRAME, rows, BOX, phones=mapped)
            self.assertEqual(result['id'], 41)
        with mock.patch.object(roadphones, 'nearby', return_value=[anchor]):
            self.assertFalse(roadphones.forest_props(FRAME, rows, BOX, flat, way_ids={'east': 10}))
            delivered = []
            self.assertTrue(roadphones.forest_props(FRAME, rows, BOX, flat, way_ids={'east': 20},
                                                   accepted=delivered))
            self.assertTrue(delivered[0]['inferred'])
        reverse = dict(anchor, travel=[-1., 0.])
        self.assertFalse(roadphones.on_highways(FRAME, rows, BOX, phones=[reverse]))

    def test_no_advert_without_hardware_or_safe_access(self):
        rows = [road('east', MAIN, [(-300., 0.), (330., 0.)])]
        mesh = signmesh.Mesh()
        def barrier(y):
            return [[9, 210., y, 0., 0., 0., .88, 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.]]
        with mock.patch.object(roadphones, 'nearby', return_value=[phone()]):
            for options in (dict(guardrails=barrier(-6.5)), dict(mounted={41}),
                            dict(cover_fn=lambda lat, lon, fetch: (np.full_like(lat, 80), True)),
                            dict(ground=lambda x, y: y*2.)):
                delivered = []
                self.assertFalse(roadphones.forest_props(FRAME, rows, BOX, flat, accepted=delivered, **options))
                self.assertFalse(frsos.add(FRAME, rows, BOX, flat, mesh, delivered))
                self.assertFalse(mesh.t)
            delivered = []
            (post,) = roadphones.forest_props(FRAME, rows, BOX, flat, accepted=delivered, guardrails=barrier(-7.))
            self.assertAlmostEqual(post[2], -6.4)
            (advance,) = frsos.add(FRAME, rows, BOX, flat, mesh, delivered)
            self.assertEqual(advance['distance_m'], 200)
            self.assertEqual(advance['phone'], '41')
            with mock.patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as lettering:
                (local,) = frsos.add(FRAME, rows, (145., -50., 256., 50.), flat, mesh, delivered)
            self.assertEqual(local['distance_m'], 0)
            self.assertEqual([c.args[1] for c in lettering.call_args_list], ['S.O.S.'])

    def test_generated_shoulders_suppress_duplicate_wrong_side_and_railway_phones(self):
        rows = [road('east', MAIN, [(-300., 0.), (330., 0.)])]
        candidates = [phone(y=-6.1), dict(phone(y=-6.12), id=42), dict(phone(y=7.), id=43),
                      dict(phone(x=70.), id=44, operator='S.N.C.F.')]
        for batch in (candidates, candidates[::-1]):
            (result,) = roadphones.on_highways(FRAME, rows, BOX, phones=batch)
            self.assertEqual(result['id'], 41)
            self.assertAlmostEqual(result['point'][1], -6.75)

    def test_inference_sources_are_current_and_conservative(self):
        bays = roadphones._bays()
        self.assertTrue(bays)
        self.assertEqual(len(bays), len({r['id'] for r in bays}))
        for bay in bays:
            self.assertTrue(bay['inferred'])
            self.assertGreaterEqual(bay['surveyed'], 20)
            self.assertGreaterEqual(10 * bay['matched'], 9 * bay['surveyed'])
            self.assertEqual(len(set(bay['support'])), 2)

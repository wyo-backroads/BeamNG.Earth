"""Geometry, evidence and ownership for temporary French road signs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import cdae
import frroadmesh
import frwarningsmesh
import frworkzones as work
import geodesy
import mapgeom
import signmesh as sm
import signplacement


FRAME = geodesy.EnuFrame(45.193, 5.738)
BOX = (0., 0., 100., 100.)
ROAD_Y = 40.
ROAD_WIDTH = 7.2


def _roads(cls='secondary', direction=0):
    spec = SimpleNamespace(cls=cls, kind='paved', dir=direction, oneway=bool(direction), width=ROAD_WIDTH, link=False)
    points = np.array([[-20., ROAD_Y, 6.], [110., ROAD_Y, 6.]])
    return [('road-1', spec, points, 1.65)]


def _layer(name, kind, coords, tags, *, ident, cls):
    pts = np.asarray(coords, dtype=float)
    lat, lon, _ = FRAME.enu_to_geodetic(pts[:, 0], pts[:, 1], 0.)
    feats = mapgeom.build(name, np.array([ident]), [(kind, [[np.column_stack((lon, lat))]])])
    feats.attrs.update({'class': np.array([cls]), 'tags': np.array([json.dumps(tags)])})
    return feats


def _site(tags=None, *, x=58., y=20., ident='mapped-construction'):
    ring = [(x, y), (x+16., y), (x+16., y+13.), (x, y+13.), (x, y)]
    return _layer('land_use', mapgeom.POLYGON, ring, tags or {'landuse': 'construction'}, ident=ident,
                  cls='construction')


def _node(tags, *, x=45., y=33., ident='work-post'):
    return _layer('infrastructure', mapgeom.POINT, [(x, y)], tags, ident=ident, cls='road_sign')


def _road_tags(tags, *, ident='road-1'):
    return _layer('roads', mapgeom.LINE, [(-20., ROAD_Y), (110., ROAD_Y)], tags, ident=ident, cls='secondary')


class FrenchWorkzoneTest(unittest.TestCase):
    def test_parser_requires_explicit_works_context_for_speed(self):
        for raw in ('FR:B14[50]', 'DE:AK5;B14[30]', 'KC1[RUE DES AK5];B14[30]'):
            with self.subTest(raw=raw):
                self.assertEqual(work._faces(raw), ())
        self.assertEqual(work._faces('FR:AK5;B14[30];B14[130]'), (work.Face('AK5'), work.Face('B14', '30')))

    def test_parser_limits_supported_closure_and_alternating_legends(self):
        self.assertEqual(work._faces('FR:KC1[Route barrée];KC1[Circulation alternée];KC1[Hors bourg]'),
                         (work.Face('KC1', 'ROUTE BARREE'), work.Face('KC1', 'CIRCULATION ALTERNEE')))
        self.assertEqual(work._faces('FR:KC1(Route barrée);B14(30)'),
                         (work.Face('KC1', 'ROUTE BARREE'), work.Face('B14', '30')))
        self.assertEqual(work._faces('FR:AK5;KC1[Route barrée];KM9[Sauf riverains];B14[30]'), (work.Face('AK5'),))

    def test_no_entry_overtaking_and_end_restrictions_require_temporary_evidence(self):
        for code in ('B1', 'B3', 'B31', 'B34', 'B34A'):
            with self.subTest(code=code):
                raw = f'FR:{code}'
                self.assertEqual(work._faces(raw), ())
                self.assertEqual(work._faces(raw, temporary=True), (work.Face(code),))
                self.assertEqual(work._faces(f'{raw};KM9[Sauf riverains]', temporary=True), ())
                tagged = _node({'temporary': 'yes', 'traffic_sign': raw, 'direction': '270'})
                asset = sm.Mesh()
                post, = work.add(FRAME, _roads(direction=1), BOX, asset, infrastructure=[tagged])
                self.assertEqual(post['codes'], [code])
                self.assertIn(sm.WHITE, asset.tm)
                self.assertIn(sm.METAL, asset.tm)

    def test_optional_cone_and_striped_delineator_fit_on_the_traffic_clear_footprint(self):
        mesh = sm.Mesh()
        work.draw(mesh, (0., 0., 0.), (0., 1.), (work.Face('AK5'),), cone=True)
        np.testing.assert_array_less(np.abs(np.asarray(mesh.p)[:,0]), .541)
        self.assertIn(sm.print_ink(sm.RED), mesh.tm)
        self.assertIn(sm.BLACK, mesh.tm)

    def test_mapped_yellow_warning_variants_are_distinct_meshes(self):
        codes = sorted(work.TRIANGLES)
        variants = []
        for code in codes:
            faces = work._faces(f'FR:{code}')
            self.assertEqual(faces, (work.Face(code),))
            mesh = sm.Mesh()
            work.draw(mesh, (0., 0., 0.), (0., 1.), faces)
            self.assertIn(sm.YELLOW, mesh.tm)
            self.assertIn(sm.RED, mesh.tm)
            self.assertIn(sm.print_ink(sm.BLACK), mesh.tm)
            variants.append(np.asarray(mesh.p).round(6).tobytes())
        self.assertEqual(len(set(variants)), len(codes))

    def test_every_warning_pictogram_stays_inside_the_yellow_face(self):
        inner = frwarningsmesh._triangle_rings()[2] * work.TRIANGLE_WIDTH_M
        edges = np.roll(inner, -1, axis=0) - inner
        for code in sorted(work.TRIANGLES):
            with self.subTest(code=code):
                mesh = sm.Mesh()
                work._triangle(mesh, code, 0.)
                vertices = np.asarray(mesh.p)
                # All geometry in front of the face is printed ink, including the signal's coloured lenses.
                ink = vertices[vertices[:, 1] < frroadmesh.BOARD_FACE_Y][:, (0, 2)]
                self.assertGreater(len(ink), 0)
                delta = ink[:, None, :] - inner
                inward = (edges[:, 0] * delta[:, :, 1] - edges[:, 1] * delta[:, :, 0])
                distance = inward / np.linalg.norm(edges, axis=1)
                self.assertGreaterEqual(float(distance.min()), .015)

    def test_works_stack_exports_faces_and_trestle_to_a_readable_mesh(self):
        mesh = sm.Mesh()
        faces = (work.Face('AK5'), work.Face('KC1', 'TRAVAUX'), work.Face('B14', '30'))
        work.draw(mesh, (0., 0., 0.), (0., 1.), faces)
        for material in (sm.YELLOW, sm.RED, sm.WHITE, sm.METAL, sm.print_ink(sm.BLACK)):
            self.assertIn(material, mesh.tm)
        verts = np.asarray(mesh.p)
        self.assertTrue(np.isfinite(verts).all())
        self.assertGreater(float(np.ptp(verts[:, 1])), .3, 'stand feet have depth behind the sign face')
        self.assertGreater(float(np.ptp(verts[:, 2])), 1.5, 'three faces occupy a stacked front')
        red_z = sorted(float(verts[i, 2]) for tri, mat in zip(mesh.t, mesh.tm) if mat == sm.RED for i in tri)
        self.assertGreater(max(b-a for a,b in zip(red_z, red_z[1:])), .25,
                           'the circular speed face and triangular warning leave room for the text board')
        with TemporaryDirectory() as temp:
            file = Path(temp) / 'temporary-signs.cdae'
            self.assertTrue(mesh.write(file))
            self.assertTrue(cdae.read(file))

    def test_frontage_emits_one_advance_warning_off_the_pavement(self):
        mesh = sm.Mesh()
        post, = work.add(FRAME, _roads(), BOX, mesh, land_use=[_site()])
        self.assertEqual(post['codes'], ['AK5', 'KC1'])
        x, y, z = post['pos']
        self.assertLess(x, 58., 'advance stack precedes the construction frontage')
        np.testing.assert_allclose(post['into'], [1., 0.], atol=.001)
        self.assertAlmostEqual(z, 6.)
        shoulder_edge = ROAD_Y - ROAD_WIDTH/2
        self.assertLess(y, shoulder_edge)
        self.assertLess(float(np.asarray(mesh.p)[:, 1].max()), shoulder_edge, 'the entire mesh clears driving space')

    def test_tile_boundary_and_duplicate_source_never_duplicate_the_stack(self):
        site = _site()
        post, = work.add(FRAME, _roads(), BOX, sm.Mesh(), land_use=[site, site])
        x = post['pos'][0]
        left = work.add(FRAME, _roads(), (0., 0., x, 100.), sm.Mesh(), land_use=[site])
        right = work.add(FRAME, _roads(), (x, 0., 100., 100.), sm.Mesh(), land_use=[site])
        self.assertEqual(left, [])
        self.assertEqual(right, [post])

    def test_frontage_has_no_inferred_motorway_restriction_or_foreign_signs(self):
        site = _site()
        self.assertEqual(work.add(FRAME, _roads('motorway'), BOX, sm.Mesh(), land_use=[site]), [])
        self.assertEqual(work.add(FRAME, _roads(), BOX, sm.Mesh(), land_use=[site],
                                  country_at=lambda *_: 'IT'), [])

    def test_buildings_and_adjacent_pavement_block_unsafe_placements(self):
        site = _site()
        reserved = np.array([[25., 29.], [54., 29.], [54., 38.], [25., 38.]])
        self.assertEqual(work.add(FRAME, _roads(), BOX, sm.Mesh(), land_use=[site],
                                  obstacles=signplacement.Context([reserved])), [])
        self.assertEqual(work.add(FRAME, _roads(), BOX, sm.Mesh(), land_use=[site],
                                  pavement_rings=[reserved]), [])

    def test_mapped_stack_needs_facing_matching_its_carriageway(self):
        text = 'FR:AK17;B14[30];KC1[Circulation alternée]'
        body = _node({'traffic_sign': text, 'direction': '270'})
        mesh = sm.Mesh()
        post, = work.add(FRAME, _roads(direction=1), BOX, mesh, infrastructure=[body])
        self.assertEqual(post['codes'], ['AK17', 'B14', 'KC1'])
        self.assertEqual(post['id'], 'work-post')
        for roads, node in ((_roads(direction=-1), body), (_roads(), _node({'traffic_sign': text}))):
            self.assertEqual(work.add(FRAME, roads, BOX, sm.Mesh(), infrastructure=[node]), [])

    def test_tagged_temporary_roads_add_only_their_mapped_qualifier(self):
        cases = (
            (_road_tags({'roadworks': 'yes', 'maxspeed:temporary': '30'}), ['AK5', 'B14']),
            (_road_tags({'construction': 'minor', 'hazard': 'loose_gravel'}), ['AK5', 'AK22']),
            (_road_tags({'construction': 'minor', 'hazard': 'slippery'}), ['AK5', 'AK4']),
            (_road_tags({'roadworks': 'yes', 'maxspeed': '30'}), ['AK5', 'KC1']),
            (_road_tags({'maxspeed:temporary': '30'}), ['AK5', 'KC1']),
            (_road_tags({'roadworks': 'yes', 'maxspeed:temporary': '30'}, ident='another-road'), ['AK5', 'KC1']),
        )
        for roads, expected in cases:
            with self.subTest(tags=roads.attrs['tags'].tolist(), ident=roads.ids.tolist()):
                post, = work.add(FRAME, _roads(), BOX, sm.Mesh(), land_use=[_site()], road_features=[roads])
                self.assertEqual(post['codes'], expected)
        self.assertEqual(work.add(FRAME, _roads(), BOX, sm.Mesh(),
                                  road_features=[_road_tags({'roadworks': 'yes', 'maxspeed:temporary': '30'})]), [])

    def test_dense_construction_areas_do_not_exceed_the_tile_post_budget(self):
        fid, spec, _, ground_width = _roads()[0]
        roads = [(fid, spec, np.array([[-20., ROAD_Y, 6.], [420., ROAD_Y, 6.]]), ground_width)]
        areas = [_site(x=40.+i*24., ident=f'works-area-{i:02d}') for i in range(work.MAX_AREAS+2)]
        posts = work.add(FRAME, roads, (0., 0., 400., 100.), sm.Mesh(), land_use=areas)
        self.assertEqual(len(posts), work.MAX_POSTS)
        self.assertEqual(len({row['id'] for row in posts}), len(posts))


if __name__ == '__main__':
    unittest.main()

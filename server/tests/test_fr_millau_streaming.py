import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import buildings
import blockworker
import cdae
import frmillau
import frsurfaces
import geotiles
import roadmesh
import roads


MILLAU_SURFACE = frsurfaces.road_material(frsurfaces.MILLAU_ASPHALT)


class MillauStreamingTest(unittest.TestCase):
    def setUp(self):
        self.frame = geotiles.WorldFrame(44.080, 3.0228)
        self.tile = (-1, 1)
        self.box = roads.tile_bbox(*self.tile)
        self.model = frmillau.canonical(self.frame, self.box)
        self.elev = lambda la, lo: np.full(np.shape(la), 400.0)
        self.view = roads.ChainView(roads.ChainStore(roads.BridgeProfiles, lambda key: None, self.elev), self.frame)

    def test_near_collider_covers_all_four_lanes_without_source_cells(self):
        context = []
        chunks = roads.build_tile(self.frame, *self.tile, [], self.elev, bridges=self.view,
                                 country='FR', deck_context=context)
        decks = [c for c in chunks if c.get('deck') and not c.get('ctx')]
        self.assertEqual({c['fid'] for c in decks}, set(frmillau.FEATURE_IDS))
        origin = np.array([*self.box[:2], 0.0])
        mesh = roadmesh.deck(chunks, origin, context=context, parapets=[], landmark=self.model)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'deck.cdae')
            roadmesh.write(path, mesh, collider=True)
            shape = cdae.read(path)
        material_names = [m['name'] for m in shape['materials']]
        self.assertIn(frmillau.WHITE_STEEL, material_names)
        self.assertIn(MILLAU_SURFACE, material_names)
        faces = []
        for mesh_record in shape['meshes']:
            if mesh_record['type'] != 0:
                continue
            data = cdae.mesh_arrays(mesh_record)
            for start, count, flags in data['primitives'].reshape(-1, 3):
                if material_names[flags & cdae.PRIM_MATERIAL_MASK] == MILLAU_SURFACE:
                    faces.extend(data['verts'][data['indices'][start:start + count].reshape(-1, 3)] + origin)
        triangles = np.asarray(faces)
        self.assertGreater(len(triangles), 0)
        a, b, c = triangles.transpose(1, 0, 2)
        e, f = b - a, c - a
        det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        for _fid, _spec, xyz, _lon in self.model.decks():
            index = np.abs(xyz[:, 1] - 380.).argmin()
            sample = xyz[index]
            tangent = xyz[index + 1, :2] - sample[:2]
            across = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
            for off in (-1.75, 1.75):
                delta = sample[:2] + across * off - a[:, :2]
                u = np.divide(delta[:, 0] * f[:, 1] - delta[:, 1] * f[:, 0], det,
                              out=np.full(len(det), -1.), where=np.abs(det) > 1e-8)
                v = np.divide(e[:, 0] * delta[:, 1] - e[:, 1] * delta[:, 0], det,
                              out=np.full(len(det), -1.), where=np.abs(det) > 1e-8)
                inside = (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.00001)
                self.assertTrue(inside.any(), (sample, off))
                z = a[:, 2] + u * e[:, 2] + v * f[:, 2]
                self.assertLess(np.min(abs(z[inside] - sample[2])), .03)

    def test_far_client_receives_custom_structure_and_pavement_before_sources_arrive(self):
        source = Mock()
        source.has.return_value = False
        with tempfile.TemporaryDirectory() as tmp:
            buildings.far_bridge_tile(self.frame, *self.tile, source, self.view, tmp, '/vfs', 1)
            manifest = json.loads(Path(tmp, f'brfar_1_{self.tile[0]}_{self.tile[1]}.json').read_text())
            mesh = cdae.read(Path(tmp, Path(manifest['shape']).name))
        source.cell.assert_not_called()
        self.assertTrue(source.prefetch.called)
        materials = {m['name'] for m in mesh['materials']}
        self.assertIn(frmillau.WHITE_STEEL, materials)
        self.assertIn(MILLAU_SURFACE, materials)

    def test_far_geotile_publishes_both_decks_and_the_structure_when_cells_are_pending(self):
        source = Mock()
        source.has.return_value = False
        pos = (44.0846, 3.0217)
        far_tile = geotiles.geobox(*geotiles.tile_of(*pos, geotiles.BRIDGE_Z), geotiles.BRIDGE_Z)
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(blockworker, '_s', Mock(md=source)),
              patch.object(blockworker, '_far_cells_ready', return_value=False),
              patch.object(blockworker, '_far_bridges', return_value=roads.ChainView(self.view.cs, far_tile.frame))):
            manifest, shapes, _ = blockworker._far_geo_build('brfar', far_tile, 13, tmp, '/vfs', None)
            names = {m['name'] for piece in shapes.values()
                     for m in cdae.read(Path(tmp, piece))['materials']}
        self.assertEqual(manifest['parts'].keys(), shapes.keys())
        self.assertGreater(len(shapes), 1)
        self.assertIn(frmillau.WHITE_STEEL, names)
        self.assertIn(MILLAU_SURFACE, names)

    def test_deck_paint_keeps_its_fitting_ribbon_without_a_second_asphalt_draw(self):
        context = []
        chunks = roads.build_tile(self.frame, *self.tile, [], self.elev, bridges=self.view,
                                 country='FR', deck_context=context)
        deck = [c for c in chunks if c.get('deck')]
        self.assertTrue(deck)
        self.assertTrue(all(c.get('millau_slab_only') for c in deck))
        origin = (*self.box[:2], 0.)
        mesh = roadmesh.build(self.frame, chunks, self.elev, origin, context=context)
        self.assertIsNotNone(mesh)
        self.assertTrue(any(m.startswith('line_') for m in mesh[3]))
        self.assertNotIn(roads.LOOK['paved']['m'], mesh[3])

    def test_far_deck_shares_the_near_projection_across_frames(self):
        shifted = geotiles.WorldFrame(44.084, 3.025)
        model = frmillau.canonical(shifted, (-2000., -2000., 2000., 2000.))
        origin = (-1021.3, -1035.6)
        meshes = buildings.far_bridge_slabs([], origin, model, box=model.box, frame=shifted)[None]
        self.assertEqual(len(meshes), 1)
        p, uv, t, mat, mats, _ = meshes[0]
        self.assertEqual(mats, [MILLAU_SURFACE])
        moved = geotiles.world_map(shifted, self.frame, p + (*origin, 0.))
        reference_origin = (*self.box[:2], 0.)
        near = moved - reference_origin, t, np.zeros_like(uv), [frsurfaces.MILLAU_ASPHALT], mat
        reference_uv = frsurfaces.asphalt_uv(near, self.frame, reference_origin)[2]
        offset = reference_uv - uv
        np.testing.assert_allclose(offset, np.rint(offset), atol=1e-7)

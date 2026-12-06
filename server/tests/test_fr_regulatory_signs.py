"""Mapped French sign inputs and driver-facing native placement."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import build_fr_regulatory_signs
import frregulatorysigns as signs
import furniture
import geodesy
import mapgeom
import signmesh as sm


FRAME = geodesy.EnuFrame(50.6734, 1.6552)
BOX = (0., 0., 100., 100.)


def roads(direction=0):
    spec = SimpleNamespace(cls='secondary', kind='paved', dir=direction, oneway=bool(direction), width=7.2, link=False)
    return [('road', spec, np.asarray(((0., 40., 6.), (92., 40., 6.))), 1.65)]


class FrenchMappedSignsTest(unittest.TestCase):
    def test_priority_end_compiler_only_uses_directed_entrances_once(self):
        def way(ident, nodes, coords, **tags):
            return dict(type='way', id=ident, nodes=nodes, tags={'highway': 'secondary', **tags},
                        geometry=[dict(lon=x, lat=y) for x, y in coords])

        entries = [
            way(1, [1, 2], [(1., 45.), (1.01, 45.)], priority_road='end'),
            way(2, [2, 3], [(1.01, 45.), (1.02, 45.)], priority_road='end'),
            way(3, [4, 5], [(1., 46.), (1.01, 46.)], oneway='-1', **{'priority_road:backward': 'end'}),
            way(4, [6, 7], [(1., 47.), (1.01, 47.)], highway='motorway', priority_road='end'),
        ]
        borders = SimpleNamespace(codes_at=lambda coords: ['FR'] * len(coords))
        first, backward = build_fr_regulatory_signs.priority_end_rows(entries, borders)
        self.assertEqual((first[0], first[3]['direction']), ('priority-end-w1-forward', '270.0'))
        self.assertEqual((backward[0], backward[3]['direction']), ('priority-end-w3-backward', '90.0'))
        self.assertEqual(backward[1:3], [10100000, 460000000])

    def test_mapped_sign_codes_preserve_exact_speed_distance_and_extent(self):
        got = signs._faces('FR:AB7,EB10;FR:B6d,M2[1500m];FR:C4a[70];FR:A17,M1[150]')
        self.assertEqual(got, (signs.Face('AB7'), signs.Face('B6D', plate=('M2', '1500 m')),
                               signs.Face('C4A', 70), signs.Face('A17', plate=('M1', '150 m'))))
        self.assertEqual(signs._faces('DE:B0;B6d,M9z[SAUF RIVERAINS];FR:C4b;FR:B25[²]'), ())
        self.assertEqual(signs._faces('FR:B7a,[Sauf Riverains]'), ())

    def test_mapped_bend_variants_keep_direction_and_can_share_a_distance_tab(self):
        faces = signs._faces('FR:A1a;FR:A1b;FR:A1c,M1[150 m];FR:A1d')
        self.assertEqual(faces, (signs.Face('A1A'), signs.Face('A1B'),
                                 signs.Face('A1C', plate=('M1', '150 m')), signs.Face('A1D')))
        mesh = sm.Mesh()
        site = signs.Site('n1', (52., 35.), faces[2:3], side=1, way=20)
        args = dict(way_ids={'road': 20}, country_at=lambda *_: 'FR', sites=[site])
        self.assertFalse(signs.add(FRAME, roads(-1), BOX, mesh, **args))
        [placed] = signs.add(FRAME, roads(1), BOX, mesh, **args)
        self.assertEqual(placed['codes'], ['A1C'])
        self.assertIn(sm.print_ink(sm.BLACK), mesh.tm)
        face_vertices = np.asarray(mesh.t)[np.asarray(mesh.tm) == sm.WHITE].ravel()
        self.assertAlmostEqual(np.asarray(mesh.p)[face_vertices, 2].min() - placed['pos'][2], 1.45, places=3)

    def test_bundled_ab2_stack_renders_offline_and_updates_once_from_live_tags(self):
        frame = geodesy.EnuFrame(46.2814424, 6.3508433)
        box = (-80., -35., 80., 35.)
        [bundled] = {s for s in signs.nearby(frame, box) if s.ident == 'n3985382672' and s.side == -1}
        self.assertEqual(bundled.faces, (signs.Face('AB2'), signs.Face('B33', 50)))
        paths = [(fid, spec, line-[46., 46., 0.], lon) for fid, spec, line, lon in roads(-1)]
        args = dict(way_ids={}, country_at=lambda *_: 'FR')
        [offline] = signs.add(frame, paths, box, sm.Mesh(), **args)
        self.assertEqual(offline['codes'], ['AB2', 'B33'])
        live = signs.Site(bundled.ident, bundled.xy, (signs.Face('AB2'), signs.Face('B31')), side=bundled.side)
        priority = signs.frprioritywarning.Site(live.ident, live.xy, 'warning', live.side)
        self.assertEqual(signs.include_priority_sites((), (priority,))[0].faces, (signs.Face('AB2'),))
        live_sites = signs.include_priority_sites((live,), (priority,))
        [preferred] = signs.add(frame, paths, box, sm.Mesh(), mapped_sites=live_sites, **args)
        self.assertEqual(preferred['codes'], ['AB2', 'B31'])

    def test_winter_codes_keep_supported_legends_and_render_entry_dates(self):
        faces = signs._faces('FR:A4,M9z[verglas frequent];B26,M9z[en cas de neige ou de verglas];B44;'
                             'B58,M11b1[du 01/11 au 31/03],M9z[Rappel];B59')
        self.assertEqual(faces, (
            signs.Face('A4', plate=('M9Z', 'VERGLAS FRÉQUENT')),
            signs.Face('B26', plate=('M9Z', 'EN CAS DE NEIGE OU DE VERGLAS')),
            signs.Face('B44'), signs.Face('B58', plate=('M9Z', 'RAPPEL')), signs.Face('B59')))
        self.assertFalse(signs._faces('FR:B26,M9z[SAUF RIVERAINS]'))
        self.assertEqual(signs._faces('FR:B58,M11b1'), (signs.Face('B58'),))
        stack = sm.Mesh()
        with patch.object(signs.frroadmesh, 'lettering', wraps=signs.frroadmesh.lettering) as lettering:
            self.assertEqual(signs._draw(stack, (0., 0., 0.), (0., 1.), faces[3:], .75), ['B58', 'B59'])
        self.assertEqual([c.args[1] for c in lettering.call_args_list],
                         ['FIN DE ZONE', 'RAPPEL', 'du 01/11 au 31/03', 'ZONE'])

    def test_photo_style_chain_stack_has_a_blue_three_line_conditional_plate(self):
        faces = signs._faces('FR:A4,M9z[VERGLAS FRÉQUENT];FR:B26,M9z[EN CAS DE NEIGE OU DE VERGLAS]')
        stack = sm.Mesh()
        with (patch.object(signs.frroadmesh, 'board', wraps=signs.frroadmesh.board) as board,
              patch.object(signs.frroadmesh, 'lettering', wraps=signs.frroadmesh.lettering) as lettering):
            self.assertEqual(signs._draw(stack, (0., 0., 0.), (0., 1.), faces, .75), ['A4', 'B26'])
        self.assertEqual([c.args[4:6] for c in board.call_args_list], [(sm.BLUE, sm.WHITE), (sm.WHITE, sm.BLACK)])
        self.assertEqual([(c.args[1], c.kwargs['white']) for c in lettering.call_args_list],
                         [('EN CAS DE NEIGE', True), ('OU', True), ('DE VERGLAS', True),
                          ('VERGLAS', False), ('FRÉQUENT', False)])
        self.assertIn(sm.print_ink(sm.GLYPH_WHITE), stack.tm)

    def test_vehicle_face_in_bundle_obeys_way_and_carriageway_geometry(self):
        sign = signs.Site('n7', (50., 35.), (signs.Face('B7A'),), side=1, way=20)
        args = dict(country_at=lambda *_: 'FR', sites=[sign])
        mesh = sm.Mesh()
        self.assertFalse(signs.add(FRAME, roads(), BOX, mesh, way_ids={'road': 21}, **args))
        self.assertFalse(signs.add(FRAME, roads(-1), BOX, mesh, way_ids={'road': 20}, **args))
        out, = signs.add(FRAME, roads(1), BOX, mesh, way_ids={'road': 20}, **args)
        self.assertEqual(out['into'], [1., 0.])
        self.assertEqual(out['code'], 'B7A')
        self.assertLess(out['pos'][1], 40.)
        self.assertIn(sm.print_ink(sm.BLACK), mesh.tm)
        self.assertFalse(signs.add(FRAME, roads(1), BOX, mesh, way_ids={'road': 20},
                                   country_at=lambda *_: 'BE', sites=[sign]))

    def test_priority_end_way_evidence_uses_its_direction_and_yields_to_a_measured_post(self):
        end = signs.Site('priority-end-w20-forward', (45., 40.), (signs.Face('AB7'),),
                         bearing=270., way=20, inferred=True)
        args = dict(way_ids={'road': 21}, country_at=lambda *_: 'FR')
        matched, = signs.add(FRAME, roads(), BOX, sm.Mesh(), sites=[end], **args)
        self.assertEqual((matched['kind'], matched['code'], matched['into']), ('fr-priority-end', 'AB7', [1., 0.]))
        explicit = signs.Site('n10', (59., 35.), end.faces, bearing=270.)
        preferred, = signs.add(FRAME, roads(), BOX, sm.Mesh(), sites=[explicit, end], **args)
        self.assertEqual((preferred['kind'], preferred['id']), ('fr-mapped-sign', explicit.ident))
        opposite = signs.Site('n11', (59., 45.), end.faces, bearing=90.)
        self.assertEqual(len(signs.add(FRAME, roads(), BOX, sm.Mesh(), sites=[opposite, end], **args)), 2)
        motorway = roads()
        motorway[0][1].cls = 'motorway'
        self.assertFalse(signs.add(FRAME, motorway, BOX, sm.Mesh(), sites=[end], **args))

    def test_bicycle_prohibition_remaps_only_with_a_verified_direction(self):
        prohibition = signs.Site('n12', (50., 39.), (signs.Face('B9B'),), bearing=270., way=20)
        args = dict(way_ids={'road': 21}, country_at=lambda *_: 'FR')
        row, = signs.add(FRAME, roads(), BOX, sm.Mesh(), sites=[prohibition], **args)
        self.assertEqual((row['code'], row['into']), ('B9B', [1., 0.]))
        uncertain = signs.Site('n13', (50., 40.), prohibition.faces, side=1, way=20)
        self.assertFalse(signs.add(FRAME, roads(), BOX, sm.Mesh(), sites=[uncertain], **args))

    def test_ambiguous_centerline_sign_needs_direction_and_known_stacks_share_one_post(self):
        faces = (signs.Face('AB6'), signs.Face('B6D', plate=('M2', '250 m')))
        mesh = sm.Mesh()
        no_direction = signs.Site('n8', (50., 40.), faces)
        args = dict(country_at=lambda *_: 'FR', way_ids={})
        self.assertFalse(signs.add(FRAME, roads(), BOX, mesh, sites=[no_direction], **args))
        mapped = signs.Site('n8', (50., 40.), faces, side=1)
        row, = signs.add(FRAME, roads(), BOX, mesh, sites=[mapped], **args)
        self.assertEqual(row['codes'], ['AB6', 'B6D'])
        self.assertEqual(row['pos'][2], 6.)
        self.assertIn(sm.RED, mesh.tm)

    def test_tow_away_and_extent_plates_stay_attached_to_declared_parking_restriction(self):
        parsed = signs._faces('FR:B6d,FR:M8d[35m],FR:M6a;FR:B6a3;FR:B6b2;FR:B33[60]')
        self.assertEqual(parsed, (signs.Face('B6D', plate=('M6A', ''), extent=('M8D', '35 m')),
                                  signs.Face('B6A3'), signs.Face('B6B2'), signs.Face('B33', 60)))
        self.assertFalse(signs._faces('FR:B6d,M6f(sauf livraisons, 8h-17h),M6a'))
        self.assertFalse(signs._faces('FR:B6d,M6a[SAUF LIVRAISONS]'))
        self.assertFalse(signs._faces('FR:B6D,M8C,M8D'))
        self.assertFalse(signs._faces('FR:B33'))

        mesh = sm.Mesh()
        site = signs.Site('n7', (52., 35.), parsed[:1], bearing=0.)
        row, = signs.add(FRAME, roads(), BOX, mesh, way_ids={}, country_at=lambda *_: 'FR', sites=[site])
        self.assertEqual(row['code'], 'B6D')
        self.assertEqual(row['into'], [0., -1.])
        points = np.asarray(mesh.p)[np.asarray(mesh.t)]
        norms = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
        painted = np.asarray(mesh.tm) == sm.print_ink(sm.BLACK)
        self.assertGreater(painted.sum(), 30)
        self.assertTrue((norms[painted, 1] > 0.).all())

    def test_live_nodes_are_collected_from_the_existing_signal_request(self):
        lat, lon, _ = FRAME.enu_to_geodetic(50., 35., 0.)
        feature = mapgeom.build('infrastructure', np.array(['gers-sign']),
                                [(mapgeom.POINT, [[np.array([[lon, lat]])]])])
        feature.attrs.update({'class': np.array(['road_sign']), 'src_record': np.array(['n8551125833@2']),
                              'tags': np.array(['{"traffic_sign":"FR:B6d","direction":"135"}'])})
        md = SimpleNamespace(cell=lambda *_a, **_k: SimpleNamespace(layers={'infrastructure': feature}))
        found = []
        furniture.signals_for(md, FRAME, ['one-cell'], regulatory_signs_out=found)
        got, = found
        self.assertEqual((got.ident, got.faces, got.bearing),
                         ('n8551125833', (signs.Face('B6D'),), 135.))

    def test_existing_matching_roundabout_arrow_takes_precedence_over_same_mapped_face(self):
        site = signs.Site('n9', (50., 35.), (signs.Face('B21-1'), signs.Face('AB1')), side=1)
        records = signs.add(FRAME, roads(), BOX, sm.Mesh(), way_ids={}, country_at=lambda *_: 'FR', sites=[site],
                            roundabout_arrows=(((50., 35.), (1., 0.)),))
        row, = records
        self.assertEqual(row['codes'], ['AB1'])

    def test_an_estimated_ice_warning_uses_its_paved_approach_and_yields_to_a_mapped_sign(self):
        warning = signs.Site('pass-1-1', (57., 40.), (signs.Face('A4', plate=('M9Z', 'VERGLAS FRÉQUENT')),),
                             bearing=270., way=20, inferred=True)
        layout = roads()
        args = dict(way_ids={'road': 20}, country_at=lambda *_: 'FR')
        row, = signs.add(FRAME, layout, BOX, sm.Mesh(), sites=[warning], **args)
        self.assertEqual((row['kind'], row['codes'], row['into']), ('fr-winter-warning', ['A4'], [1., 0.]))
        row, = signs.add(FRAME, layout, BOX, sm.Mesh(), sites=[warning], **dict(args, way_ids={'road': 21}))
        self.assertEqual(row['codes'], ['A4'])
        layout[0][2][:, 1] += 3.
        self.assertFalse(signs.add(FRAME, layout, BOX, sm.Mesh(), sites=[warning], **dict(args, way_ids={'road': 21})))
        layout[0][2][:, 1] -= 3.
        mapped = signs.Site('n11', (35., 35.), (signs.Face('B26'),), side=1, way=20)
        row, = signs.add(FRAME, layout, BOX, sm.Mesh(), sites=[warning, mapped], **args)
        self.assertEqual((row['kind'], row['codes']), ('fr-mapped-sign', ['B26']))
        layout[0][1].kind = 'gravel'
        self.assertFalse(signs.add(FRAME, layout, BOX, sm.Mesh(), sites=[warning], **args))

    def test_an_inferred_bundle_cannot_enable_a_mandatory_sign(self):
        data = {'sites': [['pass-1-1', 60000000, 450000000, {'traffic_sign': 'FR:B26;FR:A4', 'direction': '90'}, 20]]}
        row, = signs._source_rows(data, inferred=True)
        self.assertEqual(row[2], (signs.Face('A4'),))
        self.assertTrue(row[-1])

    def test_zone_and_reviewed_chain_sources_are_explicit_and_directional(self):
        data = {'sites': [
            ['post', 60000000, 450000000, {'traffic_sign': 'FR:B26;B59;B58,M9z[RAPPEL]', 'direction': '270'}, 20],
            ['chain', 60000000, 450000000, {'traffic_sign': 'FR:B26,M9z[SUR ROUTES ENNEIGÉES]', 'direction': '270'}, 20],
            ['missing-direction', 60000000, 450000000, {'traffic_sign': 'FR:B59'}, 20],
        ]}
        zone, = signs._source_rows(data, inferred=True, allowed=signs.ZONE_CODES)
        self.assertEqual(zone[2], (signs.Face('B59'), signs.Face('B58', plate=('M9Z', 'RAPPEL'))))
        chain, = signs._source_rows(data, inferred=True, allowed=signs.CHAIN_CODES)
        self.assertEqual(chain[2], (signs.Face('B26', plate=('M9Z', 'SUR ROUTES ENNEIGÉES')),))

    def test_winter_area_entry_and_exit_face_their_own_travel_directions(self):
        sites = [signs.Site('zone-in', (57., 40.), (signs.Face('B58'),), bearing=270., way=20, inferred=True),
                 signs.Site('zone-out', (35., 40.), (signs.Face('B59'),), bearing=90., way=20, inferred=True)]
        args = dict(way_ids={'road': 20}, country_at=lambda *_: 'FR')
        rows = signs.add(FRAME, roads(), BOX, sm.Mesh(), sites=sites, **args)
        self.assertEqual([(r['code'], r['into']) for r in rows], [('B58', [1., 0.]), ('B59', [-1., -0.])])
        self.assertLess(rows[0]['pos'][1], 40.)
        self.assertGreater(rows[1]['pos'][1], 40.)
        mapped = signs.Site('n12', (54., 35.), (signs.Face('B58'),), bearing=270., way=20)
        rows = signs.add(FRAME, roads(), BOX, sm.Mesh(), sites=[*reversed(sites), mapped], **args)
        self.assertEqual([(r['id'], r['code']) for r in rows], [('n12', 'B58'), ('zone-out', 'B59')])


if __name__ == '__main__':
    unittest.main()

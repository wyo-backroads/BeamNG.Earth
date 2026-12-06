import unittest

import exitsigns
import frhighwaysigns
import frlocaldirections
import frroadmesh
import frrouterefs
import signmesh


class FrenchRouteReferencesTest(unittest.TestCase):
    def test_route_list_preserves_suffixes_and_european_leading_zeros(self):
        self.assertEqual(
            frrouterefs.find('A 6;E 05;N 165;D 31bis;M\xa06202bis;T 20;D 938 ter;D31BIS;D 2 bis II;S 1'),
            (('A', '6'), ('E', '05'), ('N', '165'), ('D', '31BIS'), ('M', '6202BIS'), ('T', '20'), ('D', '938TER'), ('S', '1')),
        )
        self.assertEqual(frrouterefs.normalize('D 31 a'), 'D31A')
        self.assertEqual(frrouterefs.normalize('D 938 terrier'), '')
        self.assertEqual(frrouterefs.normalize('D 3 bis 3'), '')
        self.assertEqual(frrouterefs.labels(['A 6 E05', 'S 5 S 19', 'D 31 a']), ('A 6', 'E 05', 'S 5', 'S 19', 'D 31A'))
        self.assertEqual(frrouterefs.labels('A 6 / Centre-ville', strict=True), ())
        self.assertEqual(frrouterefs.labels('S 1234; S 5TER', strict=True), ())

    def test_mapped_vannes_exit_keeps_the_bis_cartouche(self):
        # OSM way 5216768 on the N165 approach to Vannes.
        label = exitsigns.labels({}, {'destination': 'Vannes - Est;Vannes - Le Port;Séné',
                                     'destination:ref': 'D 779 bis'})
        plan = frhighwaysigns.compose(label, lanes=2, exit=True, roadside=True)
        self.assertEqual(plan['panels'][0]['route_ref'], 'D779BIS')
        self.assertEqual(plan['routes'], [])

    def test_mapped_municipal_reference_has_a_white_cartouche_with_black_letters(self):
        # OSM destination-sign relation 15960026 explicitly names C 32 bis.
        panel = {'turn': 'right', 'names': ['La Bretagne'], 'ref': 'C 32 bis', 'source': 'relation'}
        ref = frroadmesh.local_layout([panel])[1]
        self.assertEqual(ref, 'C 32BIS')
        self.assertEqual(frrouterefs.normalize(panel['ref']), 'C32BIS')
        self.assertEqual(frrouterefs.normalize('VC 32 bis'), '')
        self.assertEqual(frrouterefs.normalize('RF 32'), '')
        mesh = signmesh.Mesh()
        self.assertGreater(frroadmesh.cartouche(mesh, ref, 2.), 0.)
        self.assertIn(signmesh.WHITE, mesh.tm)
        self.assertIn(signmesh.print_ink(signmesh.GLYPH), mesh.tm)
        self.assertNotIn(signmesh.print_ink(signmesh.GLYPH_WHITE), mesh.tm)

    def test_metropolitan_and_departmental_suffixes_keep_their_cartouche_colours(self):
        # The OSM route on way 59743362 uses a nonbreaking space.
        mesh = signmesh.Mesh()
        self.assertGreater(frroadmesh.cartouche(mesh, 'M\xa06202bis', 2.), 0.)
        self.assertIn(signmesh.CYAN_ROUTE, mesh.tm)
        mesh = signmesh.Mesh()
        frhighwaysigns.route_cartouches(mesh, [['M6202BIS']], 3.)
        self.assertIn(signmesh.CYAN_ROUTE, mesh.tm)
        legend = frlocaldirections._network_legend('secondary', 'D 938 ter;D 938')
        self.assertEqual(legend[1], 'D 938TER')
        panels = [{'turn': 'right', 'names': ['Saint-Léonard'], 'ref': 'D 779 bis', 'source': 'road'}]
        self.assertEqual(frroadmesh.local_layout(panels)[1], 'D 779BIS')

    def test_direction_families_draw_all_ordinary_and_substitution_cartouches(self):
        refs = ('A 6', 'C 2', 'D 31BIS', 'E 05', 'M 6', 'N 84', 'S 5', 'T 20')
        panel = {'turn': 'right', 'names': ['Nantua'], 'routes': refs, 'source': 'relation'}
        for draw in (
            lambda mesh: frroadmesh.local_direction(mesh, (0., 0., 0.), (0., 1.), frroadmesh.local_layout([panel])),
            lambda mesh: frroadmesh.rural_advance(mesh, (0., 0., 0.), (0., 1.), frroadmesh.rural_advance_layout([panel])),
            lambda mesh: frroadmesh.direction(mesh, (0., 0., 0.), (0., 1.), ['Nantua'], route=refs),
            lambda mesh: frroadmesh.guide_panel(mesh, panel, 4., 2.5, 6.),
        ):
            with self.subTest(draw=draw):
                mesh = signmesh.Mesh()
                draw(mesh)
                self.assertTrue({signmesh.RED, signmesh.WHITE, signmesh.YELLOW, signmesh.GREEN, signmesh.CYAN_ROUTE,
                                 signmesh.BLACK} <= set(mesh.tm))
                self.assertIn(mesh.materials.index('bne_fr_highway_glyph_yellow'), mesh.tm)


if __name__ == '__main__':
    unittest.main()

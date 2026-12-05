"""Photo-based A40 fixtures keep their evidence and fit their sign faces."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import fra40clearance
import frroaddecor
import frroadmesh
import frscenery
import frscenery_signs
import geodesy
import signmesh


class ReviewedA40DecorTest(unittest.TestCase):
    def test_dinoplagne_catalogue_and_original_art(self):
        frame = geodesy.EnuFrame(46.1275566, 5.5604350)
        sites = frscenery.records(frame, (-120., -80., 120., 80.))
        site, = [x for x in sites if x['id'] == 'a40-d31-dinoplagne-eastbound']
        self.assertIn(156266182, site['road_ids'])
        self.assertGreater(site['travel'][0], .9)
        self.assertTrue(any('Approximate' in s['feature'] for s in site['source']))
        mesh = signmesh.Mesh()
        plan = frscenery_signs.size('tourist', 'Dinoplagne', detail='dinoplagne')
        self.assertGreater(plan[1], plan[0])
        with patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as text:
            self.assertTrue(frscenery_signs.draw(mesh, 'tourist', (0., 0., 0.), (0., 1.),
                                                 legend='Dinoplagne', detail='dinoplagne'))
        self.assertEqual([call.args[1] for call in text.call_args_list], ['Dinoplagne', 'empreintes'])
        palette = {mesh.materials[i] for i in mesh.tm}
        self.assertTrue({frscenery_signs.CREAM, frscenery_signs.OCHRE,
                         frscenery_signs.BROWN, 'bne_fr_sign_ink_black'} <= palette)
        printed = np.asarray([p for p in mesh.p if p[1] < frroadmesh.BOARD_FACE_Y])
        self.assertTrue(np.isfinite(printed).all())
        self.assertLess(np.max(abs(printed[:, 0])), plan[0]/2)
        self.assertGreaterEqual(printed[:, 2].min(), frscenery_signs.GROUND_CLEARANCE['tourist'])
        self.assertLess(printed[:, 2].max(), frscenery_signs.GROUND_CLEARANCE['tourist'] + plan[1])

    def test_height_limit_is_mapped_and_the_warning_bar_is_at_4_4_metres(self):
        rows = json.loads(frroaddecor.DATA.read_text(encoding='utf-8'))['gantries']
        source, = [x for x in rows if x.get('osm_nodes') == [2142093983]]
        self.assertEqual(source['clearance_m'], 4.4)
        self.assertEqual(source['point'], [5.5630846, 46.1273322])
        self.assertEqual(source['support'], 'box')
        self.assertIn(156266182, source['ways'])
        gantry = dict(centre=(0., 0., 150.), bottom=156., poles=(-7., 7.), bases=(150., 150.),
                      road_width=12., lane_positions=(-2.15, 1.40), clearance_m=source['clearance_m'])
        mesh = signmesh.Mesh()
        mesh.transform(gantry['centre'], (0., 1.))
        with patch.object(frroadmesh, 'lettering', wraps=frroadmesh.lettering) as text:
            fra40clearance.draw(mesh, gantry)
        self.assertEqual([call.args[1] for call in text.call_args_list], ['4,4 m', '4,4 m'])
        self.assertEqual(tuple(call.kwargs['x'] for call in text.call_args_list), gantry['lane_positions'])
        points = np.asarray(mesh.p)
        warning_bar = points[np.isclose(points[:, 2], 154.4)]
        self.assertGreater(np.ptp(warning_bar[:, 0]), 9.)
        faces = points[np.asarray(mesh.t)]
        red = faces[np.asarray(mesh.tm) == signmesh.print_ink(signmesh.RED)]
        white = faces[np.asarray(mesh.tm) == signmesh.print_ink(signmesh.WHITE)]
        broad_warning = red[(red[:, :, 2].mean(axis=1) > 155.2)]
        self.assertGreater(np.ptp(broad_warning[:, :, 0]), 12.)
        for colour in (red, white):
            painted_bar = colour[np.isclose(colour[:, :, 1], -.137).all(axis=1)]
            self.assertGreater(len(painted_bar), 12)
        self.assertGreater(points[:, 2].max(), 156.)
        self.assertLess(points[:, 2].min(), 150.)


if __name__ == '__main__':
    unittest.main()

"""Delivered French road ribbons and non-colliding channel posts."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
import franceroads as fr  # noqa: E402
import frgore  # noqa: E402
import frmedians  # noqa: E402
import roads  # noqa: E402


class MotorwayPaintTest(unittest.TestCase):
    def setUp(self):
        opt = patch.object(fr, 'ON', True)
        opt.start()
        self.addCleanup(opt.stop)
        self.line = np.array([[0., 0., 0.], [160., 0., 0.]])
        self.base = roads.Spec(8.3, 'paved', False, 'motorway', True, dir=1, link=True, lanes=1, france=True)

    def fork(self, sign=1):
        spec = self.base._replace(dir=sign)
        return [('stem', spec, self.line - [160., 0., 0.], 1.),
                ('straight', spec, self.line, 1.),
                ('ramp', spec, self.line - [[0., 0., 0.], [0., 24., 0.]], 1.)]

    def posts(self, rows, box=(-10., -40., 170., 40.), **kw):
        sites = []
        chunks = list(roads._french_gore_chunks(rows, box, lambda *_: None, post_sites=sites))
        if sites:
            self.assertTrue(any(c['w'] == .5 for c in chunks))
        return frgore.flexible_rows(sites, rows, box, lambda *p: 'FR', lambda x,y: .012*x, **kw)

    def test_confirmed_hatches_have_flexible_guides_instead_of_rigid_divider(self):
        for direction, expected in ((1, 'fr_j12'), (-1, 'fr_j11')):
            rows = self.fork(direction)
            posts = self.posts(rows)
            self.assertGreaterEqual(len(posts), 2)
            self.assertEqual([p[0] for p in posts], [expected]*len(posts))
            for _, x, y, z, *_ in posts:
                self.assertAlmostEqual(y, -2.9, places=2)  # 0.5 beyond 2.4 m paint
                self.assertAlmostEqual(z, .012*x)
            left = self.posts(rows, (-10., -40., 49., 40.))
            right = self.posts(rows, (49., -40., 170., 40.))
            self.assertEqual(left + right, posts)
            self.assertFalse(self.posts(rows, candidate_clear=lambda _: False))
            self.assertFalse(self.posts(rows[1:]))
            cross = ('road', self.base._replace(link=False, cls='residential'),
                     np.array([[0., -3., 0.], [160., -3., 0.]]), 1.)
            self.assertFalse(self.posts(rows + [cross]))

    def test_flexible_mesh_height_diameter_bands_and_no_collision(self):
        folder = ROOT / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/europe_road_details'
        materials = json.loads((folder / 'main.materials.json').read_text())
        self.assertGreater(materials['bne_eur_white']['Stages'][0]['retroreflectivity'], 0.)
        assets = (ROOT / 'mod/beamng_earth/lua/ge/extensions/beamngEarth/europeRoadAssets.lua').read_text()
        for group, body in [('fr_j11','bne_fr_j11_white'),('fr_j12','bne_fr_j14_green')]:
            self.assertIn(body, materials)
            self.assertTrue(next(line for line in assets.splitlines() if group + ' =' in line).endswith('true },'))
            root = ET.parse(folder / ('bne_' + group + '.dae'))
            self.assertFalse(any('collision' in n.get('id', '').lower() for n in root.iter()))
            meshes = root.findall('.//{*}mesh')
            self.assertEqual(len(meshes), 2)
            for mesh in meshes:
                points = np.fromstring(mesh.find('{*}source/{*}float_array').text, sep=' ').reshape(-1,3)
                self.assertAlmostEqual(np.ptp(points[:,0]), .16)
                self.assertAlmostEqual(points[:,2].max(), .75)
                triangle = next(t for t in mesh.findall('{*}triangles') if t.get('material') == 'bne_eur_white-mat')
                ix = np.fromstring(triangle.find('{*}p').text, sep=' ', dtype=int)
                np.testing.assert_allclose(np.unique(points[ix,2]), [.40,.50,.58,.68])

    def test_protected_link_continuous_edges_both_sides_of_the_barrier(self):
        base = self.base._replace(oneway=False, dir=0, width=13.1, lanes=2)
        self.assertFalse(frmedians.protected_link(base))
        spec = frmedians.ProtectedSpec(*base)
        for paint in [fr.paint(spec, self.line), roads.extras(spec,self.line,1.,country='FR')]:
            lines = [(w,p) for look,w,p in paint if look['m']==fr.PAINT_MATERIAL]
            self.assertEqual(len(lines),4)
            self.assertTrue(all(abs(w-.225)<1e-6 for w,_ in lines))
            np.testing.assert_allclose(sorted(float(p[0,1]) for _,p in lines),[-6.3,-.65,.65,6.3])
            self.assertTrue(all(p[-1,0]-p[0,0]==160. for _,p in lines))

    def test_three_lane_reserve_follows_evidence_and_preserves_direction(self):
        spec = self.base._replace(oneway=False, dir=0, width=13.1, lanes=3)
        for variant, sign in ((frmedians.ProtectedSpec, -1), (frmedians.ForwardPair, 1)):
            road = variant(*spec)
            lines = fr.paint(road, self.line)
            centre = frmedians.divider_offset(road)
            self.assertGreater(sign*centre, 0.)
            marks = [p[0,1] for k, _, p in lines if k['kind'] == 'centre']
            np.testing.assert_allclose(marks, [centre+.65, centre-.65])
            dash = next(p for k, _, p in lines if k['kind'] == 'lane')
            self.assertLess(sign*dash[0,1], 0.)
            np.testing.assert_allclose(dash[:,0], [0.,3.])

    def test_lane_drop_vs_merge_and_signed_split(self):
        spec = self.base._replace(link=False, width=14., lanes=3)
        points = np.array([[0.,0.,0.],[60.,0.,0.],[100.,0.,0.]])
        for missing, gap in (([0.,0.,2.],1.33), ([2.,0.,0.],10.)):
            lines = fr.paint(spec, points, lane_growth=(-1, 1, np.array(missing)))
            dashes = [p for k,w,p in lines if k['kind']=='lane' and abs(w-.15)<1e-5]
            self.assertAlmostEqual(dashes[1][0,0]-dashes[0][-1,0],gap)
        signed = fr.paint(self.base, points, signed_approach=(.4, {'lanes':'2'}))
        divider = [(k,w,p) for k,w,p in signed if k['kind']=='lane']
        self.assertTrue(all(abs(w-.375)<1e-6 for _,w,_ in divider))
        self.assertTrue(divider[0][0]['dash'])
        last = divider[-1]
        self.assertFalse(last[0].get('dash'))
        np.testing.assert_allclose(last[2][[0,-1],0], [73.,100.])
        self.assertLessEqual(divider[-2][2][-1,0], 73.)

    def test_short_shoulder_solid_outer_edge(self):
        small = self.base._replace(lanes=2)
        edges = [p for k,_,p in fr.paint(small,self.line) if k['kind']=='edge']
        self.assertEqual(len(edges),2)
        for p in edges:
            np.testing.assert_allclose(p[:,0],[0.,160.])

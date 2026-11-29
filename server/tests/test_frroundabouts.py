"""French B21-1 signs are placed on real approach-facing island space."""
from collections import Counter
import math
import unittest

import numpy as np

import frroundabouts
import islands
import roads
import roundabouts
import signmesh
import signplacement


class FrenchRoundaboutSignTests(unittest.TestCase):
    def setUp(self):
        spec = roads.Spec(6., 'paved', True, 'secondary', True, dir=1)
        self.roads = []
        for i in range(4):
            angle = np.linspace(i * math.pi / 2, (i + 1) * math.pi / 2, 12)
            line = np.c_[16. * np.cos(angle), 16. * np.sin(angle), np.zeros_like(angle)]
            self.roads.append((f'ring{i}', spec, line, 0.))
        for name, start, end, oneway in (
            ('east', (16, 0, 0), (32, 0, 0), False),
            ('north-out', (0, 16, 0), (0, 32, 0), True),
            ('west-in', (-32, 0, 0), (-16, 0, 0), True),
            ('south-in', (0, -32, 0), (0, -16, 0), True),
        ):
            self.roads.append((name, spec._replace(oneway=oneway, dir=int(oneway)), np.array([start, end], float), 0.))
        self.found = islands.find(self.roads)
        self.entries = roundabouts.entry_arms(self.roads, [], 'FR')
        self.box = (-40., -40., 40., 40.)

    def test_only_incoming_approaches_and_only_inside_the_planter(self):
        self.assertEqual({e[0] for e in self.entries}, {'east', 'west-in', 'south-in'})
        placed = frroundabouts.placements(self.entries, self.found, self.roads, self.box)
        self.assertEqual(len(placed), 3)
        (east, east_facing), (south, south_facing), (west, west_facing) = placed
        self.assertGreater(east[0], 0.)
        self.assertLess(east_facing[0], -.95)
        self.assertLess(east_facing[1], 0.)  # physical inbound lane on the two-way road
        self.assertLess(south[1], 0.)
        np.testing.assert_allclose(south_facing, (0., 1.), atol=1e-12)
        self.assertLess(west[0], 0.)
        np.testing.assert_allclose(west_facing, (1., 0.), atol=1e-12)
        ring = self.found[0]['ring'][:, :2]
        apron = roundabouts.apron_width(roundabouts.inner_radius(ring))
        for point, travel in placed:
            for edge in signplacement.span(point, travel, frroundabouts.WIDTH):
                self.assertTrue(signplacement.inside(edge, ring))
                self.assertGreater(signplacement.distance(edge, ring), apron + roundabouts.PLANT_BAND_M)
        west_half = frroundabouts.placements(self.entries[::-1], self.found, self.roads, (-40., -40., 0., 40.))
        east_half = frroundabouts.placements(self.entries[::-1], self.found, self.roads, (0., -40., 40., 40.))
        np.testing.assert_allclose(west_half, [(west, west_facing)])
        np.testing.assert_allclose(east_half, [(east, east_facing), (south, south_facing)])

    def test_existing_signs_pavement_and_sightlines(self):
        east = [e for e in self.entries if e[0] == 'east']
        point, _ = frroundabouts.placements(east, self.found, self.roads, self.box)[0]
        placed = frroundabouts.placements([*east, *east], self.found, self.roads, self.box)
        self.assertEqual(len(placed), 1)
        replaced = frroundabouts.placements(east, self.found, self.roads, self.box, occupied=[point])
        for q, _ in replaced:
            self.assertGreaterEqual(np.linalg.norm(q - point), frroundabouts.MIN_SEPARATION_M)
        pavement = [[-10., -15.], [20., -15.], [20., 15.], [-10., 15.]]
        self.assertFalse(frroundabouts.placements(east, self.found, self.roads, self.box, pavement_rings=[pavement]))
        facade = [[17., -12.], [18., -12.], [18., 12.], [17., 12.]]
        obstacles = signplacement.Context([facade])
        self.assertFalse(frroundabouts.placements(east, self.found, self.roads, self.box, obstacles=obstacles))

    def test_internal_vertices_on_a_single_closed_ring(self):
        spec = self.roads[0][1]
        circle = np.concatenate([line[:-1] for _, _, line, _ in self.roads[:4]] + [self.roads[0][2][:1]])
        elevated = ('overpass', spec, np.array([[0., 32., 4.], [0., 16., 4.]]), 0.)
        roads_on_ring = [('ring', spec, circle, 0.), *self.roads[4:], elevated]
        found = islands.find(roads_on_ring)
        entries = roundabouts.entry_arms(roads_on_ring, [], 'FR')
        self.assertTrue(all(e[0] == 'east' for e in entries))
        arrows = frroundabouts.placements(entries, found, roads_on_ring, self.box)
        self.assertEqual(len(arrows), 3)
        self.assertFalse(any(point[1] > 5. for point, _ in arrows))
        clockwise = [('ring', spec._replace(dir=-1), circle, 0.), *self.roads[4:]]
        self.assertFalse(frroundabouts.placements(entries, found, clockwise, self.box))

    def test_blue_and_white_form_one_nonoverlapping_disc_face(self):
        mesh = signmesh.Mesh()
        mesh.roundabout_arrow((0, 0, 0), (0, 1))
        vertices = np.asarray(mesh.p)[np.asarray(mesh.t)]
        materials = np.asarray(mesh.tm)
        front = vertices[np.isin(materials, (signmesh.BLUE, signmesh.WHITE))]
        arrow = vertices[materials == signmesh.WHITE]
        self.assertTrue(np.all(front[:, :, 1] == -.023))
        self.assertFalse(np.any(np.all(vertices[materials == signmesh.METAL, :, 1] == -.023, axis=1)))
        normal = np.cross(front[:, 1] - front[:, 0], front[:, 2] - front[:, 0])
        self.assertTrue(np.all(normal[:, 1] < 0.))
        expected_area = 36 * (signmesh.ROUNDABOUT_ARROW_DIAMETER / 2) ** 2 * math.sin(math.tau / 36) / 2
        self.assertAlmostEqual(-normal[:, 1].sum() / 2, expected_area, places=12)
        edges = Counter(tuple(sorted((tuple(a), tuple(b)))) for triangle in front
                        for a, b in zip(triangle, np.roll(triangle, -1, axis=0)))
        self.assertEqual(sum(count == 1 for count in edges.values()), 36)
        self.assertLessEqual(max(edges.values()), 2)
        tip = arrow[arrow[:, :, 0] == .240]
        self.assertGreater(len(tip), 0)
        np.testing.assert_allclose(tip[:, 2], 1.30)

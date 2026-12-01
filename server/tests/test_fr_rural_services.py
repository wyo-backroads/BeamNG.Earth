"""Campsite and SIL signs require named destinations, connected turns and a clear verge."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import frruralservices as rural
import geodesy
import mapdata
import mapgeom
import signmesh as sm
import signplacement


FRAME = geodesy.EnuFrame(47., 2.)
BOX = (-120., -90., 120., 100.)


def road(fid, points, cls='secondary', dir=0):
    spec = SimpleNamespace(cls=cls, kind='paved', oneway=bool(dir), dir=dir, link=False, width=7.)
    return fid, spec, np.c_[np.asarray(points), np.zeros(len(points))], 2.


def points(xy):
    lat, lon, _ = FRAME.enu_to_geodetic(*np.asarray(xy).T, 0.)
    return np.c_[lon, lat]


def features(*records):
    f = mapgeom.build('places', np.array([r[0] for r in records]),
                      [(mapgeom.POINT, [[points([r[1]])]]) for r in records])
    for idx, attr in enumerate(('name', 'basic_category', 'tags', 'operating_status'), 2):
        f.attrs[attr] = np.array([r[idx] for r in records])
    return f


def graph(direction=0):
    return [road('through', [(-160., 0.), (0., 0.), (160., 0.)]),
            road('track', [(0., 0.), (0., 46.), (0., 78.)], cls='service', dir=direction)]


class RuralServicesTest(unittest.TestCase):
    def test_campsite_icons_and_closed_destinations_require_explicit_evidence(self):
        f = features(('generic', (0., 78.), 'Camping du Parc', 'campground', '{}', 'operational'),
                     ('both', (0., 78.), 'Camping Le Verger', 'campground',
                      '{"tourism":"camp_site","caravans":"yes","tents":"yes"}', ''),
                     ('closed', (0., 78.), 'Ancien musée', 'museum', '{}', 'permanently_closed'),
                     ('unrelated', (0., 78.), 'Vue', 'viewpoint', '{}', ''),
                     ('tent', (0., 78.), 'Camping sans caravanes', 'campground',
                      '{"tourism":"caravan_site","caravans":"no","tents":"yes"}', ''))
        self.assertEqual(rural.place_candidates(f), [(0, 'Camping du Parc', 'campground', ''),
                                                     (1, 'Camping Le Verger', 'camp_site', 'CE4c'),
                                                     (4, 'Camping sans caravanes', 'caravan_site', 'CE4a')])

    def test_connected_camp_and_named_activity_stack_on_both_approaches(self):
        f = features(('camp', (0., 78.), 'Camping du Parc', 'campground',
                      '{"tourism":"camp_site","caravans":"yes","tents":"yes"}', ''),
                     ('camp-duplicate', (1., 76.), 'Camping du Parc', 'campground', '{}', ''),
                     ('adventure', (1., 76.), 'Aventure en Forêt', 'adventure_park', '{}', ''),
                     ('restaurant', (1., 79.), 'Auberge du Pont', 'restaurant', '{}', ''))
        with patch('euguardrails.enabled', return_value=True):
            f = mapdata.slim_places(f)
        self.assertEqual(f.attrs, {})
        self.assertEqual({r[2] for r in f._fr_rural_services}, {'camp_site', 'campground', 'adventure_park', 'restaurant'})
        mesh = sm.Mesh()
        self.assertTrue(rural.needs_sources(graph(), BOX))
        result = rural.add(FRAME, graph(), BOX, mesh, country_at=lambda *_: 'FR', places=(f,))
        self.assertEqual(len(result), 2)
        self.assertEqual({r['camp_code'] for r in result}, {'CE4c'})
        self.assertEqual({tuple(x['turn'] for x in r['destinations']) for r in result},
                         {('left', 'left', 'left'), ('right', 'right', 'right')})
        for sign in result:
            self.assertEqual([x['name'] for x in sign['destinations']],
                             ['Camping du Parc', 'Auberge du Pont', 'Aventure en Forêt'])
            self.assertGreater(abs(sign['pos'][1]), 3.5)
        self.assertTrue({'bne_fr_local_service_blue', 'bne_fr_local_service_mauve', 'bne_fr_local_service_sage'}
                        <= set(mesh.materials))
        self.assertIn(sm.BLUE, mesh.tm)
        self.assertIn(sm.print_ink(sm.BLACK), mesh.tm)

    def test_incorrect_direction_disconnection_and_blocked_shoulder_stay_empty(self):
        f = features(('camp', (0., 78.), 'Camping du Parc', 'campground', '{}', ''))
        lost = features(('far', (39., 79.), 'Autre camping', 'campground', '{}', ''))
        self.assertFalse(rural.needs_sources(graph()[:1], BOX))
        for roads, sites in [(graph(-1), f), (graph(), lost), (graph()[:1], f)]:
            self.assertEqual(rural.add(FRAME, roads, BOX, sm.Mesh(), country_at=lambda *_: 'FR', places=(sites,)), [])
        walls = signplacement.Context([[(x, y) for x, y in ((-110., -35.), (110., -35.), (110., -4.), (-110., -4.))],
                                       [(x, y) for x, y in ((-110., 4.), (110., 4.), (110., 35.), (-110., 35.))]])
        self.assertFalse(rural.add(FRAME, graph(), BOX, sm.Mesh(), country_at=lambda *_: 'FR', places=(f,), obstacles=walls))
        self.assertFalse(rural.add(FRAME, graph(), BOX, sm.Mesh(), country_at=lambda *_: 'BE', places=(f,)))

    def test_reviewed_route_requires_exact_mapped_mainline_and_outlet(self):
        jid = (-6e-6+FRAME.lon0, FRAME.lat0)
        toward = (jid[0], jid[1]+.0006)
        place = ('reviewed', 'Camping Le Verger', 'CE4c', jid, 501, 503, toward)
        with patch.object(rural, 'REVIEWED', (place,)):
            roads = graph()
            track = road('track', roads[1][2][:, :2], cls='unclassified')
            roads[1] = track
            proper = rural.add(FRAME, roads, BOX, sm.Mesh(), country_at=lambda *_: 'FR',
                               way_ids={'through': 501, 'track': 503})
            wrong = rural.add(FRAME, roads, BOX, sm.Mesh(), country_at=lambda *_: 'FR',
                              way_ids={'through': 502, 'track': 503})
        self.assertEqual([r['camp_code'] for r in proper], ['CE4c', 'CE4c'])
        self.assertFalse(wrong)

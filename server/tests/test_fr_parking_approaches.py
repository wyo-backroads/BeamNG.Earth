"""Directed lot access, legal scope and physical placement of French panels."""
import unittest
from unittest.mock import patch

import numpy as np

import build_fr_parking_approaches as build
import frpanelmesh
import frpanels
import frparkingevents as planner
import frregulatorysigns
import geodesy
import roads
import signmesh
import signplacement


FRAME = geodesy.EnuFrame(47., 2.)
BOX = (-200., -180., 200., 180.)
SPEC = roads.Spec(4., 'paved', False, 'service', oneway=True, dir=1)
LINE = np.array([[0., -75., 0.], [0., 150., 0.]])


def _way(wid, nodes, **tags):
    coords = {1: (0, -25), 2: (0, 0), 3: (0, 100), 4: (80, 100), 5: (80, 78),
              6: (74, 90), 7: (86, 90), 8: (86, 71), 9: (74, 71), 10: (0, 100),
              11: (22, 100), 12: (7, 100)}
    x, y = np.array([coords[n] for n in nodes], float).T
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, 0.)
    return dict(type='way', id=wid, nodes=nodes, tags=tags,
                geometry=[dict(lat=a, lon=b) for a, b in zip(lat, lon)])


def approach():
    return [_way(100, [1, 2], highway='service', oneway='yes'),
            _way(200, [2, 3], highway='service', oneway='yes', foot='no'),
            _way(300, [3, 4], highway='service', oneway='yes'),
            _way(400, [4, 5], highway='service', service='parking_aisle', oneway='yes'),
            _way(500, [6, 7, 8, 9, 6], amenity='parking', access='visitors')]


def plans(rows, line=LINE, spec=SPEC, **kw):
    paths = [('test', spec, line, 2.)]
    with patch.object(planner, '_index', return_value={200: rows}), \
            patch.object(frregulatorysigns, 'nearby', return_value=()):
        return planner.plans(FRAME, paths, BOX, way_ids={'test': 200}, **kw)


class TestParkingApproaches(unittest.TestCase):
    def test_access_on_directed_path_not_chord(self):
        rows = approach()
        # An inward one-way aisle ending at a bend cannot be entered.
        rows.append(_way(600, [11, 3], highway='service', service='parking_aisle', oneway='yes'))
        route, = build.records(rows)
        self.assertAlmostEqual(route[5]/100., 179., delta=1.)
        self.assertEqual(route[6:], [True, 500, 400, [200, 300]])
        self.assertEqual([route], list(build.records(rows[::-1])))

    def test_no_shortcuts_or_private_lots(self):
        for i, tags in ((3, {'oneway': '-1'}), (4, {'access': 'private'}), (4, {'fee': 'yes'}),
                        (2, {'motorcar': 'no'}), (2, {'bridge': 'yes'}), (4, {'parking': 'street_side'})):
            rows = approach()
            rows[i]['tags'].update(tags)
            self.assertFalse(list(build.records(rows)), tags)
        # Identical coordinates but different node IDs do not connect.
        rows = approach()
        rows[2] = _way(300, [10, 4], highway='service', oneway='yes')
        self.assertFalse(any(r[6] or r[4] == 200 for r in build.records(rows)))
        rows = approach()
        rows.append(_way(600, [3, 12], highway='service', oneway='yes'))
        self.assertFalse(any(r[6] or r[4] == 200 for r in build.records(rows)))

    def test_only_unqualified_pedestrian_transition(self):
        for tags in ({'foot': 'yes'}, {'foot': ''}, {'foot:conditional': 'yes @ (Su)'},
                     {'foot:forward': 'yes'}):
            rows = approach()
            rows[1]['tags'].update(tags)
            r, = build.records(rows)
            self.assertFalse(r[6])
            self.assertEqual(r[5], 15000)
            event, = plans([r])
            self.assertIsNone(event.lower)
        rows = approach()
        rows[0]['tags']['foot'] = 'no'
        self.assertFalse(next(build.records(rows))[6])

    def test_standalone_transition_does_not_require_a_lot(self):
        rows = approach()[:2]
        rows.append(_way(901, [11, 2], highway='footway', footway='crossing'))
        bans = []
        self.assertFalse(list(build.records(rows, bans)))
        ban, = bans
        entry = [*ban, 0, True, None, None, ()]
        event, = plans([entry])
        self.assertEqual(event.code, 'B9A')
        self.assertFalse(event.lower or event.plate or event.shift)
        self.assertFalse(plans([entry], LINE[::-1]))
        self.assertFalse(plans([entry], records=[dict(code='B9A', pos=(3., 0., 0.))]))
        for tags in ({'access': 'private'}, {'foot:conditional': 'yes @ (Sa-Su)'}, {'sidewalk': 'both'},
                     {'foot': 'yes'}, {'sidewalk': 'no', 'foot': ''}):
            changed = approach()[:2]+[rows[-1]]
            changed[1]['tags'].update(tags)
            bans = []
            list(build.records(changed, bans))
            self.assertEqual(bans, [])
        # A split within an existing ban and a road without an
        # established public entrance are not new pedestrian gates.
        bans = []
        list(build.records(rows[:2], bans))
        self.assertFalse(bans)
        rows[0]['tags']['foot'] = 'no'
        bans = []
        list(build.records(rows, bans))
        self.assertFalse(bans)

    def test_stack_direction_and_reversal(self):
        rows = list(build.records(approach()))
        a, = plans(rows)
        b, = plans(rows, LINE[::-1], SPEC._replace(dir=-1))
        self.assertFalse(plans(rows, LINE[::-1]))
        self.assertFalse(plans(rows, LINE+[10., 0., 0.]))
        self.assertFalse(plans(rows, spec=SPEC._replace(link=True)))
        self.assertEqual(a.key, b.key)
        self.assertAlmostEqual(a.station, b.station)
        self.assertEqual(a.shift, 0.)
        self.assertEqual([r[0] for r in frpanelmesh.layout(a)[2]], ['C1A', 'M1', 'B9A'])
        self.assertEqual(a.side, 1)

    def test_two_way_verges_and_same_entrance(self):
        row, = build.records(approach())
        row[6] = False
        other = row.copy()
        other[1] += 3700
        other[3] = other[1]-720
        spec = SPEC._replace(oneway=False, dir=0)
        events = plans([other, row], spec=spec)
        self.assertEqual(len({e.key for e in events}), 2)
        records = frpanels.place(events, [('test', spec, LINE, 2.)], BOX, signmesh.Mesh(),
                                 country_at=lambda *p: 'FR')
        self.assertEqual(len(records), 2)
        self.assertEqual({r['into'][1] for r in records}, {1., -1.})
        for record in records:
            self.assertGreater(record['pos'][0] * record['into'][1], 2.)

    def test_shared_support_owner_foreign_and_blocked_verge(self):
        event, = plans(list(build.records(approach())))
        paths = [('test', SPEC, LINE, 2.)]
        def place(box, country='FR', **kw):
            mesh = signmesh.Mesh()
            result = frpanels.place([event, event], paths, box, mesh, country_at=lambda *p: country, **kw)
            return result, mesh
        row, mesh = place(BOX)
        self.assertEqual(len(row), 1)
        self.assertEqual(row[0]['codes'], ['C1A', 'B9A'])
        self.assertEqual(row[0]['plate'], ['M1', '180 m'])
        self.assertGreater(row[0]['pos'][0], SPEC.width/2.)
        self.assertAlmostEqual(np.min(np.asarray(mesh.p)[:, 2]), -.13)
        self.assertFalse(place(BOX, 'BE')[0])
        self.assertFalse(place(BOX, records=row)[0])
        ring = np.array([(2., -25.), (8., -25.), (8., 25.), (2., 25.)])
        self.assertFalse(place(BOX, obstacles=signplacement.Context([ring]))[0])
        boxes = [(-120., -120., 3., 120.), (3., -120., 120., 120.)]
        for order in (boxes, boxes[::-1]):
            self.assertEqual([r for box in order for r in place(box)[0]], row)

    def test_existing_mapped_and_entrance_signs(self):
        rows = list(build.records(approach()))
        for code in ('C1A', 'C1B', 'C1C'):
            self.assertFalse(plans(rows, records=[dict(code=code, pos=(3., 0., 0.))]))
        self.assertFalse(plans(rows, records=[dict(kind='parking_entrance', pos=(3., 0., 0.))]))
        site = frregulatorysigns.Site('a', (3., 0.), (frregulatorysigns.Face('C1A'),))
        self.assertFalse(plans(rows, mapped_sites=[site]))
        faces = frregulatorysigns._faces('FR:C1a,M1[200 m],B9a')
        self.assertEqual([f.code for f in faces], ['C1A', 'B9A'])
        self.assertEqual(faces[0].plate, ('M1', '200 m'))
        self.assertIsNone(faces[1].plate)

    def test_catalogue_changes_profile(self):
        current = frpanels.version()
        with patch.object(planner, 'version', return_value='another-snapshot'):
            self.assertNotEqual(current, frpanels.version())

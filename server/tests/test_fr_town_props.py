"""Outdoor seating uses verified map evidence and the existing POI pipeline."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import struct
import threading

import frtownprops
import mapcells
import mapdata
import mapfixtures
import mapgeom
import overture
import picnic
import picnicsource
import revisit
import signplacement
from test_areaprops import BOX, FRAME, FakeMD, feats, flat, rect
from test_cip_world import ETagTransport

import numpy as np


class FrenchTerracesTest(TestCase):
    def test_explicit_osm_seating_works_on_rural_streets_and_respects_clearance(self):
        terrace = feats('infrastructure', [
            ('terrace', mapgeom.POINT, [[[24., 7.]]], 'outdoor_seating', {'leisure': 'outdoor_seating'}),
            ('bare-cafe', mapgeom.POINT, [[[44., 7.]]], 'cafe', {}),
        ])
        md = FakeMD()
        md.picnic_osm = SimpleNamespace(terrace_cells=lambda keys: [terrace])
        spec = SimpleNamespace(width=8., kind='paved', cls='secondary', urban=False)
        road = [('street', spec, np.array([[-100., 0., 0.], [100., 0., 0.]]), None)]
        (model,) = frtownprops.rows(FRAME, BOX, md, flat, road)
        self.assertEqual(model[0:3], ['fr_cafe_set', 24., 7.])
        obstacle = signplacement.Context([rect(15., 5., 33., 10.)])
        self.assertEqual(frtownprops.rows(FRAME, BOX, md, flat, road, obstacle), [])

    def test_duplicate_provider_centres_do_not_create_extra_terraces(self):
        infra = feats('infrastructure', [
            ('cafe', mapgeom.POINT, [[[24., 7.]]], 'cafe', {'outdoor_seating': 'yes'}),
        ])
        osm = feats('infrastructure', [
            ('osm-duplicate', mapgeom.POINT, [[[25., 7.]]], 'outdoor_seating', {}),
        ])
        md = FakeMD(infrastructure=infra)
        md.picnic_osm = SimpleNamespace(terrace_cells=lambda keys: [osm])
        spec = SimpleNamespace(width=8., kind='paved', cls='secondary', urban=True)
        road = [('street', spec, np.array([[-100., 0., 0.], [100., 0., 0.]]), None)]
        (model,) = frtownprops.rows(FRAME, BOX, md, flat, road)
        self.assertEqual(model[0:3], ['fr_cafe_set', 24., 7.])

    def test_mapped_forecourt_terrace_keeps_its_source_position(self):
        terrace = feats('infrastructure', [
            ('terrace', mapgeom.POINT, [[[24., 62.]]], 'outdoor_seating', {'leisure': 'outdoor_seating'}),
        ])
        md = FakeMD()
        md.picnic_osm = SimpleNamespace(terrace_cells=lambda keys: [terrace])
        spec = SimpleNamespace(width=8., kind='paved', cls='service', urban=False)
        road = [('street', spec, np.array([[-100., 0., 0.], [100., 0., 0.]]), None)]
        (model,) = frtownprops.rows(FRAME, BOX, md, flat, road)
        self.assertEqual(model[0:3], ['fr_cafe_set', 24., 62.])
        building = signplacement.Context([rect(15., 55., 33., 70.)])
        self.assertEqual(frtownprops.rows(FRAME, BOX, md, flat, road, building), [])

    def test_venue_centre_inside_building_can_move_to_its_frontage(self):
        md = FakeMD(infrastructure=feats('infrastructure', [
            ('cafe', mapgeom.POINT, [[[24., 11.]]], 'cafe', {'outdoor_seating': 'yes'}),
        ]))
        spec = SimpleNamespace(width=8., kind='paved', cls='secondary', urban=True)
        street = [('street', spec, np.array([[-100., 0., 0.], [100., 0., 0.]]), None)]
        building = signplacement.Context([rect(15., 8.6, 33., 16.)])
        (model,) = frtownprops.rows(FRAME, BOX, md, flat, street, building)
        self.assertEqual(model[0:3], ['fr_cafe_set', 24., 6.62])

    def test_terrace_past_the_road_endpoint_keeps_its_station(self):
        md = FakeMD(infrastructure=feats('infrastructure', [
            ('cafe', mapgeom.POINT, [[[24., 7.]]], 'cafe', {'outdoor_seating': 'yes'}),
        ]))
        spec = SimpleNamespace(width=8., kind='paved', cls='secondary', urban=True)
        street = [('street', spec, np.array([[-100., 0., 0.], [12., 0., 0.]]), None)]
        (model,) = frtownprops.rows(FRAME, BOX, md, flat, street)
        self.assertEqual(model[0:3], ['fr_cafe_set', 24., 7.])

    def test_mapped_cafe_fallback_needs_a_paved_square_and_respects_explicit_no(self):
        square = feats('land_use', [
            ('square', mapgeom.POLYGON, [rect(10., 4., 58., 16.)], 'plaza', {'surface': 'sett'}),
            ('grass', mapgeom.POLYGON, [rect(68., 4., 112., 16.)], 'plaza', {'surface': 'grass'}),
        ])
        square.attrs['subtype'] = np.array(['pedestrian', 'pedestrian'])
        cafes = feats('places', [
            ('coffee', mapgeom.POINT, [[[24., 8.]]], 'coffee_shop', {}),
            ('declines', mapgeom.POINT, [[[48., 8.]]], 'cafe', {'outdoor_seating': 'no'}),
            ('grass', mapgeom.POINT, [[[76., 8.]]], 'cafe', {}),
            ('ordinary', mapgeom.POINT, [[[-24., 8.]]], 'cafe', {}),
        ])
        cafes.attrs['basic_category'] = cafes.attrs.pop('class')
        alternate = feats('infrastructure', [
            ('declines-no-info', mapgeom.POINT, [[[48.6, 8.]]], 'cafe', {}),
        ])
        spec = SimpleNamespace(width=8., kind='paved', cls='secondary', urban=True)
        street = [('street', spec, np.array([[-100., 0., 0.], [100., 0., 0.]]), None)]
        with patch('euguardrails.enabled', return_value=True):
            slim = mapdata.slim_places(cafes)
        self.assertEqual(frtownprops.place_candidates(slim)[1], (1, 'no'))
        md = FakeMD(land_use=square, places=slim, infrastructure=alternate)
        (model,) = frtownprops.rows(FRAME, BOX, md, flat, street)
        self.assertEqual(model[0:3], ['fr_cafe_set', 24., 8.])
        obstacle = signplacement.Context([rect(8., 4., 36., 16.)])
        self.assertEqual(frtownprops.rows(FRAME, BOX, md, flat, street, obstacle), [])

    def test_street_cafe_fits_beside_door_on_wide_uninterrupted_sidewalk(self):
        cafes = feats('places', [('coffee', mapgeom.POINT, [[[24., 9.5]]], 'coffee_shop', {})])
        cafes.attrs['basic_category'] = cafes.attrs.pop('class')
        md = FakeMD(places=cafes)
        spec = SimpleNamespace(width=8., kind='paved', cls='secondary', urban=True)
        street = [('street', spec, np.array([[-100., 0., 0.], [100., 0., 0.]]), None)]
        building = signplacement.Context([rect(12., 8.6, 36., 16.)])
        walk = {'pts': np.array([[-55., 6.4, 0.], [55., 6.4, 0.]]), 'side': 1, 'w': 4.4, 'h': .14}

        def find(sidewalk, access=(), corners=()):
            return frtownprops.rows(FRAME, BOX, md, flat, street, building, walks=[sidewalk, *corners], access=access)

        (model,) = find(walk)
        self.assertEqual(model[0], 'fr_cafe_set')
        self.assertGreater(abs(model[1] - 24.), 1.16 + 1.35)
        self.assertAlmostEqual(model[3], .14, delta=.01)
        self.assertEqual(find({**walk, 'w': 2.0}), [])
        self.assertEqual(find({**walk, 'ramps': [(0., 100.)]}), [])
        self.assertEqual(find(walk, [(np.array([[17., 6.1, 0.], [32., 6.1, 0.]]), .55)]), [])
        corner = {'corner': {'arc': [[15., 4.2], [32., 4.2]], 'outer': [[32., 8.6], [15., 8.6]]}}
        self.assertEqual(find(walk, corners=[corner]), [])
        md.layers['infrastructure'] = feats('infrastructure', [
            ('declined', mapgeom.POINT, [[[24.2, 9.5]]], 'cafe', {'outdoor_seating': 'no'})])
        self.assertEqual(find(walk), [])

    def test_mapped_terrace_fits_multiple_tables_without_duplication_across_tiles(self):
        terrace = feats('infrastructure', [
            ('patio', mapgeom.POLYGON, [rect(17., 7., 31., 13.)], 'outdoor_seating', {}),
            ('cafe', mapgeom.POINT, [[[29., 10.]]], 'cafe', {'outdoor_seating': 'yes'})])
        md = FakeMD(infrastructure=terrace)
        spec = SimpleNamespace(width=8., kind='paved', cls='secondary', urban=True)
        street = [('street', spec, np.array([[-100., 0., 0.], [100., 0., 0.]]), None)]

        def find(box):
            return frtownprops.rows(FRAME, box, md, flat, street)

        tables = find(BOX)
        self.assertEqual(len(tables), 3)
        self.assertEqual(sorted(r[1] for r in tables), [20.4, 24., 27.6])
        self.assertTrue(all(r[2] == 10. for r in tables))
        self.assertEqual(sorted(tables), sorted(find((-128, -128, 24, 128)) + find((24, -128, 128, 128))))

    def test_background_result_marks_revisit_and_never_starts_a_request(self):
        source = picnicsource.Source.__new__(picnicsource.Source)
        source._lock, source._ready, source._threads = threading.Lock(), {}, {}
        source._later = Mock(side_effect=AssertionError('no new POI request'))
        key = mapcells.cell_of(48.81, 2.36)
        name = (key.z, key.x, key.y)
        source._threads[name] = SimpleNamespace(is_alive=lambda: True)
        with revisit.scope() as pending:
            self.assertEqual(source.terrace_cells([key]), [])
        self.assertFalse(pending.complete)
        source._ready[name] = ['completed place evidence']
        with revisit.scope() as found:
            self.assertEqual(source.terrace_cells([key]), [['completed place evidence']])
        self.assertTrue(found.complete)
        source._later.assert_not_called()

    def test_existing_poi_query_keeps_small_fr_terraces_without_geometry_downloads(self):
        import duckdb

        key = mapcells.cell_of(48.81, 2.36)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'pois.parquet'
            con = duckdb.connect()
            con.execute('''CREATE TABLE pois (id BIGINT, leisure VARCHAR, amenity VARCHAR, tourism VARCHAR,
                        bbox STRUCT(xmin DOUBLE,ymin DOUBLE,xmax DOUBLE,ymax DOUBLE), geometry BLOB)''')
            con.executemany('INSERT INTO pois VALUES (?, ?, ?, ?, ?, ?)', [
                (7, 'outdoor_seating', None, None, {'xmin': 2.36, 'ymin': 48.81, 'xmax': 2.36002, 'ymax': 48.81}, None),
                (9, 'outdoor_seating', None, None, {'xmin': 2.36, 'ymin': 48.81, 'xmax': 2.362, 'ymax': 48.81}, None),
                (8, None, 'cafe', None, {'xmin': 2.36, 'ymin': 48.81, 'xmax': 2.36, 'ymax': 48.81}, None),
            ])
            con.execute(f"COPY pois TO '{path}' (FORMAT parquet)")
            con.close()
            fetcher = mapfixtures.fetcher(ETagTransport({picnicsource.URL: path.read_bytes()}))
            source = picnicsource.Source(overture.Reader(folder, fetcher), fetcher)
            _, remote = source._version('demand')
            want = [(7, 'outdoor_seating', None, None, struct.pack('<BIdd', 1, 1, (2.36+2.36002)/2, 48.81))]
            self.assertEqual(source._query(remote, key.bounds(), 'demand'), want)
            self.assertEqual(source._query_many(remote, [key.bounds()], 'demand'), [want])
            layer = source._cell(key, 'demand')
            self.assertEqual(list(layer.attrs['class']), ['outdoor_seating'])
            self.assertIsNone(picnic.marked(layer, 0))


class FrenchPlazaSeatingTest(TestCase):
    def setUp(self):
        self.spec = SimpleNamespace(width=8., kind='paved', cls='secondary', urban=True)
        self.road = [('street', self.spec, np.array([[-100., 0., 0.], [100., 0., 0.]]), None)]
        self.ring = [[-10., 12.], [14., 12.], [12., 30.], [-8., 30.]]
        self.empty = signplacement.Context()

    def mapped(self, *, kind='plaza', tags=None, ring=None, clipped=False, furniture=()):
        plaza = feats('land_use', [('square', mapgeom.POLYGON, [ring or self.ring], kind, tags or {})])
        plaza.attrs['subtype'] = np.array(['pedestrian'])
        plaza.clipped = np.array([clipped])
        return FakeMD(land_use=plaza, infrastructure=feats('infrastructure', furniture))

    def models(self, md, box=BOX, obstacles=None, *, walks=(), access=(), occupied=(), elev=flat,
               country='FR', roads=None):
        return frtownprops.rows(FRAME, box, md, elev, roads or self.road, obstacles or self.empty, occupied,
                               walks=walks, access=access, countries_at=lambda points: [country] * len(points))

    def test_one_pair_per_square_and_owner_is_the_common_anchor(self):
        md = self.mapped()
        both = self.models(md)
        self.assertEqual([r[0] for r in both], ['bench', 'bin'])
        self.assertEqual([r[1] for r in both], [1.2, 3.1])
        self.assertTrue(all(r[2:4] == [13.25, .02] for r in both))
        left = (BOX[0], BOX[1], 2., BOX[3])
        right = (2., BOX[1], BOX[2], BOX[3])
        self.assertEqual(self.models(md, left) + self.models(md, right), both)
        self.assertEqual(self.models(md, country='BE'), [])

    def test_mapped_family_wins_across_the_tile_seam_independently(self):
        plot = (BOX[0], BOX[1], 3.5, BOX[3])
        mapped = [('bin', mapgeom.POINT, [[[11., 19.]]], 'waste_basket', {})]
        self.assertEqual([r[0] for r in self.models(self.mapped(furniture=mapped), plot)], ['bench'])
        mapped.append(('bench', mapgeom.POINT, [[[22., 28.]]], 'bench', {}))
        self.assertEqual(self.models(self.mapped(furniture=mapped), plot), [])
        # A mapped bin drawn precisely at its intended place still leaves room for a bench.
        _, bin_row = self.models(self.mapped())
        self.assertEqual([r[0] for r in self.models(self.mapped(), occupied=[bin_row])], ['bench'])

    def test_only_complete_public_plazas_with_a_safe_aisle_qualify(self):
        for md in (self.mapped(kind='pedestrian'), self.mapped(clipped=True), self.mapped(tags={'surface': 'grass'}),
                   self.mapped(tags={'access': 'private'}), self.mapped(tags={'vehicle': 'delivery'}),
                   self.mapped(tags={'level': '1'}), self.mapped(ring=rect(-10., 12., 14., 15.))):
            self.assertEqual(self.models(md), [])
        md = self.mapped()
        building = signplacement.Context([rect(-10., 12., 14., 30.)])
        self.assertEqual(self.models(md, obstacles=building), [])
        entrance = np.array([[2., 3., 0.], [2., 19., 0.]])
        alternate = self.models(md, access=[(entrance, 1.5)])
        self.assertEqual([r[0] for r in alternate], ['bench', 'bin'])
        self.assertTrue(all(r[2] > 19. for r in alternate))
        self.assertEqual(self.models(md, roads=[*self.road, ('alley', self.spec, entrance, None)]), alternate)
        parking = [('bay', mapgeom.POLYGON, [rect(-10., 12., 14., 30.)], 'parking', {})]
        self.assertEqual(self.models(self.mapped(furniture=parking)), [])

    def test_a_missing_mapped_furniture_cell_does_not_establish_an_empty_square(self):
        md = self.mapped()
        cell = md.cell

        def missing(key, layers, kind='demand'):
            if 'infrastructure' in layers:
                revisit.fault()
                raise RuntimeError('missing infrastructure')
            return cell(key, layers, kind)

        md.cell = missing
        with revisit.scope():
            self.assertEqual(self.models(md), [])


class FrenchTownAssetsTest(TestCase):
    def setUp(self):
        spec = SimpleNamespace(width=8., kind='paved', cls='service', urban=True)
        self.street = [('street', spec, np.array([[-125., 0., 0.], [125., 0., 0.]]), None)]

    @staticmethod
    def walk(y, width):
        return {'pts': np.array([[-122., y, 0.], [122., y, 0.]]), 'side': 1, 'w': width, 'height': .12}

    def models(self, md, obstacles=None, *, walks=(), countries_at=lambda points: ['FR'] * len(points)):
        return frtownprops.rows(FRAME, BOX, md, flat, self.street, obstacles, walks=walks, countries_at=countries_at)

    def test_communal_bin_and_skip_require_distinct_mapped_evidence(self):
        infra = feats('infrastructure', [
            ('household', mapgeom.POINT, [[[-48., 6.]]], 'waste_disposal', {'waste': 'household'}),
            ('household-duplicate', mapgeom.POINT, [[[-47.5, 6.2]]], 'waste_disposal', {'waste': 'household'}),
            ('street-basket', mapgeom.POINT, [[[-25., 8.]]], 'waste_basket', {}),
            ('underground', mapgeom.POINT, [[[-21., 8.]]], 'waste_disposal', {'location': 'underground'}),
            ('glass-bank', mapgeom.POINT, [[[-7., 8.]]], 'recycling', {'recycling:glass_bottles': 'yes'}),
        ])
        land = feats('land_use', [
            ('site', mapgeom.POLYGON, [rect(41., 6., 63., 21.)], 'industrial', {'industrial': 'waste_management'}),
            ('generic-industry', mapgeom.POLYGON, [rect(73., 6., 100., 21.)], 'industrial', {}),
        ])
        md = FakeMD(infrastructure=infra, land_use=land)
        first = self.models(md, walks=[self.walk(6., 2.)])
        self.assertEqual(len(first), 2)
        bin_row, skip = first
        self.assertTrue(bin_row[0].startswith('fr_wheelie_dumpster_'))
        self.assertGreaterEqual(bin_row[2]-.47, 7.)
        self.assertEqual(skip[0:3], ['fr_rolloff_skip', 52., 13.5])
        self.assertEqual(first, self.models(md, walks=[self.walk(6., 2.)]))

    def test_shop_displays_use_exact_types_and_keep_the_frontage_passable(self):
        source = feats('places', [
            ('bread', mapgeom.POINT, [[[20., 9.]]], 'bakery', {}),
            ('fruit', mapgeom.POINT, [[[47., 9.]]], 'greengrocer', {}),
            ('flower', mapgeom.POINT, [[[69., 9.]]], 'florist', {}),
            ('market', mapgeom.POINT, [[[92., 9.]]], 'supermarket', {}),
            ('indoor', mapgeom.POINT, [[[110., 9.]]], 'bakery', {'indoor': 'yes'}),
        ])
        source.attrs['basic_category'] = source.attrs.pop('class')
        with patch('euguardrails.enabled', return_value=True):
            slim = mapdata.slim_places(source)
        self.assertEqual([family for _, family in frtownprops.shop_candidates(slim)], ['bakery', 'produce', 'florist'])
        obstacles = signplacement.Context([rect(x-7., 6.7, x+7., 13.) for x in (20., 47., 69., 92., 110.)])
        md = FakeMD(places=slim)
        rows = self.models(md, obstacles, walks=[self.walk(5.35, 2.7)])
        self.assertEqual([row[0] for row in rows], ['fr_baguette_display', 'fr_flower_buckets', 'fr_produce_crates'])
        self.assertTrue(all(row[3] == .12 for row in rows))
        old = self.models(md, obstacles, walks=[self.walk(5.8, 1.8)])
        self.assertEqual(old, [])

    def test_display_does_not_move_to_a_neighbouring_shop_or_cross_a_driveway(self):
        source = feats('places', [
            ('coffee', mapgeom.POINT, [[[20., 9.]]], 'bakery', {}),
        ])
        source.attrs['basic_category'] = source.attrs.pop('class')
        md = FakeMD(places=source)
        obstacles = signplacement.Context([rect(13., 6.7, 27., 13.)])
        walkway = dict(self.walk(5.35, 2.7), drives=((137., 148.),))
        self.assertEqual(self.models(md, obstacles, walks=[walkway]), [])
        nearby = signplacement.Context([rect(24., 6.7, 39., 13.)])
        self.assertEqual(self.models(md, nearby, walks=[self.walk(5.35, 2.7)]), [])

    def test_bin_footprint_cannot_extend_over_a_national_boundary(self):
        md = FakeMD(infrastructure=feats('infrastructure', [
            ('household', mapgeom.POINT, [[[-48., 8.]]], 'waste_disposal', {}),
        ]))
        self.assertEqual(len(self.models(md)), 1)

        def border(points):
            x, _, _ = FRAME.geodetic_to_enu(points[:, 0], points[:, 1], np.zeros(len(points)))
            return ['FR' if a < -47.5 else 'BE' for a in x]

        self.assertEqual(self.models(md, countries_at=border), [])

    def test_shop_display_can_use_clear_frontage_without_a_drawn_sidewalk(self):
        source = feats('places', [('bread', mapgeom.POINT, [[[27., 16.5]]], 'bakery', {})])
        source.attrs['basic_category'] = source.attrs.pop('class')
        md = FakeMD(places=source)
        obstacle = signplacement.Context([rect(16., 8., 39., 21.)])

        display, = self.models(md, obstacle)
        self.assertEqual(display[0], 'fr_baguette_display')
        self.assertGreater(display[2], 7.)
        self.assertEqual(display[3], 0.)
        self.assertEqual(self.models(md, obstacle, walks=[self.walk(6.5, 1.2)]), [])

    def test_wheelie_bins_use_homes_with_clear_residential_recesses(self):
        homes = [(f'home-{i:02}', mapgeom.POLYGON, [rect(x-6., 9., x+6., 17.)], 'house', {})
                 for i, x in enumerate(range(-110, 111, 18))]
        homes.append(('closed', mapgeom.POLYGON, [rect(-121., 10., -108., 22.)], 'house', {'abandoned': 'yes'}))
        md = FakeMD(buildings=feats('buildings', homes))
        obstacles = signplacement.Context([item[2][0] for item in homes])
        self.street[0][1].cls = 'residential'
        with patch('worldprops._hash', return_value=.3):
            rows = self.models(md, obstacles, walks=[self.walk(5., 1.6)])
            self.assertEqual(rows, self.models(md, obstacles, walks=[self.walk(5., 1.6)]))
            self.assertEqual(len(rows), frtownprops.MAX_HOME_BINS)
            self.assertTrue(all(row[0].startswith('fr_wheelie_dumpster_') and row[2] > 8. for row in rows))
            self.assertTrue(all(abs(a[1]-b[1]) > 25. for a, b in zip(rows, rows[1:])))
            self.street[0][1].cls = 'primary'
            self.assertEqual(self.models(md, obstacles), [])

    def test_deep_active_construction_site_can_place_a_skip_by_its_access(self):
        sites = feats('land_use', [('worksite', mapgeom.POLYGON, [rect(-20., 11., 20., 82.)],
                                   'construction', {'landuse': 'construction'})])
        md = FakeMD(land_use=sites)
        skip, = self.models(md)
        self.assertEqual(skip[0], 'fr_rolloff_skip')
        self.assertGreater(skip[2], 12.)
        self.assertLess(skip[2], 20.)
        blocked = signplacement.Context([rect(-20., 11., 20., 82.)])
        self.assertEqual(self.models(md, blocked), [])

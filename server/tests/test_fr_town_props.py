"""Outdoor seating uses verified map evidence and the existing POI pipeline."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
import struct
import threading

import frtownprops
import mapcells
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

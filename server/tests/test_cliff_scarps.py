"""Source-verified small faces and clearance, exercised through the native module."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cdae
import cliffrocks as cr
import cliffsettings as cs
import fast
import geodesy


class Cover:
    def classes(self, lat, lon):
        return np.full_like(lat, 60, dtype=np.uint8), True

    def urban(self, lat, lon):
        return np.zeros_like(lat, bool)


class Scarps(unittest.TestCase):
    def setUp(self):
        self.source = np.tile(np.clip(np.arange(41.)-18, 0, 1)*7., (37, 1))
        self.cover = np.full(self.source.shape, 30, np.uint8)
        self.block = np.ones((36, 40), bool)
        self.block[14:19] = False

    def reasons(self, precise=False, drawn=None, mapped=False):
        h = self.source
        mid = .25*(h[:-1,:-1]+h[1:,:-1]+h[:-1,1:]+h[1:,1:])
        return cr.scarp_reasons(h, h if drawn is None else drawn, mid, self.cover, self.block,
                                np.full(self.block.shape, mapped), (3., 4.), precise)

    def test_narrow_independent_and_guarded_profiles(self):
        self.assertFalse(cr.qualifying_cells(self.source, self.cover, self.block, (3.,4.)).any())
        self.assertEqual(np.sum(self.reasons()==8), 5)
        self.block[16,:] = True
        self.assertFalse((self.reasons()==8).any())
        self.block[16,:] = False
        self.cover.fill(10)
        self.assertFalse((self.reasons()==8).any())
        self.assertTrue((self.reasons(mapped=True)==8).any())
        self.source *= 2
        self.assertTrue((self.reasons()==8).any())
        self.cover[:,30] = 50
        self.assertFalse((self.reasons()==8).any())
        self.assertTrue((self.reasons(precise=True)==8).any())
        for code in (0,40,50,70,80,90):
            self.cover[:,18] = code
            self.assertFalse((self.reasons(True,mapped=True)==8).any())

    def test_pad_nodata_plane_and_impulse(self):
        self.assertFalse((self.reasons(drawn=self.source+4)==8).any())
        self.source[16,:] = np.nan
        self.assertFalse((self.reasons()==8).any())
        self.source[:] = np.arange(41)*5.
        self.assertFalse((self.reasons()==8).any())
        self.source.fill(0)
        self.source[16,18] = 90
        self.assertFalse((self.reasons(mapped=True)==8).any())

    def test_crest_direction_and_foundation_clearance(self):
        line = np.array([[0.,0.],[0.,24.]])
        q = np.array([[4.,5.,-2.,0.],[-5.,10.,-2.,0.],[5.,12.,2.,0.],[19.,12.,-2.,0.]])
        np.testing.assert_array_equal(fast._ef.cliff_crest_support([line],q),[1,0,0,0])
        self.assertFalse(fast._ef.cliff_crest_support([line[::-1]],q).any())
        ring = np.array([[0.,0.],[30.,0.],[30.,30.],[0.,30.]])
        pts = np.array([[[15.,10.],[-4.,2.],[-9.,10.],[40.,0.]]])
        np.testing.assert_array_equal(cr.structure_mask(pts,[ring],[(line+40,2.)]),[[1,1,0,0]])
        np.testing.assert_array_equal(cr.structure_mask(pts,[],[(line+[40.,0.],2.)]),[[0,0,0,1]])

    def test_local_inland_datum_and_nonflat_water(self):
        self.source += 420.
        self.cover[:,:19] = 80
        level = fast._ef.cliff_bank_levels(self.source,self.cover,3.,4.)
        self.assertEqual(level[16,18],420.)
        self.assertTrue(np.isnan(level[16,19]))
        self.source[:,:19] += np.arange(19)
        self.assertTrue(np.isnan(fast._ef.cliff_bank_levels(self.source,self.cover,3.,4.)).all())

    def test_supported_high_grade_reach_stops_at_a_saddle(self):
        keep = np.zeros_like(self.block)
        keep[5:8,18] = True
        self.block.fill(False)
        out = cr.extend_continuous(keep,self.source,self.cover,self.block,(3.,4.))
        self.assertTrue(out[12,18])
        self.assertFalse(out[13,18])
        self.source[10:13,:] = 2
        out = cr.extend_continuous(keep,self.source,self.cover,self.block,(3.,4.))
        self.assertFalse(out[11:,18].any())

    def test_fitted_narrow_rim_reaches_serialized_payload(self):
        frame = geodesy.EnuFrame(44.,3.)
        x0 = round(frame.lon0*111320./4)*4
        def elev(lat,lon):
            return 300+np.clip((lon*111320.-x0)/4.,0.,1.)*7
        def build(step, audit, cover=Cover(), rings=()):
            return cr.build(frame,(-12.,-14.,12.,14.),elev,cover,source_elev=elev,
                building_rings=rings,source_spacing=step,audit=audit,
                features=(True,False,False),settings=cs.CliffSettings(True,False))
        # A short isolated run in the halo. No supporting large component.
        def short(lat,lon):
            return np.where(abs(lat-44.)*111320.<14.,60,40).astype(np.uint8),True
        with patch.object(Cover,'classes',side_effect=short),patch('surface._roads_list_enu',return_value=[]):
            for step in (None,0.,5.,float('nan')):
                self.assertIsNone(build(step,{}))
            a={}
            rock=build(1.,a)
            self.assertTrue(a['seed'].any())
            self.assertFalse(a['large'].any())
            self.assertGreater(a['triangles'],0)
            self.assertGreater(a['contour'].max(),0)
            np.testing.assert_array_equal(rock.positions,build(1.,None).positions)
            ring=np.array([[-1.,-20.],[5.,-20.],[5.,20.],[-1.,20.]])
            self.assertIsNone(build(1.,{},rings=[ring]))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'rib.cdae'
                cr.write(str(path),next(cr.stream_parts(rock)))
                self.assertTrue(cdae.decode(path.read_bytes())['meshes'])
        with patch.object(Cover,'classes',return_value=(self.cover,False)),patch('revisit.fault') as fault:
            self.assertIsNone(build(1.,{}))
            fault.assert_called()

    def test_broken_rib_near_town_needs_source_clearance_and_contours(self):
        frame = geodesy.EnuFrame(45.,2.)
        def elev(lat,lon):
            return 260 + 2.8*np.clip((lon-2.)*78720.+7.,0.,14.)
        def classes(lat,lon):
            code = np.where(abs(lat-45.)*111320.<10.,10,40)
            return np.where((lon-2.)*78720.>32.,50,code).astype(np.uint8),True
        def build(rings,direct):
            a={}
            rock = cr.build(frame,(-14.,-16.,14.,16.),elev,Cover(),features=(True,False,False),
                source_elev=elev,source_valid=lambda x,y:np.full((len(y),len(x)),direct),
                building_rings=rings,source_spacing=1.,audit=a,settings=cs.CliffSettings(True,False))
            return a,rock
        with patch.object(Cover,'classes',side_effect=classes),patch('surface._roads_list_enu',return_value=[]), \
             patch.object(cs,'DEBUG',True):
            for rings,direct in ((None,True),([],False)):
                a,rock=build(rings,direct)
                self.assertFalse(a['selected'].any())
                self.assertEqual(rock.debug_stages['after_clip'],0)
            a,rock=build([],True)
            self.assertFalse(a['large'].any())
            self.assertTrue(a['ribs'].any())
            self.assertGreater(rock.debug_stages['selected'],0)
            self.assertGreater(len(rock.tris),0)
            self.assertEqual(rock.debug_stages['after_clip'],len(rock.tris))

    def test_direct_inputs_reject_coarse_mirrors_and_standins_without_bytes(self):
        import dem
        import threading
        from types import SimpleNamespace
        key = (16, *dem._tile_xy(44., 3., 16))
        reader = SimpleNamespace(served={key:'mapterhorn'}, _lock=threading.Lock(),
            _mkey=lambda src,*key:key, _standins={}, _mem_raw={}, _mem_miss={},
            _path=lambda *a:'/absent', _miss=lambda *a:'/absent')
        def available():
            return cr.direct_samples(reader,16,[3.*111320],[44.*111320])[0,0]
        with patch('revisit.fault') as fault, patch('dem.cached_coverage',return_value=None):
            self.assertFalse(available())
            fault.assert_called()
            reader._standins[key]=(100.,None)
            self.assertFalse(available())
            reader._standins[key]=(100.,b'data')
            self.assertTrue(available())
            reader.served[key]='aws-terrarium'
            self.assertFalse(available())

    def test_half_pixel_over_missing_neighbour_does_not_certify_fine_rock(self):
        from types import SimpleNamespace
        import threading
        n = 1 << 16
        # Four source tiles meet at the origin. Only the centre's own
        # southeast tile is directly backed at first.
        e = s = n//2
        key = (16, e, s)
        reader = SimpleNamespace(served={key: 'mapterhorn'}, _lock=threading.Lock(),
            _mkey=lambda src, *k: k, _standins={}, _mem_raw={key: b'raw'})
        def mask():
            return cr.direct_samples(reader, 16, [.1, 2.], [-.1, -2.], stencil=True)
        np.testing.assert_array_equal(mask(), [[False, False], [False, True]])
        for x, y in ((e-1, s), (e, s-1), (e-1, s-1)):
            reader.served[16, x, y] = 'mapterhorn'
            reader._mem_raw[16, x, y] = b'raw'
        self.assertTrue(mask().all())
        reader.served[16, e-1, s-1] = 'aws-terrarium'
        np.testing.assert_array_equal(mask(), [[False, True], [True, True]])

    def test_grid_window_and_road_switch_independence(self):
        h=self.source
        mid=(h[1:,1:]+h[:-1,:-1])/2
        expected=self.reasons()
        for start in (2,5):
            cut=cr.scarp_reasons(h[start:], h[start:], mid[start:], self.cover[start:],
                                 self.block[start:], np.zeros_like(self.block[start:]),(3.,4.),False)
            np.testing.assert_array_equal(cut,expected[start:])
        with patch('franceroads.ON',False),patch('frsurfaces._country',return_value='FR'):
            self.assertTrue(cr._french_cliff_tile(geodesy.EnuFrame(45.,2.),(-5.,-5.,5.,5.),False))

    def test_enabled_identity_includes_new_capability(self):
        with patch.object(cs,'mapped_enabled',return_value=False):
            without=cs.CliffSettings(True,False).cache_parts
        with patch.object(cs,'mapped_enabled',return_value=True):
            self.assertNotEqual(without,cs.CliffSettings(True,False).cache_parts)
        with patch.object(cs,'adaptive_available',return_value=False):
            old=cs.CliffSettings(True,False).cache_parts
        with patch.object(cs,'adaptive_available',return_value=True):
            self.assertNotEqual(old,cs.CliffSettings(True,False).cache_parts)
            self.assertEqual((),cs.CliffSettings().cache_parts)


if __name__=='__main__':
    unittest.main()

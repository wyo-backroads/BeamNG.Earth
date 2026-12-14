"""Regional modelled crops fit only unlabelled, open mapped fields."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

import frcrops
import genground
import geodesy
import mapgeom
import vegetation as veg


class FrenchCropTests(unittest.TestCase):
    def test_only_empty_field_gets_new_stands_and_road_buffer(self):
        frame = geodesy.EnuFrame(50.71494, 2.17982)

        def polygon(x0, y0, x1, y1):
            x = [x0, x1, x1, x0, x0]
            y = [y0, y0, y1, y1, y0]
            lat, lon, _ = frame.enu_to_geodetic(np.asarray(x), np.asarray(y), 0.)
            return np.column_stack((lon, lat))

        f = mapgeom.build('land_use', np.array(['untyped', 'mapped-crop', 'vines']), [
            (mapgeom.POLYGON, [[polygon(-220, -150, -15, 150)]]),
            (mapgeom.POLYGON, [[polygon(0, -150, 95, 150)]]),
            (mapgeom.POLYGON, [[polygon(100, -150, 220, 150)]])])
        f.attrs.update({'class': np.array(['farmland', 'farmland', 'vineyard']),
                        'tags': np.array(['{}', '{"crop":"rapeseed"}', '{}'])})
        area = polygon(-260, -210, 260, 210)
        lo, la = area.min(axis=0), area.max(axis=0)
        w, s, e, n = *lo, *la
        ex0, ey0 = veg._to3857(w, s)
        ex1, ey1 = veg._to3857(e, n)
        chm = SimpleNamespace(x0=ex0, y0=ey1, dx=1.8, dy=1.8)
        cover = np.zeros((int((ey1-ey0)/chm.dy)+2, int((ex1-ex0)/chm.dx)+2))
        blocked = np.zeros(cover.shape, bool)
        middle = int((ey1-(ey0+ey1)/2)/chm.dy)
        blocked[middle-3:middle+3] = True
        with (patch.object(frcrops.franceroads, 'ON', True), patch('countrybounds.bundled') as bounds,
              patch('countrybounds.cached', bounds)):
            bounds.return_value.at.return_value = 'FR'

            def stands(enabled):
                with patch.object(veg.vegoverhaul, 'ON', enabled):
                    return frcrops.items(f, chm, blocked, cover, (w, s, e, n), veg._empty(),
                                         groups=veg.CROP_GROUPS)

            crops, replaced = stands(False)
            other, fields = stands(True)
            self.assertEqual(replaced, fields)
            for key in ('lat', 'lon', 'scale', 'height', 'group', 'yaw', 'rank'):
                np.testing.assert_array_equal(getattr(crops, key), getattr(other, key))
            vines = veg.vineyard_items(f, chm, blocked, (w, s, e, n))
            styles = []
            poly, kinds, _, _ = genground.polygons(frame, -260., -210., 520., 104,
                                                   [('land_use', f)], crop_styles=styles)
        self.assertEqual(replaced, {'untyped'})
        self.assertGreater(len(crops) * frcrops.ALONG_M * frcrops.ACROSS_M, 40000.)
        self.assertGreater(len(vines), 0)
        x, y, _ = frame.geodetic_to_enu(crops.lat, crops.lon, 0.)
        scale = frcrops._raster_scale(crops.scale, crops.height, crops.group - veg.CROP_GROUPS[0])
        yaw = np.radians(crops.yaw)
        span_x = scale * (abs(np.cos(yaw))*frcrops.HALF_ALONG_M + abs(np.sin(yaw))*frcrops.HALF_ACROSS_M)
        span_y = scale * (abs(np.sin(yaw))*frcrops.HALF_ALONG_M + abs(np.cos(yaw))*frcrops.HALF_ACROSS_M)
        self.assertTrue((x + span_x < -15.).all())
        self.assertTrue((abs(y) - span_y > 3.).all())
        self.assertTrue(np.isin(crops.group, veg.CROP_GROUPS).all())
        self.assertEqual(veg.vineyard_items(f, chm, blocked, (w, s, e, n)).group.tolist(), vines.group.tolist())
        self.assertEqual(sum(bool(style) for style in styles), 1)
        self.assertEqual(styles[poly[50, 25]-1], int(crops.group[0])-veg.CROP_GROUPS[0]+1)
        self.assertEqual(styles[poly[50, 60]-1], 0)
        self.assertEqual(styles[poly[50, 86]-1], 0)
        self.assertEqual(kinds[poly[50, 86]-1], genground.VINEYARD)

    def test_cap_keeps_continuous_furrows_in_each_field(self):
        points = np.array([(i, j) for i in range(15) for j in range(15)], dtype=float)
        axis, scales = np.array([1., 0.]), np.ones(len(points))
        with patch.object(frcrops, 'CELL_MAX', 50):
            a, b = frcrops._budget([(points, 'first', 1, axis, 0, scales),
                                     (points+50, 'second', 2, axis, 0, scales)])
        self.assertEqual((len(a[0]), len(b[0])), (25, 25))
        self.assertEqual((a[1], b[1]), ('first', 'second'))
        self.assertEqual(np.count_nonzero(a[0][:, 1] == 7.), 15)
        self.assertLessEqual(np.abs(a[0][:, 1]-7.).max(), 1.)
        np.testing.assert_equal(a[0], b[0]-50.)

    def test_field_lanes_align_and_reduced_footprints_fit_the_margin(self):
        from polygon import Path

        field = np.array([[-100., -60.], [100., -60.], [100., 60.], [-100., 60.]])
        axis, turn = np.array([1., 0.]), np.array([0., 1.])
        points = frcrops._crop_lattice(field, axis, 35., 20., (.2, .4))
        np.testing.assert_allclose(np.unique(np.round(points[:, 0] % 35., 7)), [7.])
        self.assertTrue(all(len(np.unique(points[points[:, 1] == y, 0] % 35.)) == 1 for y in set(points[:, 1])))
        chm = SimpleNamespace(x0=-120., y0=80., dx=1., dy=1.)
        mask = np.zeros((160, 240), bool)
        points = np.array([[0., 54.], [40., 51.]])
        full = frcrops._plantable(points, Path(field), (), axis, turn, 1., 1., chm, mask)
        margin = frcrops._plantable(points, Path(field), (), axis, turn, 1., .62, chm, mask)
        np.testing.assert_array_equal(full, [False, False])
        np.testing.assert_array_equal(margin, [False, True])

    def test_rotated_footprint_excludes_only_actual_road_pixels(self):
        chm = SimpleNamespace(x0=-40., y0=40., dx=1., dy=1.)
        cells = np.zeros((80, 80), bool)
        axis = np.array([1., 1.])/np.sqrt(2.)
        turn = np.array([-axis[1], axis[0]])
        p = np.zeros((1, 2))
        cells[53, 53] = True                 # diagonal corner of the bounding box, outside the rows
        self.assertTrue(frcrops._clear(p, axis, turn, 17.75, 10.15, chm, cells)[0])
        cells[40, 40] = True                 # the road runs into the actual field stand
        self.assertFalse(frcrops._clear(p, axis, turn, 17.75, 10.15, chm, cells)[0])
        summary = frcrops._mask_summary(cells)
        self.assertFalse(frcrops._clear(p, axis, turn, 17.75, 10.15, chm, cells, summary=summary)[0])

    def test_footprint_safety_checks_tiny_holes_and_ignores_only_map_cuts(self):
        from polygon import Path

        shape = Path([[0., -40.], [60., -40.], [60., 40.], [0., 40.]])
        hole = Path([[20., 2.], [21., 2.], [21., 3.], [20., 3.]])
        axis, turn = np.array([1., 0.]), np.array([0., 1.])
        chm = SimpleNamespace(x0=-30., y0=60., dx=1., dy=1.)
        cells = np.zeros((120, 110), bool)
        pts = np.array([[13., 0.], [13., 22.], [49., 28.]])
        exact = frcrops._plantable(pts, shape, [hole], axis, turn, 1., 1., chm, cells)
        np.testing.assert_array_equal(exact, [False, False, False])
        edges = frcrops._boundary(shape, [hole], np.eye(2), (0., -45., 70., 45.))
        clipped = frcrops._plantable(pts, shape, [hole], axis, turn, 1., 1., chm, cells, edges=edges)
        np.testing.assert_array_equal(clipped, [False, True, False])

    def test_clipped_parcel_matches_only_its_shared_intervals_and_rounds_free_corners(self):
        from polygon import Path

        west = np.array([[-100., -100.], [0., -100.], [0., 90.], [-100., 90.]])
        east = np.array([[0., -80.], [100., -80.], [100., 60.], [0., 60.]])
        west_box = (-150., -150., 0., 150.)
        east_box = (0., -150., 150., 150.)
        rounded = frcrops._round_corners(west, 6., west_box)
        self.assertFalse(Path(rounded).contains_points([[-99.8, -99.8]])[0])
        np.testing.assert_array_equal(rounded[np.isclose(rounded[:, 0], 0.)], west[1:3])
        edges = frcrops._field_edges([(Path(rounded), (), west_box), (Path(east), (), east_box)], np.eye(2))
        pts = np.array([[-.2, 0.], [-.2, 81.], [-.2, -91.], [-91., 30.]])
        half = np.full(len(pts), 5.)
        np.testing.assert_array_equal(frcrops._inside_boundary(pts, edges, half, half), [True, False, False, True])

    def test_split_patches_fill_an_irregular_field_without_duplicate_centres(self):
        lon0, lat0 = 3.02186, 44.08423
        ox, oy = veg._to3857(lon0, lat0)

        def geographic(xy):
            return np.column_stack(veg._to4326(ox + xy[:, 0], oy + xy[:, 1]))

        def parcel(points):
            f = mapgeom.build('land_use', np.array(['crop']), [(mapgeom.POLYGON, [[geographic(np.array(points))]])])
            f.clipped = np.array([True])
            f.attrs.update({'class': np.array(['farmland']), 'cx': np.array([lon0]), 'cy': np.array([lat0])})
            return f

        west = parcel([[-246., -144.], [0., -150.], [0., 125.], [-190., 165.], [-246., -144.]])
        east = parcel([[0., -150.], [260., -165.], [210., 160.], [0., 125.], [0., -150.]])
        w, s, e, n = geographic(np.array([[-300., -180.], [300., 180.]])).ravel()
        bounds = ((w, s, lon0, n), (lon0, s, e, n))
        cells = np.zeros((520, 760), bool)
        chm = SimpleNamespace(x0=ox-380., y0=oy+260., dx=1., dy=1.)
        with (patch.object(frcrops.franceroads, 'ON', True), patch('countrybounds.bundled') as countries,
              patch.object(frcrops, '_kind', return_value=0)):
            countries.return_value.at.return_value = 'FR'
            a, _ = frcrops.items(west, chm, cells, cells, bounds[0], veg._empty(), groups=veg.CROP_GROUPS,
                                  neighbours=((bounds[1], east),))
            b, _ = frcrops.items(east, chm, cells, cells, bounds[1], veg._empty(), groups=veg.CROP_GROUPS,
                                  neighbours=((bounds[0], west),))
        self.assertTrue(np.all(a.lon < lon0))
        self.assertTrue(np.all(b.lon >= lon0))
        points = np.column_stack(veg._to3857(np.r_[a.lon, b.lon], np.r_[a.lat, b.lat])) - [ox, oy]
        scale = np.r_[a.scale, b.scale] - frcrops.CROP_SCALE_OFFSET
        axis = np.radians(float(a.yaw[0]))
        sec = 1. / math.cos(math.radians(lat0))
        cross = (np.abs(points[:, 0]) < scale*sec *
                 (abs(math.cos(axis))*frcrops.HALF_ALONG_M + abs(math.sin(axis))*frcrops.HALF_ACROSS_M))
        self.assertGreater(np.count_nonzero(cross & (scale > .9)), 5)
        self.assertGreater(np.count_nonzero(scale < .7), 15)
        self.assertEqual(len(np.unique(np.round(points, 3), axis=0)), len(points))
        np.testing.assert_allclose(np.r_[a.height, b.height], frcrops.HEIGHTS[0])

        # A vector tile can supply a fragment bbox instead of the full
        # parcel's bbox. Both halves still need the very same row phase.
        west.attrs['cy'][0] -= .001
        east.attrs['cy'][0] += .001
        with (patch.object(frcrops.franceroads, 'ON', True), patch('countrybounds.bundled') as countries):
            countries.return_value.at.return_value = 'FR'
            halves = [frcrops.items(f, chm, cells, cells, bounds[i], veg._empty(), groups=veg.CROP_GROUPS,
                                    neighbours=((bounds[1-i], other),))[0]
                      for i, (f, other) in enumerate(((west, east), (east, west)))]
        centres = []
        for half in halves:
            full = half.scale > 2.75
            self.assertTrue(full.any())
            centres.append(np.column_stack(veg._to3857(half.lon[full], half.lat[full])))
        axis = np.array([math.cos(axis), math.sin(axis)])
        rows = np.concatenate(centres) @ np.array([-axis[1], axis[0]])
        steps = (rows - rows[0]) / (frcrops.CLIPPED_PITCH * frcrops.ACROSS_M)
        np.testing.assert_allclose(steps, np.rint(steps), atol=2e-6)

    def test_crop_shapes_keep_plant_height_and_row_density_across_footprints(self):
        assets = (Path(__file__).resolve().parents[2] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/'
                  'beamngEarth/fr_crops')
        materials = json.loads((assets / 'fr_crops.materials.json').read_text(encoding='utf-8'))
        textures = Path(__file__).resolve().parents[2] / 'mod/texture_sources'
        packaged = json.loads((textures / 'textures.json').read_text(encoding='utf-8'))['textures']
        ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
        for crop, height in zip(('cereal', 'maize', 'sunflower'), frcrops.HEIGHTS):
            name = f'bne_fr_crop_{crop}'
            material = materials[name]
            self.assertEqual((material['name'], material['mapTo']), (name, name))
            stage = material['Stages'][0]
            self.assertEqual(set(stage), {'baseColorMap', 'opacityMap', 'roughnessFactor'})
            for key, ending in (('baseColorMap', 'b.color'), ('opacityMap', 'o.data')):
                dds = stage[key].lstrip('/')
                self.assertTrue(dds.endswith(f'/fr_crops/{name}_{ending}.dds'))
                self.assertEqual(packaged[dds]['source'], dds[:-3] + 'webp')
                self.assertTrue((textures / packaged[dds]['source']).is_file())
            self.assertTrue(material['subSurface'])
            self.assertGreater(material['subSurfaceIntensity'], 0)
            self.assertTrue(material['doubleSided'])
            self.assertFalse(material['invertBackFaceNormals'])
            self.assertEqual(material['alphaRef'], 66)
            self.assertTrue(material['alphaTest'])
            self.assertFalse(material['translucent'])
            self.assertFalse(material['castShadows'])
            for suffix, footprint in (('', 1.), ('_half', .5), ('_quarter', .25)):
                with self.subTest(crop=crop, footprint=footprint):
                    shape = ElementTree.parse(assets / 'v2' / f'{name}{suffix}.dae')
                    near, far = shape.findall('.//c:geometry/c:mesh', ns)
                    rows = round((21 if crop == 'cereal' else 19) * footprint)
                    for mesh, quads_per_row in ((near, 4), (far, 1)):
                        pos, normals, _ = mesh.findall('c:source/c:float_array', ns)
                        vertices = np.fromstring(pos.text, sep=' ').reshape(-1, 3)
                        light = np.fromstring(normals.text, sep=' ').reshape(-1, 3)
                        self.assertLessEqual(abs(vertices[:, 0]).max(), 17.4 * footprint)
                        self.assertLessEqual(abs(vertices[:, 1]).max(), 9.8 * footprint)
                        self.assertGreater(vertices[:, 2].max(), .95 * height)
                        self.assertLess(vertices[:, 2].max(), 1.05 * height)
                        self.assertEqual(int(mesh.find('c:triangles', ns).get('count')), 2 * rows * quads_per_row)
                        quads = vertices.reshape(-1, 4, 3)
                        front = np.cross(quads[:, 1] - quads[:, 0], quads[:, 2] - quads[:, 0])
                        front /= np.linalg.norm(front, axis=1, keepdims=True)
                        # Upright alpha cards, lit as a canopy from either face. A change of
                        # view, row bearing or detail must not turn individual cards black.
                        np.testing.assert_allclose(front[:, 2], 0, atol=.001)
                        inputs = {a.get('semantic'): a for a in mesh.findall('c:triangles/c:input', ns)}
                        self.assertEqual(set(inputs), {'VERTEX', 'NORMAL', 'TEXCOORD'})
                        self.assertEqual(inputs['NORMAL'].get('offset'), inputs['VERTEX'].get('offset'))
                        self.assertEqual(inputs['NORMAL'].get('source'), '#' + mesh.findall('c:source', ns)[1].get('id'))
                        self.assertEqual(mesh.find('c:triangles', ns).get('material'), name + '-mat')
                        self.assertEqual(vertices.shape, light.shape)
                        sun = np.array([[.8, 0, .6], [0, -.8, .6], [-.8, 0, .6], [0, .8, .6]])
                        np.testing.assert_allclose(light @ sun.T, .6, atol=.001)

    def test_broad_field_budget_keeps_smaller_stands_in_each_area(self):
        grass = np.array([(a*18., b*20.) for a in range(8) for b in range(5)])
        p = np.vstack((grass, grass + [300., 0.]))
        scales = np.tile(np.repeat((.75, 1.), (5, 35)), 2)
        with patch.object(frcrops, 'CELL_MAX', 26):
            [chosen] = frcrops._budget([(p, 'broad', 1, np.array([1., 0.]), 0, scales)], {'broad'})
        self.assertEqual(len(chosen[0]), 26)
        near = chosen[0][:, 0] < 240.
        self.assertGreaterEqual(np.count_nonzero(chosen[-1][near] < 1.), 2)
        self.assertGreaterEqual(np.count_nonzero(chosen[-1][~near] < 1.), 2)

    def test_broad_open_field_keeps_its_full_grid(self):
        axis = np.array([1., 0.])
        points = np.array([(i*frcrops.ALONG_M, j*frcrops.ACROSS_M) for i in range(50) for j in range(48)])
        [field] = frcrops._budget([(points, 'broad', 1, axis, 0, np.ones(len(points)))], {'broad'})
        np.testing.assert_array_equal(field[0], points)
        self.assertLess(frcrops.ALONG_M, 2 * frcrops.HALF_ALONG_M)
        self.assertLess(frcrops.ACROSS_M, 2 * frcrops.HALF_ACROSS_M)

    def test_broad_field_keeps_open_cover_and_respects_mapped_obstacles(self):
        crop, grass, built, scrub = (veg.WC[code] for code in ('crop', 'grass', 'built', 'shrub'))
        cover = np.full((3, 9), grass)
        cover[:2, 0] = crop
        cover[1, -1] = built
        cover[2, 0] = scrub
        points = np.array([[0., 0.], [40., 0.], [80., 0.]])
        actual = frcrops._crop_land(points, np.array([1., 0.]), np.array([0., 1.]), 17., 9.,
                                   SimpleNamespace(sample=lambda *_: cover.ravel()))
        np.testing.assert_array_equal(actual, [True, False, False])

    def test_regional_import_respects_pasture_soil_and_photography(self):
        import surface
        axis, turn = np.eye(2)
        points = np.zeros((2, 2))
        cover = np.repeat([veg.WC['grass'], veg.WC['crop']], 9)
        allowed = frcrops._crop_land(points, axis, turn, 17., 9., SimpleNamespace(sample=lambda *_: cover))
        np.testing.assert_array_equal(allowed, [False, True])
        frame = geodesy.EnuFrame(46., 2.)
        east, north = np.meshgrid(np.arange(16.), np.arange(16.))
        lat, lon, _ = frame.enu_to_geodetic(east, north, 0.)
        ring = np.stack((lon, lat), axis=-1)[[0, 0, 15, 15, 0], [0, 15, 15, 0, 0]]
        land = mapgeom.build('land_use', np.array(['regional']), [(mapgeom.POLYGON, [[ring]])])
        land.attrs = {'class': ['farmland'], 'tags': ['{"source":"CORINE Land Cover"}']}
        self.assertEqual(frcrops.ground_colour(land, 0, None), 0)
        original = np.full(lat.shape, surface.GRASS, np.uint8)
        original[4:7] = surface.DIRT
        original[8:11] = surface.FRENCH_CROP
        with patch.object(surface, 'french_field_style', return_value=True):
            np.testing.assert_array_equal(surface.paint_fields(original, lat, lon, [land]), original)
            land.attrs['tags'] = ['{}']
            parcel = surface.paint_fields(original, lat, lon, [land])
            self.assertEqual(parcel[5, 6], surface.FRENCH_CROP)
            self.assertEqual(parcel[12, 6], surface.FRENCH_CROP)

    def test_root_clearance_survives_a_local_depression_and_tillage(self):
        frame = geodesy.EnuFrame(46., 2.)

        def elevation(lat, lon):
            z = np.zeros((2, 5, 5))
            z[:, 2, 2] = -.72
            middle = np.zeros((2, 4, 5))
            middle[1, 1, 1] = .70
            return np.concatenate((z.ravel(), middle.ravel()))

        fits, base, _ = frcrops.fit_ground(frame, np.zeros(2), np.zeros(2), np.zeros(2), np.ones(2), elevation)
        np.testing.assert_array_equal(fits, [True, False])
        self.assertLess(base[0] - .75, -.72 - .08)
        self.assertGreater(base[0] + .9, .08)

    def test_clipped_stands_fit_the_shared_pitch_with_small_overlaps(self):
        for lat in (41.3, 47.40653, 51.5):
            sec = 1. / math.cos(math.radians(lat))
            footprint = round(frcrops.CLIPPED_PITCH / sec, 3) * sec
            with self.subTest(lat=lat):
                self.assertGreater(footprint * 2. * frcrops.HALF_ALONG_M, frcrops.ALONG_M * frcrops.CLIPPED_PITCH)
                self.assertLess(footprint * 2. * frcrops.HALF_ALONG_M, 1.06 * frcrops.ALONG_M * frcrops.CLIPPED_PITCH)
                self.assertGreater(footprint * 2. * frcrops.HALF_ACROSS_M, frcrops.ACROSS_M * frcrops.CLIPPED_PITCH)
                self.assertLess(footprint * 2. * frcrops.HALF_ACROSS_M, 1.02 * frcrops.ACROSS_M * frcrops.CLIPPED_PITCH)

    def test_older_fringe_footprint_still_uses_the_decimetre_height(self):
        heights = np.array([.6, 1.1, .8], np.float32)
        zeros = np.zeros(len(heights))
        ones = np.ones(len(heights), np.float32)
        frame = geodesy.EnuFrame(43.59, 5.17)
        east, north = np.arange(len(heights))*40., zeros
        lat, lon, _ = frame.enu_to_geodetic(east, north, 0.)
        items = veg.Items(lon, lat, heights, ones, ones.astype(np.uint8), np.array(veg.CROP_GROUPS, np.uint8),
                          zeros.astype(np.float32), zeros.astype(np.float32), ones)
        probes = None

        def ground(lat, lon):
            nonlocal probes
            probes = frame.geodetic_to_enu(lat, lon, 0.)[0]
            return np.zeros_like(lat)

        rows, _ = veg._ground_rows(frame, items, east, north, zeros, ground, False, frame.lat0, frame.lon0)
        sent = np.array([row[6] for row in rows])
        np.testing.assert_allclose(sent, heights)
        np.testing.assert_allclose(probes.reshape(len(east), 5, 5)[:, -1, 2]-east,
                                   sent/np.array(frcrops.HEIGHTS)*frcrops.HALF_ALONG_M, atol=1e-5)

    def test_tile_keeps_workable_slopes_and_rejects_a_cliff_at_the_stand_edge(self):
        frame = geodesy.EnuFrame(44.12643, 3.03108)
        east = np.array([0., 60., 120., 182.])
        north = np.zeros(len(east))
        lat, lon, _ = frame.enu_to_geodetic(east, north, 0.)
        kinds = np.array([veg.CROP_GROUPS[0]]*3 + [veg.G_SHRUB], np.uint8)
        ones = np.ones(len(east), np.float32)
        zeros = np.zeros_like(ones)
        crops = veg.Items(lon, lat, np.array([.9, .9, .9, 1.], np.float32), ones, ones.astype(np.uint8),
                          kinds, zeros, zeros, ones)

        def ground(la, lo):
            e, n, _ = frame.geodetic_to_enu(la, lo, 0.)
            # First stand is a planar, cultivable slope. The second has a small
            # cliff under its last rows. The third lies wholly on a steep hill.
            return 720. + np.where(e < 35., .12*e + .08*n,
                                   np.where(e < 90., np.where(e > 74., 4.5, 0.), .55*(e-120.)))

        rows, _ = veg._ground_rows(frame, crops, east, north, ground(lat, lon), ground, False, frame.lat0, frame.lon0)
        self.assertEqual([row[0] for row in rows], [veg.CROP_GROUPS[0], veg.G_SHRUB])
        np.testing.assert_allclose(rows[0][8:], np.degrees(np.arctan([.12, .08])), atol=.1)

    def test_tint_preserves_openings_and_other_ground(self):
        kinds = np.full((32, 48), genground.CROP)
        kinds[15, 17:19] = (genground.PAVED, genground.VINEYARD)
        polys = np.full(kinds.shape, 2)
        polys[:, 4:34] = 1
        rgb = np.full((*kinds.shape, 3), 100, np.uint8)
        out = frcrops.tint_ground(rgb, kinds, polys, [1, 0], genground.CROP, 1.0)
        np.testing.assert_array_equal(out[0, 12], (300+frcrops.FIELD_COLOURS[0])//4)
        np.testing.assert_array_equal(out[15, 17:19], rgb[15, 17:19])
        np.testing.assert_array_equal(out[:, :4], rgb[:, :4])
        np.testing.assert_array_equal(out[:, 34:], rgb[:, 34:])
        self.assertLess(out[0, 4, 0], out[0, 7, 0])
        self.assertLess(out[0, 7, 0], out[0, 12, 0])
        self.assertTrue((rgb == 100).all())

        # Neighbouring tiles with their normal render halo agree across the seam.
        cropped = frcrops.tint_ground(rgb[:, 10:38], kinds[:, 10:38], polys[:, 10:38], [1, 0], genground.CROP, 1.0)
        np.testing.assert_array_equal(cropped[:, 5:-5], out[:, 15:33])

    def test_regional_prefers_cereals_north_sunflowers_south(self):
        self.assertEqual(frcrops._kind(2.18, 50.71, .65), 0)
        self.assertEqual(frcrops._kind(-.6, 47.5, .65), 1)
        self.assertEqual(frcrops._kind(3.6, 44.0, .84), 2)


class FrenchStrawTests(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(50.71494, 2.17982)
        plots = [self.polygon(-410., -170., -100., 170.), self.polygon(-80., -170., 80., 170.),
                 self.polygon(100., -170., 410., 170.)]
        pond = self.polygon(-300., 18., -214., 88.)
        self.fields = mapgeom.build('land_use', np.array(['wheat', 'maize', 'unknown']),
                                    [(mapgeom.POLYGON, [[plots[0], pond]])]
                                    + [(mapgeom.POLYGON, [[plot]]) for plot in plots[1:]])
        self.fields.attrs.update({'class': np.array(['farmland']*3),
                                  'tags': np.array(['{"crop":"wheat"}', '{"crop":"maize"}', '{}'])})
        extent = self.polygon(-448., -209., 448., 209.)
        self.bounds = (*extent.min(0), *extent.max(0))
        x0, y0 = veg._to3857(*self.bounds[:2])
        x1, y1 = veg._to3857(*self.bounds[2:])
        self.raster = SimpleNamespace(x0=x0, y0=y1, dx=2., dy=2.)
        self.cover = np.zeros((int((y1-y0)/2.)+2, int((x1-x0)/2.)+2))
        self.countries = SimpleNamespace(at=lambda *_: 'FR', codes_at=lambda points: ['FR'] * len(points))

    def polygon(self, x0, y0, x1, y1):
        x = np.array([x0, x1, x1, x0, x0])
        y = np.array([y0, y0, y1, y1, y0])
        lat, lon, _ = self.frame.enu_to_geodetic(x, y, np.zeros(5))
        return np.column_stack((lon, lat))

    def test_cereal_bales_have_sparse_windrows_clear_of_road_holes_and_cell_seams(self):
        west, south, east, north = self.bounds
        _, road_y = veg._to3857(self.frame.lon0, self.frame.lat0)
        blocked = self.cover.astype(bool)
        road_row = int((self.raster.y0-road_y)/self.raster.dy)
        blocked[road_row-5:road_row+6] = True
        harvested = set()
        with (patch('countrybounds.bundled', return_value=self.countries), patch.object(veg, 'FR_BALE_SHARE', 1.),
              patch.object(frcrops, '_kind', return_value=0)):
            bales = veg.bale_items(self.fields, self.raster, blocked, self.bounds, french=True, harvested=harvested)
            split = self.frame.lon0
            left = veg.bale_items(self.fields, self.raster, blocked, (west, south, split, north), french=True)
            right = veg.bale_items(self.fields, self.raster, blocked, (split, south, east, north), french=True)
        self.assertEqual(harvested, {'wheat', 'unknown'})
        x, y, _ = self.frame.geodetic_to_enu(bales.lat, bales.lon, np.zeros(len(bales)))
        self.assertTrue(4 <= len(bales) <= 2*veg.FR_BALE_FIELD_MAX)
        self.assertTrue(np.all(bales.group == veg.G_FR_STRAW))
        self.assertTrue(np.all((x < -110.) | (x > 110.)))
        self.assertTrue(np.all(np.abs(y) > 6.))
        self.assertFalse(np.any((x > -300.) & (x < -214.) & (y > 18.) & (y < 88.)))
        self.assertEqual(np.c_[bales.lon, bales.lat, bales.yaw].tolist(),
                         np.c_[np.r_[left.lon, right.lon], np.r_[left.lat, right.lat], np.r_[left.yaw, right.yaw]].tolist())

    def test_harvested_fields_omit_crops_and_filler_while_other_cereals_keep_their_rows(self):
        self.fields.attrs['tags'][1] = '{}'
        harvested = {'unknown'}
        blocked = self.cover.astype(bool)
        with (patch.object(frcrops.franceroads, 'ON', True), patch('countrybounds.bundled', return_value=self.countries),
              patch.object(frcrops, '_kind', return_value=0)):
            full, _ = frcrops.items(self.fields, self.raster, blocked, self.cover, self.bounds,
                                    veg._empty(), groups=veg.CROP_GROUPS)
            crops, fields = frcrops.items(self.fields, self.raster, blocked, self.cover, self.bounds,
                                         veg._empty(), groups=veg.CROP_GROUPS, harvested=harvested)
        self.assertGreater(len(crops), 0)
        self.assertGreater(len(full), len(crops))
        self.assertEqual(fields, {'maize'})
        e, _, _ = self.frame.geodetic_to_enu(full.lat, full.lon, 0.)
        np.testing.assert_array_equal(np.c_[crops.lon, crops.lat, crops.group],
                                      np.c_[full.lon, full.lat, full.group][e < 80.])
        foliage = veg.farm_foliage(self.fields, self.raster, blocked, self.bounds, skip=fields | harvested)
        self.assertGreater(len(foliage), 0)
        e, _, _ = self.frame.geodetic_to_enu(foliage.lat, foliage.lon, 0.)
        self.assertTrue(np.all(e < -99.))

    def test_more_eligible_fields_are_baled_with_the_same_windrows(self):
        # This ID hashes to 0.578 in the harvest selection; wheat hashes to 0.396.
        self.fields.ids = np.where(self.fields.ids == 'unknown', 'extra-cereal', self.fields.ids)
        before_fields, after_fields = set(), set()
        with (patch('countrybounds.bundled', return_value=self.countries),
              patch.object(frcrops, '_kind', return_value=0)):
            with patch.object(veg, 'FR_BALE_SHARE', .46):
                before = veg.bale_items(self.fields, None, None, self.bounds, french=True, harvested=before_fields)
            after = veg.bale_items(self.fields, None, None, self.bounds, french=True, harvested=after_fields)
        self.assertEqual(before_fields, {'wheat'})
        self.assertEqual(after_fields, {'wheat', 'extra-cereal'})
        self.assertGreater(len(after), len(before))
        self.assertLessEqual(len(after), min(2*veg.FR_BALE_FIELD_MAX, veg.FR_BALE_CELL_MAX))
        self.assertEqual(np.c_[before.lon, before.lat, before.yaw].tolist(),
                         np.c_[after.lon, after.lat, after.yaw][after.lon < self.frame.lon0].tolist())

    def test_border_probes_can_reject_the_actual_bale_footprint(self):
        def border(points):
            # The centre alone would pass, but one corner falls outside France.
            return ['BE' if i % 5 == 1 else 'FR' for i in range(len(points))]

        self.countries.codes_at = border
        with (patch('countrybounds.bundled', return_value=self.countries), patch.object(veg, 'FR_BALE_SHARE', 1.),
              patch.object(frcrops, '_kind', return_value=0)):
            result = veg.bale_items(self.fields, None, None, self.bounds, french=True)
        self.assertEqual(len(result), 0)

    def test_seasonal_crop_owners_replace_only_their_filler(self):
        import vegoverhaul

        self.fields.attrs['tags'] = np.array(
            [{'produce': 'wheat, barley'}, {'crop': 'Lavandin'}, 'invalid JSON'], dtype=object)
        self.fields.attrs['subtype'] = np.array(['', 'plant_nursery', ''])
        with patch.object(vegoverhaul, 'ON', True):
            lavender, seasonal = veg._mapped_crop_owners(self.fields, True)
            planted, _ = frcrops.open_fields(self.fields)
        self.assertEqual(lavender, {'maize'})
        self.assertEqual(seasonal, {'wheat'})
        np.testing.assert_array_equal(planted, [False, False, True])
        fill = veg.farm_foliage(self.fields, self.raster, self.cover.astype(bool), self.bounds,
                                skip=lavender | seasonal)
        self.assertGreater(len(fill), 0)
        east, _, _ = self.frame.geodetic_to_enu(fill.lat, fill.lon, 0.)
        self.assertTrue((east > 99.).all())
        with patch.object(vegoverhaul, 'ON', False):
            self.assertEqual(veg._mapped_crop_owners(self.fields, True), (set(), set()))
            legacy = veg.farm_foliage(self.fields, self.raster, self.cover.astype(bool), self.bounds)
        self.assertGreater(len(legacy), len(fill))

    def test_actual_harvest_is_shared_across_adjacent_material_blocks(self):
        import mapcells
        import surface
        import vegoverhaul

        data = np.zeros(self.cover.shape, np.uint8)
        canopy = SimpleNamespace(**vars(self.raster), data=data, nodata=255)
        key = mapcells.cell_of(self.frame.lat0, self.frame.lon0)
        back = {'canopy': canopy, 'land_use': self.fields}
        calls = []

        def cell(cell_key, layers, kind):
            calls.append((cell_key, layers, kind))
            return SimpleNamespace(bounds=self.bounds, layers={layer: back.get(layer) for layer in layers})

        available = set()
        md = SimpleNamespace(has=lambda _key, layer: layer != 'canopy' or layer in available, cell=cell)
        stamp = np.arange(5, dtype=np.float64) * 2. - 4.

        def paint(east, surveys, waiting):
            x, y = np.meshgrid(east + stamp, stamp)
            lat, lon, _ = self.frame.enu_to_geodetic(x, y, 0.)
            idx = np.full(x.shape, surface.GRASS, np.uint8)
            with patch('mapcells.cells_for_points', return_value=[key]):
                return surface.paint_fields(idx, lat, lon, [self.fields], surveys=surveys, waiting=waiting)

        with (patch.object(vegoverhaul, 'ON', True), patch.object(surface, 'french_field_style', return_value=True),
              patch('countrybounds.bundled', return_value=self.countries), patch.object(veg, 'FR_BALE_SHARE', 1.),
              patch.object(frcrops, '_kind', return_value=0)):
            surveys = surface.Surface(md)
            try:
                wait = set()
                with patch.object(surveys, '_queue') as queue:
                    self.assertTrue((paint(-310., surveys, wait) == surface.FRENCH_CROP).all())
                queue.assert_called_once_with(key, ('canopy',))
                self.assertEqual(wait, {(key, 'canopy')})
                self.assertFalse(surveys._harvests, 'transient data is never kept as a complete survey')

                available.add('canopy')
                data[:, :data.shape[1]//2] = 10
                actual = set()
                bales = veg.bale_items(self.fields, self.raster, data >= 2, self.bounds, french=True, harvested=actual)
                self.assertGreater(len(bales), 0)
                self.assertEqual(actual, {'unknown'})
                self.assertTrue((paint(-310., surveys, set()) == surface.CROP).all())
                count = len(calls)
                self.assertTrue((paint(-200., surveys, set()) == surface.CROP).all())
                self.assertEqual(len(calls), count, 'the adjacent block reuses the cell survey')

                # A clean restart with a clear field confirms the same seed as a harvest.
                data[:] = 0
                rebuilt = surface.Surface(md)
                try:
                    self.assertTrue((paint(-310., rebuilt, set()) == surface.FRENCH_CROP).all())
                    self.assertIn('wheat', rebuilt._harvests[key])
                finally:
                    rebuilt.close()
            finally:
                surveys.close()

    def test_bale_cap_and_clipped_polygons_cannot_reserve_ground_cover(self):
        import vegoverhaul

        # Decoded Overture features are sorted by id for Features.index().
        rows = np.argsort(self.fields.ids)
        fields = mapgeom.build("land_use", self.fields.ids[rows],
                               [(mapgeom.POLYGON, self.fields.parts(i)) for i in rows])
        fields.attrs = {key: values[rows] for key, values in self.fields.attrs.items()}
        fields.clipped = fields.ids == "wheat"
        with (patch.object(vegoverhaul, 'ON', True), patch('countrybounds.bundled', return_value=self.countries),
              patch.object(veg, 'FR_BALE_SHARE', 1.), patch.object(frcrops, '_kind', return_value=0)):
            accepted = set()
            items = veg.bale_items(fields, self.raster, None, self.bounds, french=True, harvested=accepted)
            self.assertGreater(len(items), 0)
            self.assertEqual(accepted, {'unknown'})
            with patch.object(veg, 'FR_BALE_CELL_MAX', 0):
                accepted = set()
                items = veg.bale_items(fields, self.raster, None, self.bounds, french=True, harvested=accepted)
            self.assertEqual(len(items), 0)
            self.assertEqual(accepted, set())

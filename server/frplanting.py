"""French planting kits for mapped beds, ornamental borders and service-area green islands.

The existing native area_grid tiles each polygon in its own orientation. A cluster
is one short, non-colliding Forest prop. Only the client selects a seasonal mesh.
"""
import math

import numpy as np

import areaprops
import countrybounds
import geotiles
import mapgeom
import signplacement

VERSION = 'fr-planting-1'
HEIGHTS = {'sedge': .44, 'box': .45, 'coral': .37, 'gold': .37, 'trough': .56}
# Size bounds every seasonal LOD, including the limestone lip.
SIZE = (1.50, .83)
TILE_LIMIT = 64
KINDS = ('trough', 'flowers', 'border', 'service_lawn')


def kind(feats, i, service):
    """Classify only ground-level planting. Neither general gardens nor islands alone imply flowers."""
    cls = areaprops._cls(feats, i)
    raw = feats.attrs.get('tags')
    if cls not in ('flowerbed', 'planter', 'garden', 'grass', 'traffic_island'):
        if raw is None or not any(word in str(raw[i]) for word in ('flowerbed', 'planter', 'garden:type', 'landscaped')):
            return None
    tags = areaprops._tags(feats, i)
    if (tags.get('location') in ('roof', 'rooftop', 'underground', 'indoor') or tags.get('indoor') == 'yes'
            or tags.get('level', '0') not in ('', '0') or tags.get('disused') == 'yes'
            or tags.get('access') == 'private' or tags.get('building')):
        return None
    flowerbed = cls == 'flowerbed' or tags.get('landuse') == 'flowerbed'
    if cls == 'planter' or tags.get('man_made') == 'planter' or flowerbed and tags.get('raised') == 'yes':
        return 'trough'
    if flowerbed:
        return 'flowers'
    if tags.get('garden:type') in ('ornamental', 'decorative', 'flower_garden'):
        return 'border'
    if cls == 'grass' or tags.get('landuse') == 'grass':
        if tags.get('landscaped') == 'yes' or cls == 'traffic_island':
            return 'border'
        if service:
            return 'service_lawn'
    return None


def nearby(sites, box, services):
    """Keep compact service lawns inside verified site boundaries, with sparse grasses only."""
    beds = []
    for kit in KINDS:
        for fid, pts, off, bounds, _ in sites.pop(kit, ()):
            if not areaprops._meets(box, bounds, 2.):
                continue
            area = areaprops._area(pts, off)
            if not 1.4 <= area <= 5000.:
                continue
            if kit == 'service_lawn':
                centre = (bounds[:2] + bounds[2:]) * .5
                if area > 180. or not any(signplacement.inside(centre, s['ring']) for s in services):
                    continue
            beds.append((kit, fid, pts, off, bounds, area))
    return sorted(beds, key=lambda s: (KINDS.index(s[0]), s[-1], s[1], *s[4]))


def _access(frame, box, md, keys, occupied, fuel):
    # Rendered road ribbons already protect drives and sidewalks. Also reserve
    # mapped walks that may have been dropped by the drivable graph.
    segments = []
    for feats in areaprops._layers(md, keys, 'roads'):
        cls = feats.attrs.get('class')
        if cls is None:
            continue
        for i in np.flatnonzero(np.isin(cls, tuple(areaprops.WALK_CLASSES))):
            for part in feats.parts(i):
                for ring in part:
                    if len(ring) >= 2:
                        xy = np.column_stack(mapgeom.enu_xy(feats, frame, ring))
                        if areaprops._meets(box, (*xy.min(0), *xy.max(0)), 3.):
                            segments.append(np.column_stack((xy[:-1], xy[1:], np.full(len(xy)-1, 1.25))))
    circles = [(r[1], r[2], .90) for r in occupied if len(r) >= 3]
    for station in fuel:
        circles.extend((*p['pos'][:2], 3.) for p in station['props'])
        circles.extend((*p['pos'][:2], 3.+max(p['half'][:2])) for p in station['areas'])
    for feats in areaprops._layers(md, keys, 'infrastructure'):
        cls = feats.attrs.get('class')
        if cls is None:
            continue
        for i in np.flatnonzero(np.isin(cls, ('crossing', 'entrance', 'gate', 'fuel', 'fuel_pump', 'parking_space'))):
            if feats.kind[i] == mapgeom.POINT:
                for part in feats.parts(i):
                    for ring in part:
                        circles.extend((x, y, 4. if 'fuel' in cls[i] else 2.)
                                       for x, y in zip(*mapgeom.enu_xy(feats, frame, ring)))
    if circles:
        segments.append(np.asarray([(x, y, x, y, r) for x, y, r in circles]))
    return segments


def _model(kit, stamp):
    if kit == 'service_lawn':
        return 'sedge'
    if kit == 'trough':
        return 'trough'
    if kit == 'border' and stamp < .35:
        return 'box'
    return 'gold' if stamp < .62 else 'coral'


def _pitch(kit, area):
    if kit == 'service_lawn':
        return (3.2, 2.5)
    if kit == 'trough':
        return (1.68, 1.1)
    # Sparse ornamental displays on large gardens. Keep the spacing independent
    # of tile bounds so a polygon straddling two tiles has the same grid.
    step = max(1., math.sqrt(area / 68.))
    return (1.58 * step, .93 * step)


def rows(frame, box, md, keys, elev, beds, *, segment, buildings, surface, obstacles, occupied, fuel, clearance):
    """Batch ground and boundary checks; decorative props never create collision."""
    if not beds:
        return []
    segments = [segment, *_access(frame, box, md, keys, occupied, fuel)]
    avoid = [buildings]
    planned = []
    # Plan on both sides of the ownership boundary, then assign rounded centres.
    rect = (box[0]-.02, box[1]-.02, box[2]+.02, box[3]+.02)
    for kit, fid, pts, off, bounds, area in beds:
        if len(planned) >= 4 * TILE_LIMIT:
            break
        # Require the full model to clear even small interior rings and narrow notches.
        outline = areaprops._ring_edges(pts, off, .045)
        pitch = _pitch(kit, area)
        slots = areaprops._grid(pts, off, math.nan, SIZE, pitch, (0, 0), (0., 0.), .075,
                                np.concatenate([*segments, outline]), areaprops._poly_set(avoid), 1.1, rect)
        avoid.append((pts, off))
        if not len(slots):
            continue
        xy = np.round(slots[:, :2], 2)
        own = geotiles.box_owns(box, *xy.T)
        xy, slots = xy[own], slots[own]
        if not len(slots):
            continue
        yaw = round(float(slots[0, 2]), 1) % 360.
        dx = np.array(areaprops._offset(yaw, SIZE[0]/2, 0.))
        dy = np.array(areaprops._offset(yaw, 0., SIZE[1]/2))
        probes = xy[:, None, :] + np.array([-dx-dy, dx-dy, dx+dy, dy-dx, [0., 0.]])
        for slot, sample in zip(slots, probes):
            if not surface.clear_polygon(sample[:4], .35) or not obstacles.clear_polygon(sample[:4], .85):
                continue
            planned.append((kit, fid, int(slot[3]), int(slot[4]), yaw, sample))
            if len(planned) >= 4 * TILE_LIMIT:
                break

    if not planned:
        return []
    points = np.concatenate([row[-1] for row in planned])
    z = areaprops._z(frame, elev, *points.T).reshape(-1, 5)
    lat, lon, _ = frame.enu_to_geodetic(*points.T, np.zeros(len(points)))
    countries = np.asarray(countrybounds.bundled().codes_at(np.column_stack((lat, lon)))).reshape(-1, 5)
    result = []
    for k in np.flatnonzero(np.isfinite(z).all(1) & (countries == 'FR').all(1)):
        kit, fid, i, j, yaw, probes = planned[k]
        if np.ptp(z[k]) > (.08 if kit == 'service_lawn' else .11):
            continue
        sample = areaprops._h01(fid, i, j, 'plant')
        model = _model(kit, sample)
        height = HEIGHTS[model] * (1. if model == 'trough' else .88+.12*areaprops._h01(fid, i, j, 'size'))
        # The skirt extends below grade. Keep the mulch just above the highest corner.
        row = ['fr_bed_'+model, *map(float, probes[-1]), round(float(z[k].max())-.02, 2),
               (yaw + (180. if sample < .5 else 0.)) % 360., 1., round(height, 3), .03]
        if clearance is None or clearance.clear(row):
            result.append(row)
        if len(result) >= TILE_LIMIT:
            break
    return result

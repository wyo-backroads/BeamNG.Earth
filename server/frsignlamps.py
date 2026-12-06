"""Clear French motorway equipment from the lamps drawn by the road tiles."""

import numpy as np

import bridgelamps
import euguardrails
import furniture
import mapcells
import roads
import worldprops


POLE_GAP_M = 1.75
ARM_REACH_M = 3.6
ARM_DEPTH_M = 1.8
VERTICAL_GAP_M = .4


class Clearance:
    def __init__(self, rows):
        self.poles = np.asarray([(r[1], r[2], r[3], r[3]+r[6]) for r in rows], float).reshape(-1, 4)
        self.armed = np.array([r[0] not in ('streetlight_pedestrian', 'streetlight_high_mast') for r in rows], bool)

    def clear(self, gantry, panel_width):
        if not len(self.poles):
            return True
        travel = np.asarray(gantry['travel'])
        right = np.array([travel[1], -travel[0]])
        delta = self.poles[:, :2] - np.asarray(gantry['centre'][:2])
        alongside, forward = delta @ right, np.abs(delta @ travel)
        base, top = self.poles[:, 2:].T

        def overlaps(left, right, low, high):
            lateral = np.maximum(left-alongside, alongside-right)
            near = (lateral < POLE_GAP_M) & (forward < POLE_GAP_M+.65)
            arm = self.armed & (lateral < ARM_REACH_M) & (forward < ARM_REACH_M+.65)
            return np.any((top > low-VERTICAL_GAP_M) & ((near & (base < high+VERTICAL_GAP_M)) |
                          (arm & (top-ARM_DEPTH_M < high+VERTICAL_GAP_M))))

        bottom = gantry['bottom']
        if any(overlaps(p-.3, p+.3, z-.4, bottom+2.1) for p, z in zip(gantry['poles'], gantry['bases'])):
            return False
        if not gantry.get('roadside'):
            left, right = gantry.get('span', gantry['poles'])
            if overlaps(left-.25, right+.25, bottom-.3, bottom+2.4):
                return False
        if gantry.get('display'):
            x = gantry.get('display_x', 0.)
            if overlaps(x-panel_width/2, x+panel_width/2, bottom+.5, bottom+2.8):
                return False
        return True


def nearby(md, frame, box, elev, chunks, features, context, left_hand, reach):
    """Reconstruct lamp footprints from the same mapped nodes and deck stations as furniture.place."""
    x0, y0, x1, y1 = box
    area = (x0-reach, y0-reach, x1+reach, y1+reach)
    x0, y0, x1, y1 = area
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
    keys = mapcells.cells_for_bbox(float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max()))
    mapped = []
    if worldprops.MAPPED_LAMPS:
        records = []
        for feats, rows in worldprops._layer(md, keys, 'infrastructure', strict=True):
            worldprops._street_lamps(frame, feats, rows, area, records)
        if records:
            la = np.asarray([p['lat'] for p in records])
            lo = np.asarray([p['lon'] for p in records])
            z = frame.geodetic_to_enu(la, lo, elev(la, lo))[2]
            mapped = [[p['group'], p['x'], p['y'], zz, p['yaw'], 1., p['h'], 0., p['light'], p['mount_level']]
                      for p, zz in zip(records, z) if np.isfinite(zz)]

    decks = [ch for ch in chunks if 'sign_road' in ch and 'fid' in ch]
    fitted = ()
    if decks and features is not None:
        active = {ch['fid'] for ch in decks}
        specs = roads.road_specs(features, context.urban, context.widths, left_hand)
        sources = {str(fid): (features, i, specs[i]) for i, fid in enumerate(features.ids) if fid in active}
        pavement = context.pavements(frame, np.c_[lon, lat], left_hand, margin=0.) if mapped else ()
        ground = [(fid, sp, line, None) for fid, sp, line, _ in pavement]
        mapped, fitted = bridgelamps.plan(frame, area, decks, ground, mapped, sources,
                                         region=furniture.lamp_region('FR'), left_hand=left_hand,
                                         in_country=lambda x, y: euguardrails.country_at(frame, (x, y, 0.)) == 'FR')
    return Clearance([*mapped, *fitted])

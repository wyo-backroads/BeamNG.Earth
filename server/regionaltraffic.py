"""Experimental regional traffic-sign appearance and inferred placements.

Enabled with BNE_FR_ROADS=on and the existing --regional-poles europe profile.
Bend geometry is an estimate, not a survey of sign locations. Existing
priority/AI control logic is unchanged. No-entry placement has been withdrawn.
"""
import numpy as np
import dnp

import franceroads as fr
from frwarningart import BEND_SIGN_HEIGHT_M

GIVEWAY_GROUPS = ('fr_giveway', 'fr_giveway_m9c')
VERSION = 'fr-traffic-3-bend-height'
BEND_VERGE_RELIEF_M = .70


def localize(rows, country_at):
    if not fr.ON:
        return rows
    from furniture import SIGNAL_HEIGHTS
    signals = [np.asarray(r[1:3]) for r in rows if r[0] in SIGNAL_HEIGHTS]
    out = []
    for row in rows:
        if row[0] == 'giveway' and country_at(*row[1:4]) == 'FR':
            near_signal = any(dnp.norm(np.asarray(row[1:3]) - p) < 30 for p in signals)
            group = 'fr_giveway' if near_signal else 'fr_giveway_m9c'
            row = [group, *row[1:6], 2.45, *row[7:]]
        out.append(row)
    return out


def place(roads, box, country_at, ground=None):
    import furniture as f
    from geotiles import box_owns
    import islands
    from signplacement import Context
    if not fr.ON:
        return []
    mount = Context(ground=ground)
    low, high = np.asarray(box[:2]), np.asarray(box[2:])
    out = []
    ring = islands.ring_fids(roads)
    lines = [(fid, sp.width / 2, np.asarray(p)[:, :2]) for fid, sp, p, _ in roads if len(p) >= 2]

    for fid, sp, line, _ in roads:
        if (fid in ring or not fr.enabled(sp) or sp.cls not in fr.RURAL_WIDTH
                or sp.urban or sp.oneway or sp.link or len(line) < 3):
            continue
        line = np.asarray(line)
        length = fr.stations(line)[-1]
        events = fr.bends(line)
        for direction in (1, -1):
            ev = events if direction == 1 else [(length - s, -t) for s, t in events[::-1]]
            covered_until = -1.
            for j, (s, turn) in enumerate(ev):
                if s <= covered_until or s < 170:
                    continue
                multiple = j + 1 < len(ev) and 45 <= ev[j + 1][0] - s <= 250 and turn * ev[j + 1][1] < 0
                if multiple:
                    covered_until = ev[j + 1][0] + 40
                kind = ("a1d" if turn > 0 else "a1c") if multiple else ("a1b" if turn > 0 else "a1a")
                station = s - 150
                station = station if direction == 1 else length - station
                p, d = fr.at(line, station)
                d *= direction
                right = np.array([d[1], -d[0]])
                verge = p[:2] + (sp.width / 2 + np.array([.9, 1.5, 2.1]))[:, None] * right
                if not ((verge >= low) & (verge < high)).all(1).any():
                    continue
                road_z = mount.z(p, p[2])
                if not np.isfinite(road_z):
                    continue
                for xy in verge:
                    if any(other != fid and f._seg_dist_min(xy, ln) < half + .35
                           for other, half, ln in lines):
                        continue
                    z = mount.z(xy, road_z)
                    if not np.isfinite(z) or abs(z - road_z) > BEND_VERGE_RELIEF_M:
                        continue
                    q = (*map(float, xy), z)
                    if box_owns(box, *xy) and country_at(*q) == "FR":
                        out.append(["fr_" + kind, *[round(float(v), 2) for v in q],
                                    round(f._yaw(*right), 1), 1., BEND_SIGN_HEIGHT_M, 0.])
                    break
    return out

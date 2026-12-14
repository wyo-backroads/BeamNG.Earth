"""Visual-only J11 fallback on narrow, verified opposing carriageway pairs.

Use the same lane envelopes, direction, opening tests and stable source station
order as the physical planner. No authority to infer a new median, to displace
an existing restraint or to mark a broken/missing section of the source map.
"""
import numpy as np

import dnp
import euguardrails
import franceroads
import frgore
import frmedians
import geotiles
import medianbarriers
import medians
import roads

SPACING_M = 6.
BASE_M = .60  # French concrete footprint
BUFFER_M = .02


def _narrow(lines, search, bands, custom):
    # Native field 8 in probe mode is the widest free strip at the two
    # ends and middle of a module, *after* allowing for the painted lines.
    # Only ground sections count. Never interpret deck Z as soil support.
    mods = medians._modules(lines, search, False, 'FR', (), bands, frmedians.LINK_MAX_GAP_M,
                            SPACING_M, marker_radius=frgore.J11[1] + BUFFER_M)
    if not len(mods):
        return mods
    allowed = ((mods[:, 8] > 0.) & (mods[:, 8] < BASE_M - .001) & (mods[:, 7] == 0.)
               & ~np.isfinite(mods[:, 9]) & (mods[:, 1] != 1.))
    return medianbarriers.native_modules(mods[allowed], custom)


def _runs(points, tangent, keep):
    """Retain consecutive supported stations only. Reject coincident ownership."""
    include = np.zeros(len(points), bool)
    groups = {}
    for i in np.flatnonzero(keep):
        key = tuple(np.floor(points[i]/8.).astype(int))
        groups.setdefault(key, []).append(i)
    for i in np.flatnonzero(keep):
        x, y = np.floor(points[i]/8.).astype(int)
        nearby = [j for a in range(x-1, x+2) for b in range(y-1, y+2)
                  for j in groups.get((a, b), ()) if i != j]
        if not nearby:
            continue
        offset = points[nearby] - points[i]
        d = dnp.norm(offset, axis=1)
        if (d < SPACING_M*.65).any():
            continue
        along = (offset*tangent[i]).sum(axis=1)
        include[i] = ((np.abs(d-SPACING_M) < 1.) & (np.abs(along) > d*.94)
                      & (np.abs((tangent[nearby]*tangent[i]).sum(axis=1)) > .90)).any()
    return include


def tile_rows(frame, paths, box, ground, restraints, *, left_hand=False, country='FR', decks=(),
              bands=None, custom=(), widened=(), paved=(), props=(), obstacles=None, walls=()):
    """Return ordinary prop rows only. Run once after final physical and gore ownership."""
    if (country != 'FR' or left_hand or not frmedians.INFER or not euguardrails.enabled()
            or ground is None):
        return []
    links = main = 0
    for _, sp, *_ in paths:
        if sp and sp.oneway and sp.dir and sp.france and franceroads.enabled(sp):
            if sp.link:
                links += int(frmedians.link_width(sp) > 0.)
            elif frmedians.category(sp) == 'A':
                main += 1
    if max(main, links) < 2:
        return []
    x0, y0, x1, y1 = box
    pad = 2.*SPACING_M
    search = x0-pad, y0-pad, x1+pad, y1+pad
    probes = []
    if main >= 2:
        lines = [(fid, sp, np.asarray(line, float)[:, :2], None,
                  None if sp and sp.france and sp.dir and frmedians.category(sp) == 'A' else 0.)
                 for fid, sp, line, *_ in paths]
        probes.append(_narrow(lines, search, bands, custom))
    if links >= 2:
        probes.append(_narrow(list(frmedians._link_lines(paths)), search, bands, custom))
    mods = np.concatenate(probes)
    if not len(mods):
        return []
    # Anchor on a tested station itself, not the chord midpoint on a bend.
    points = mods[:, 2:4].copy()
    delta = mods[:, 4:6] - points
    tangent = delta / np.maximum(dnp.norm(delta, axis=1)[:, None], .001)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    forbidden = [(np.asarray(line), half) for half, line in (widened or ())]
    forbidden.extend((np.asarray(line), np.max(half)+.5) for line, half in paved)
    forbidden.extend((np.asarray(line), sp.width/2.+1.) for _, sp, line, *_ in decks if sp)
    forbidden.extend((np.asarray(w['base']), float(np.max(w.get('thick', .4)))+.5)
                     for w in walls if len(w.get('base', ())) > 1)
    group, radius, height = frgore.J11
    keep = ~roads._Segs(dict(enumerate(forbidden))).near(points, radius+.1)
    a, b = euguardrails._rail_segments(restraints)
    if len(a):
        keep &= ~np.asarray(medians.fast._ef.points_near_segments(points, a, b, np.full(len(a), 2.5)), bool)
    if props:
        occupied = np.asarray([r[1:3] for r in props if len(r) >= 4], float)
        if len(occupied):
            keep &= ~np.asarray(medians.fast._ef.points_near_segments(points, occupied, occupied,
                                                                      np.full(len(occupied), 2.)), bool)
    if not keep.any():
        return []
    # Probe both sides of the base and both pavement edges. A level point
    # down a steep slot between roadbeds is not an acceptable support.
    offsets = (normal*.13, normal*.85, tangent*.25)
    samples = [points] + [points + sign*off for off in offsets for sign in (-1, 1)]
    z = np.asarray(ground(np.concatenate(samples))).reshape(len(samples), -1)
    keep &= (np.isfinite(z).all(axis=0) & (np.abs(z[1:3]-z[0]) < .04).all(axis=0)
             & (np.abs(z[3:5]-z[0]) < .18).all(axis=0) & (np.abs(z[5:]-z[0]) < .07).all(axis=0))
    keep &= euguardrails._french_stations(frame, np.c_[points, z[0]])
    if obstacles is not None:
        for i in np.flatnonzero(keep):
            keep[i] = obstacles.clear(points[i], radius+.30)
    emit = _runs(points, tangent, keep) & geotiles.box_owns(box, *points.T)
    return [[group, float(points[i, 0]), float(points[i, 1]), float(z[0, i]), 0., 1., height, 0.]
            for i in np.flatnonzero(emit)]

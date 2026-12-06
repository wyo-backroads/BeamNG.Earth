"""Mapped stop lines and street lighting at French roundabouts."""

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

import dnp
import geotiles


VERSION = 'fr-roundabout-lighting-1'
NEAR_RING_M = 45.
SOURCE_MATCH_M = 3.
AMBIGUOUS_M = .55
LAMP_SEPARATION_M = 21.
LAMP_SPACING_M = 34.
# These six OSM ways are tagged lit=yes on Carrefour Saint-Léon in Bayonne.
# Supply their evidence when the current OSM way-tag shard is unavailable.
SAINT_LEON_LIT = frozenset(('364193920', '586086192', '789683694', '812944455', '933426047', '1265283158'))


@dataclass(frozen=True)
class Control:
    fid: str
    spec: object
    point: np.ndarray
    travel: np.ndarray


def lighting(sources, french):
    """Retain positive and negative map evidence, and the reviewed Bayonne fallback."""
    from railtags import way_id

    out = {}
    for fid, (feats, i, _spec) in sources.items():
        values = feats.attrs.get('osm_lit')
        value = str(values[i]).strip().lower() if values is not None else ''
        if value in ('yes', 'no'):
            out[fid] = value
        elif french and (src := feats.attrs.get('src_record')) is not None and way_id(str(src[i])) in SAINT_LEON_LIT:
            out[fid] = 'yes'
    return out


def controls(roads, ring, signals):
    """Keep each nearby mapped vehicle signal on one uniquely identified directed carriageway."""
    import furniture

    if signals is None or not len(signals) or not ring:
        return (), signals
    roads = [(fid, spec, line) for fid, spec, line, _ in roads
             if len(line) >= 2 and spec.kind == 'paved' and spec.cls in furniture.MAJOR | furniture.MINOR]
    ring_lines = [line for fid, _spec, line in roads if fid in ring]
    if not ring_lines:
        return (), signals
    low, high = np.array([line[:, :2].min(0) for _, _, line in roads]), np.array([line[:, :2].max(0) for _, _, line in roads])
    ring_low = np.array([line[:, :2].min(0) for line in ring_lines])-NEAR_RING_M
    ring_high = np.array([line[:, :2].max(0) for line in ring_lines])+NEAR_RING_M
    claimed = np.zeros(len(signals), bool)
    bound = []
    for j, point in enumerate(signals):
        around = np.flatnonzero(np.all(point >= ring_low, axis=1) & np.all(point <= ring_high, axis=1))
        if all(furniture._seg_dist_min(point, ring_lines[i][:, :2]) > NEAR_RING_M for i in around):
            continue
        hits = []
        for i in np.flatnonzero(np.all(point >= low-SOURCE_MATCH_M, axis=1) & np.all(point <= high+SOURCE_MATCH_M, axis=1)):
            fid, spec, line = roads[i]
            station, = furniture._project(line, point[None])
            p, d = furniture._at(line, np.array([station]))
            distance = float(dnp.norm(p[0, :2]-point))
            if distance <= SOURCE_MATCH_M:
                hits.append((distance, str(fid), i, p[0], d[0]))
        if not hits:
            continue
        hits.sort(key=lambda row: row[:3])
        distance, fid, i, at, axis = hits[0]
        spec = roads[i][1]
        if not spec.oneway or not spec.dir:
            continue
        if any(other != fid and gap < distance+AMBIGUOUS_M and
               (dnp.norm(at[:2]-p[:2]) > .75 or dnp.dot(axis*spec.dir, d*roads[k][1].dir) < .92)
               for gap, other, k, p, d in hits[1:]):
            continue
        claimed[j] = True
        travel = axis*spec.dir
        if any(dnp.norm(at[:2]-old.point[:2]) < 6. and dnp.dot(travel, old.travel) > .93 for old in bound):
            continue
        bound.append(Control(fid, spec, at, travel))
    return tuple(bound), signals[~claimed]


def _ground(ground, point, default):
    if ground is not None:
        x, y = point
        return float(np.asarray(ground(np.array([x]), np.array([y]))).reshape(-1)[0])
    return float(default)


def pole(control, clearance, ground=None, curb_h=.15):
    """Place the shared switchable and static head beyond its own carriageway edge."""
    import furniture as f

    p, travel, spec = control.point, control.travel, control.spec
    right, yaw = f.approach_pose(-travel, f.G_SIGNAL)
    group = f.G_SIGNAL_FR_POST
    height = f.SIGNAL_HEIGHTS[group]
    for back in (0., 1.5, 3., -1.5):
        for margin in (.85, 1.4, 2.2, 3.):
            at = p[:2]-travel*back+right*(spec.width/2+margin)
            z = _ground(ground, at, p[2])+curb_h
            if not math.isfinite(z):
                continue
            row = [group, *np.round(at, 2).tolist(), round(z, 2), yaw, 1., height, 0.]
            if clearance.clear(row, f.SIGN_CLEAR_M):
                return row
    return None


def active(controls, edges, edge_fids, nodes, clearance, ground):
    """Bind each mapped stop point to its own incoming native traffic edge."""
    belongs = defaultdict(list)
    wanted = {site.fid for site in controls}
    for edge, fid in zip(edges, edge_fids):
        if fid in wanted and edge[2] and all(n in nodes for n in edge[:2]):
            belongs[fid].append(edge)
    matches = {}
    for site in controls:
        options = []
        for a, b, *_ in belongs[site.fid]:
            p, q = np.asarray(nodes[a]), np.asarray(nodes[b])
            span = q[:2]-p[:2]
            length = dnp.norm(span)
            if length < .05 or dnp.dot(span, site.travel) <= length*.78:
                continue
            t = float(np.clip(dnp.dot(site.point[:2]-p[:2], span)/(length*length), 0., 1.))
            at = p[:3]+t*(q[:3]-p[:3])
            gap = float(dnp.norm(at[:2]-site.point[:2]))
            if gap <= SOURCE_MATCH_M:
                options.append((gap, a, b, t, at, span/length))
        if not options:
            continue
        _, a, b, t, at, travel = min(options, key=lambda item: item[:3])
        # A coarse graph edge has one approach controller. Keep its first stop.
        if (a, b) not in matches or t < matches[a, b][0]:
            matches[a, b] = (t, at, travel, site)
    by_node = {}
    for (a, b), (_t, at, travel, site) in sorted(matches.items()):
        row = pole(site, clearance, ground)
        head = [None]*4 if row is None else row[1:5]
        right = np.array([travel[1], -travel[0]])
        q = at[:2]+right*site.spec.width/4
        app = [a, *np.round(q, 2).tolist(), round(float(at[2]), 2), *np.round(travel, 4).tolist(), 0, *head]
        if row is not None:
            app.append(row[0])
        by_node.setdefault(b, {'j': b, 'kind': 'signal', 'app': []})['app'].append(app)
    return list(by_node.values())


def lamps(roads, ring, lit, box, clearance, mapped_lamps, ground, on_bed, curb_h=.15):
    """Fill lit ring arcs with clear outer-verge poles and retain mapped poles."""
    import furniture as f

    occupied = [np.asarray(row[1:3]) for row in mapped_lamps]
    planned = []
    low, high = np.asarray(box[:2])-LAMP_SEPARATION_M, np.asarray(box[2:])+LAMP_SEPARATION_M
    for fid, spec, line, _ in sorted(roads, key=lambda r: r[0]):
        if fid not in lit or len(line) < 2:
            continue
        length = f._arclen(line)[-1]
        if length < 8.:
            continue
        count = max(1, round(length/LAMP_SPACING_M))
        for station in (np.arange(count)+.5)*length/count:
            for shift in (0., -3., 3., -6., 6.):
                if not 3. < station+shift < length-3.:
                    continue
                pp, dd = f._at(line, np.array([station+shift]))
                p, travel = pp[0], dd[0]*ring[fid]
                right = np.array([travel[1], -travel[0]])
                at = p[:2]+right*(spec.width/2+f.LAMP_EDGE_M)
                if np.any(at < low) or np.any(at > high) or on_bed(at) or any(dnp.norm(at-q)<LAMP_SEPARATION_M for q in occupied):
                    continue
                z = _ground(ground, at, p[2])+curb_h
                if not math.isfinite(z):
                    continue
                row = [f.G_LAMP, *np.round(at, 2).tolist(), round(z, 2), round(f._yaw(*-right), 1), 1., f.LAMP_H[f.G_LAMP], 0.]
                if not clearance.clear(row):
                    continue
                occupied.append(at)
                if geotiles.box_owns(box, *at):
                    planned.append(row)
                break
    return planned

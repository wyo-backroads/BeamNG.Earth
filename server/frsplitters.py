"""French raised splitter islands and J5 boards on divided roundabout approaches."""
import numpy as np

import dnp
import furniture
import islands
import roundabouts
import signmesh
import signplacement


ROADS = {'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street'}
WIDTH = signmesh.ISLAND_MARKER_WIDTH
MAX_ARM_M = 85.
SEP_M = 3.
ISLAND_STEP_M = 1.
ISLAND_MIN_M = 5.
ISLAND_MAX_M = 18.
ISLAND_MARGIN_M = .30
ISLAND_W_MIN_M = 1.15
ISLAND_W_MAX_M = 2.5


def _near(point, box, margin=SEP_M):
    x, y = point[:2]
    return box[0]-margin <= x < box[2]+margin and box[1]-margin <= y < box[3]+margin


def _arms(roads, rings, box):
    ring_ids = {fid for ring in rings for fid in ring['inner']}
    # Retain interior vertices: Overture often supplies one closed ring way.
    nodes = [np.concatenate(parts) for ring in rings
             if (parts := [line[:, :2] for fid, _, line, _ in roads if fid in ring['inner']])]
    arms = []
    for fid, spec, line, _ in roads:
        if (fid in ring_ids or spec.kind != 'paved' or spec.cls not in ROADS
                or not spec.oneway or not spec.dir or len(line) < 2):
            continue
        line = line[::spec.dir]
        if not any(_near(end, box, MAX_ARM_M) for end in line[[0, -1]]):
            continue
        ends = [set() for _ in range(2)]
        for i, vertices in enumerate(nodes):
            for k, end in enumerate(line[[0, -1], :2]):
                if np.any(dnp.norm(vertices-end, axis=1) < islands.JOIN_APPROACH_M):
                    ends[k].add(i)
        if bool(ends[0]) == bool(ends[1]):
            continue
        if not 7. < furniture._arclen(line)[-1] <= MAX_ARM_M:
            continue
        arms.append((fid, spec.width/2, line, ends[0] or ends[1], bool(ends[1])))
    return sorted(arms, key=lambda arm: (str(arm[0]), *arm[2][0, :2]))


def _pairs(arms):
    """An entry/exit pair encloses a divider only if both share its outer junction."""
    outgoing = [arm for arm in arms if not arm[-1]]
    for fid, half, incoming, ring, enters in arms:
        if not enters:
            continue
        choices = [(other, width, leaving) for other, width, leaving, destination, _ in outgoing if fid != other
                   and not ring.isdisjoint(destination) and dnp.norm(incoming[0, :2]-leaving[-1, :2]) < islands.JOIN_M]
        if len(choices) == 1:
            other, other_half, opposite = choices[0]
            yield fid, half, incoming, other, other_half, opposite


def _gap_samples(incoming, opposite, half, other_half, stations):
    samples, headings = furniture._at(incoming, stations)
    other, facing = furniture._at(opposite, furniture._project(opposite, samples[:, :2]))
    left = np.column_stack((-headings[:, 1], headings[:, 0]))
    gap = dnp.vecdot(other[:, :2] - samples[:, :2], left) - half - other_half
    facing = (dnp.vecdot(headings, facing) <= -.65) & (abs(samples[:, 2] - other[:, 2]) <= .7)
    centre = samples[:, :2] + left * (half + gap / 2.)[:, None]
    return centre, headings, left, gap, facing


def _noses(roads, rings, box):
    for fid, half, incoming, _, other_half, opposite in _pairs(_arms(roads, rings, box)):
        last = furniture._arclen(incoming)[-1]-3.
        stations = np.array([d for d in (4., 6., 8., 11., 14., 18., 23., 29.) if d < last])
        if not len(stations):
            continue
        centre, headings, _, gap, facing = _gap_samples(incoming, opposite, half, other_half, stations)
        for i in np.flatnonzero(facing & (gap >= WIDTH+.35) & (gap <= 8.)):
            yield fid, centre[i], headings[i]


def _intersects_box(ring, box, pad=0.):
    return np.all(ring.max(0) + pad >= box[:2]) and np.all(ring.min(0) - pad <= box[2:])


def _outline(centre, normal, width):
    delta = normal * width[:, None]
    left, right = centre + delta, centre - delta
    return left, right


def physical(found, refuges, roads, box, ground, *, pavement, exclusions=(), obstacles=None, forks_out=None):
    """One compact, raised island on a continuous, clear gap between actual directed carriageways."""
    if not pavement or not roundabouts.enabled():
        return []
    rings = [ring for ring in found if ring.get('round')]
    pairs = list(_pairs(_arms(roads, rings, box))) if rings else []
    if not pairs:
        return []

    from collections import Counter

    from streetfront import _green_overlap, _walls

    outgoing = Counter(pair[3] for pair in pairs)
    mapped = {r['fid'] for r in refuges}
    covered = [np.asarray(r['outline'])[:, :2] for r in refuges]
    covered.extend(np.asarray(item['poly'])[:, :2] for item in rings)
    covered.extend(np.asarray(ring)[:, :2] for ring in exclusions if len(ring) >= 3)
    result = []
    for fid, half, incoming, other, other_half, opposite in pairs:
        if outgoing[other] != 1:
            continue
        end = furniture._arclen(incoming)[-1] - 4.
        stations = np.arange(4., end, ISLAND_STEP_M)
        if len(stations) < 2:
            continue
        centre, headings, normal, gap, facing = _gap_samples(incoming, opposite, half, other_half, stations)
        if forks_out is not None and np.any(facing & (gap >= .6)) and np.min(gap + half + other_half) >= -.15:
            fork = signplacement.ring_of(np.vstack((incoming[:, :2], opposite[:, :2])))
            if fork is not None:
                forks_out.append(fork)
        if fid in mapped or other in mapped:
            continue
        width = np.clip(gap / 2. - ISLAND_MARGIN_M, ISLAND_W_MIN_M / 2., ISLAND_W_MAX_M / 2.)
        good = facing & (gap >= ISLAND_W_MIN_M + 2.*ISLAND_MARGIN_M) & (gap <= 8.)
        good = good[:-1] & good[1:] & (dnp.vecdot(headings[:-1], headings[1:]) >= .90)
        if not good.any():
            continue
        a, b = _outline(centre, normal, width)
        strips = np.stack((a[:-1], a[1:], b[1:], b[:-1]), axis=1)
        tests = np.flatnonzero(good)
        limits = np.r_[strips[tests].min(axis=(0, 1)), strips[tests].max(axis=(0, 1))]
        # The rendered road can miter up to twice its half width.
        ribbons = [(np.asarray(half) + .12, line) for half, line in pavement
                   if len(line) >= 2 and _intersects_box(line[:, :2], limits, 2.*float(np.max(half)) + .24)]
        blocked = signplacement.pavement(ribbons).rings
        near = [r for r in (*blocked, *covered) if _intersects_box(r, limits)]
        walls = _walls(near) if near else None
        if near:
            good[tests] &= ~_green_overlap(strips[tests], near, walls)
        start, end = np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2).T
        choices = sorted(zip(start, end), key=lambda run: (-(run[1]-run[0]), run[0]))
        for i, j in choices:
            if stations[j] - stations[i] < ISLAND_MIN_M:
                break
            j = min(j, i + int(ISLAND_MAX_M / ISLAND_STEP_M))
            here = slice(i, j + 1)
            widths = width[here].copy()
            widths[[0, -1]] = np.maximum(.46, widths[[0, -1]] * .68)
            left, right = _outline(centre[here], normal[here], widths)
            xy = np.vstack((right, left[::-1]))
            # A neighbouring tile may own the marker, while the older
            # sign-only nose search also sees this approach from this tile.
            if not _intersects_box(xy, box, MAX_ARM_M):
                continue
            if near and _green_overlap(xy[None], near, walls)[0]:
                continue
            if obstacles is not None:
                for k in obstacles._near(xy.min(0), xy.max(0)):
                    obstacle = obstacles.rings[k]
                    if _green_overlap(xy[None], [obstacle], _walls([obstacle]))[0]:
                        break
                else:
                    obstacle = None
                if obstacle is not None:
                    continue
            mark = i + 1
            probes = np.vstack((xy, centre[mark]))
            z = np.broadcast_to(ground(*probes.T), len(probes))
            if not np.isfinite(z).all() or np.ptp(z) > 1.25:
                continue
            area = signplacement.cross(xy, np.roll(xy, -1, axis=0)).sum()
            if area < 0.:
                xy, z = xy[::-1], np.r_[z[-2::-1], z[-1]]
            p = np.r_[centre[mark], z[-1] + roundabouts.SPLIT_CURB_H + roundabouts.SPLIT_CURB_W*.015]
            result.append(dict(outline=np.column_stack((xy, z[:-1])), fid=fid, marker=(p, headings[mark]), paired=True))
            covered.append(xy)
            break
    return result


def trim_verges(chunks, walks, raised, ring_curbs, approach_ids, joins, pavement, box, *, verge, tracks, forks=()):
    """Keep full-width soft strips off raised surfaces and mapped paved junctions."""
    from frontage_geometry import Coverage
    from roads import densify
    import sidewalks
    import signroads

    def coverage(rings):
        mask = Coverage(np.asarray(box) + [-5., -5., 5., 5.])
        for ring in rings:
            if _intersects_box(np.asarray(ring), box, 5.):
                mask.reserve(ring)
        return mask

    protected = [np.asarray(row['outline'])[:, :2] for row in raised]
    protected.extend(np.asarray(ring)[:, :2] for ring in ring_curbs)
    near_mouth = None
    for walk in walks:
        if 'disc' in walk:
            continue
        if walk.get('fid') in approach_ids or walk.get('fid') == 'ringcurb':
            protected.extend(sidewalks._slab_quads(*sidewalks._slab_edges(walk)))
        elif walk.get('mapped') and pavement:
            if near_mouth is None:
                ribbons = [(np.asarray(half) + 6., line) for half, line in pavement]
                near_mouth = coverage(signplacement.pavement(ribbons).rings)
            protected.extend(q for q in sidewalks._slab_quads(*sidewalks._slab_edges(walk))
                             if near_mouth.overlaps_any(q))
    protected.extend(np.asarray(c['fill'])[:, :2] for c in joins if c.get('fill') is not None)
    soft = [c for c in chunks if c['m'] in tracks and len(c.get('n', ())) >= 2]
    if not (protected or forks or soft and pavement):
        return chunks

    verges = coverage([*protected, *forks])
    dirt = None
    if soft:
        dirt = coverage([*protected, *signplacement.pavement(pavement).rings])

    result = []
    for chunk in chunks:
        material = chunk['m']
        mask = dirt if material in tracks else verges if material in verge else None
        if mask is None or len(chunk.get('n', ())) < 2:
            result.append(chunk)
            continue
        line = np.asarray(chunk['n'], float)
        width = float(chunk['w'])
        if width <= 0. or not mask.overlaps_any(signroads.polygon(line, width)):
            result.append(chunk)
            continue
        samples = densify(line, spacing=.75)
        path = signroads.polygon(samples, width)[:-1]
        left, right = path[:len(samples)], path[len(samples):][::-1]
        spans = sidewalks._slab_quads(left, right)
        open_ = np.array([not mask.overlaps_any(q) for q in spans])
        sections = np.flatnonzero(np.diff(np.r_[False, open_, False])).reshape(-1, 2)
        arc = furniture._arclen(samples)
        for first, last in sections:
            run = np.round(samples[first:last + 1], 3)
            # Re-check the square ends and miters after a cut. The new end
            # normals may reach just past the excluded segment on a bend.
            if mask.overlaps_any(signroads.polygon(run, width)):
                first, last = first + 1, last - 1
                run = np.round(samples[first:last + 1], 3)
            if last <= first or arc[last] - arc[first] < .18 or mask.overlaps_any(signroads.polygon(run, width)):
                continue
            row = dict(chunk, n=run.tolist())
            if 's0' in chunk and 's1' in chunk:
                station = chunk['s0'] + arc[[first, last]] * ((chunk['s1'] - chunk['s0']) / arc[-1])
                row.update(s0=round(float(station[0]), 3), s1=round(float(station[1]), 3))
            result.append(row)
    return result


def placements(found, refuges, roads, box, *, obstacles=None, decks=(), pavement_rings=()):
    """Return physical noses near the owning tile, before overlap/deduplication at its seam."""
    if not roundabouts.enabled():
        return []
    rings = [ring for ring in found if ring.get('round')]
    if not rings:
        return []
    noses = list(_noses(roads, rings, box))
    if not noses and not any('marker' in refuge for refuge in refuges):
        return []
    from roads import _blocker_segments
    from streetfront import _road_overlap

    pavement = [(fid, spec.width/2+.15, line) for fid, spec, line, _ in roads if len(line) > 1]
    pavement.extend((None, deck[1]+.15, deck[0]) for deck in decks)
    bounds = np.asarray([[*(path[:, :2].min(0)-half), *(path[:, :2].max(0)+half)]
                         for _, half, path in pavement]).reshape(-1, 4)
    placed, used = [], set()
    occupied_surface = None

    def add(fid, point, travel, z, refuge=False):
        if fid in used or any(dnp.norm(point-q) < SEP_M for q, _, _ in placed):
            return
        a, _, b = signplacement.span(point, travel, WIDTH+.12)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        nearby = np.flatnonzero(np.all(bounds[:, :2] <= hi, axis=1) & np.all(bounds[:, 2:] >= lo, axis=1))
        blockers = [(pavement[i][2], pavement[i][1]) for i in nearby if not refuge or pavement[i][0] != fid]
        if blockers and _road_overlap(np.array([[a, b]]), _blocker_segments(blockers))[0]:
            return
        if not refuge and occupied_surface is not None and not occupied_surface.visible(a, b, .08):
            return
        if obstacles is not None and not obstacles.post(point, travel, WIDTH, [point-travel*8.]):
            return
        used.add(fid)
        placed.append((point, travel, z))

    for refuge in refuges:
        if 'marker' in refuge:
            point, travel = refuge['marker']
            add(refuge['fid'], point[:2], travel, point[2], refuge=not refuge.get('paired'))
    for fid, point, travel in noses:
        if fid not in used and occupied_surface is None:
            occupied_surface = signplacement.pavement([], rings=pavement_rings)
        add(fid, point, travel, None)
    return [(p, d, z) for p, d, z in placed if _near(p, box)]

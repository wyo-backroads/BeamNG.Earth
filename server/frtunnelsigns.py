"""French C111/C112 signs at the mouths of profiled road tunnels."""
from dataclasses import dataclass
import math

import numpy as np

import dmath
import dnp
import frlocaldirections as local
import frroadmesh
import furniture
import geotiles
import signmesh as sm
import signplacement


# IISR, 5e partie, art. 75-1. C111 is required for tunnels over 300 m.
MIN_LENGTH_M = 300.
HALO_M = 38.
JOINT_M = 2.
STATIONS = (6., 10., 15., 21., 28.)
HIGHWAYS = frozenset(('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential'))


def _stroke(fill, start, end, wide, colour, layer):
    a, b = np.asarray(start), np.asarray(end)
    d = b-a
    across = np.array([-d[1], d[0]])*(wide/2)/math.hypot(*d)
    fill((a-across, b-across, b+across, a+across), colour, layer)


def draw_face(mesh, code, *, size=1., centre_z=2.3):
    """Draw the white masonry portal, with the red exit slash for C112."""
    frroadmesh.board(mesh, size, size, centre_z, sm.BLUE, sm.WHITE, r=.039*size)

    def ink(points, colour, layer=0):
        y = frroadmesh.LETTERING_Y - layer*sm.PRINT_GAP_M
        mesh.face(sm.print_ink(colour), [(x*size, y, centre_z+z*size) for x, z in points])

    ink(((-.352, -.298), (.352, -.298), (.352, -.03), (.291, .115), (.178, .267),
         (-.178, .267), (-.291, .115), (-.352, -.03)), sm.WHITE)
    spring = -.105
    opening = [(-.166, -.30), (.166, -.30)]
    for i in range(25):
        angle = i*math.pi/24
        opening.append((.166*dmath.cos(angle), spring+.244*dmath.sin(angle)))
    ink(opening, sm.BLUE, 1)
    for degrees in (32., 61., 90., 119., 148.):
        angle = math.radians(degrees)
        a = (.164*dmath.cos(angle), spring+.239*dmath.sin(angle))
        b = (.382*dmath.cos(angle), spring+.437*dmath.sin(angle))
        if b[1] > .272:
            x = a[0]+(b[0]-a[0])*(.272-a[1])/(b[1]-a[1])
            b = (x, .272)
        _stroke(ink, a, b, .011, sm.BLUE, 2)
    for h in (-.264, -.187):
        for s in (-1., 1.):
            x0, x1 = sorted((s*.163, s*.354))
            ink(((x0, h-.006), (x1, h-.006), (x1, h+.006), (x0, h+.006)), sm.BLUE, 2)
    if code == 'C112':
        _stroke(ink, (-.405, -.405), (.405, .405), .081, sm.RED, 3)


def _length_plate(mesh, length, centre_z, width):
    frroadmesh.board(mesh, width, .253, centre_z, sm.WHITE, sm.BLACK, r=.032)
    rounded = int(10*round(length/10.))
    metres = f'{rounded} m' if rounded < 1000 else f'{rounded/1000:.2f}'.rstrip('0').rstrip('.').replace('.', ',')+' km'
    frroadmesh.lettering(mesh, metres, centre_z, .143, width-.22, mixed=True)
    y = frroadmesh.LETTERING_Y
    for x in (-width/2+.068, width/2-.068):
        mesh.face(sm.print_ink(sm.BLACK), [(x-.022, y, centre_z+.025), (x+.022, y, centre_z+.025),
                                         (x, y, centre_z+.066)])
        mesh.face(sm.print_ink(sm.BLACK), [(x-.007, y, centre_z-.067), (x+.007, y, centre_z-.067),
                                         (x+.007, y, centre_z+.028), (x-.007, y, centre_z+.028)])


def draw(mesh, pos, travel, code, size=1., length=None):
    """Place the sign, with the M2 length plaque on a measured entrance."""
    mesh.transform(pos, travel)
    c = 1.74+size/2
    with_length = code == 'C111' and length is not None
    if with_length:
        _length_plate(mesh, length, 1.85, max(.68, size*.80))
        c += .273
    draw_face(mesh, code, size=size, centre_z=c)
    top = c+size/2-.051
    mesh.box(sm.METAL, (0., .054, (top-.20)/2), (.038, .034, (top+.20)/2))


def section_lengths(parts):
    """Measure continuously covered, unbranched sections between two true mouths.

    Each row is (sub-part ID, xyz, (start mouth, end mouth)). A daylight gap
    starts a new section, so it cannot inflate the signed length.
    """
    rows = {fid: (points, mouths) for fid, points, mouths in parts
            if len(points) >= 2 and np.isfinite(points).all()}
    joints = [(fid, end, xyz[-1 if end else 0]) for fid, (xyz, mouths) in rows.items()
              for end in (0, 1) if not mouths[end]]
    adjacency = {fid: [] for fid in rows}
    unresolved = set()
    for fid, _, point in joints:
        close = [other for other, _, q in joints if other != fid and (
            dnp.norm(q[:2]-point[:2]) <= JOINT_M and abs(q[2]-point[2]) <= 1.25)]
        # Overture can give the same centreline twice at a map-cell seam.
        # An internal join within one solved part takes precedence over its copy.
        parent = fid.rpartition('#')[0]
        own = [other for other in close if parent and other.rpartition('#')[0] == parent]
        if own:
            close = own
        if len(close) == 1:
            adjacency[fid].append(close[0])
        else:
            unresolved.add(fid)
    lengths, visited = {}, set()
    for fid in rows:
        if fid in visited:
            continue
        group, pending = set(), [fid]
        while pending:
            part = pending.pop()
            if part in group:
                continue
            group.add(part)
            pending.extend(adjacency[part])
        visited.update(group)
        if group & unresolved or sum(sum(rows[part][1]) for part in group) != 2:
            continue
        length = math.fsum(float(furniture._arclen(rows[part][0])[-1]) for part in sorted(group))
        lengths.update((part, length) for part in group)
    return lengths


@dataclass(frozen=True)
class Portal:
    ident: str
    point: np.ndarray
    outward: np.ndarray
    spec: object
    entry: bool
    exit: bool
    length: float


def _portals(tunnels, cells, box):
    x0, y0, x1, y1 = box
    within = (x0-HALO_M, y0-HALO_M, x1+HALO_M, y1+HALO_M)
    parts = tunnels.parts(cells, within)
    measures = getattr(tunnels, 'signed_length', None)
    unique = []
    for fid, spec, xy, z, _ in sorted(parts, key=lambda row: row[0]):
        if (spec.cls not in HIGHWAYS or spec.kind not in ('paved', 'cobble')
                or len(xy) < 2 or not np.isfinite(z).all()):
            continue
        mouths = tunnels.mouth(fid)
        if not any(mouths):
            continue
        xyz = np.c_[xy, z]
        length = measures(fid) if measures is not None else None
        if length is None and all(mouths):
            length = float(furniture._arclen(xyz)[-1])
        if length is None or length <= MIN_LENGTH_M:
            continue
        for sense, mouth, points in ((1, mouths[0], xyz), (-1, mouths[1], xyz[::-1])):
            if not mouth or not local._near_box(box, points[0], HALO_M):
                continue
            p, _ = furniture._at(points, np.array([12.]))
            outward = points[0, :2]-p[0, :2]
            norm = math.hypot(*outward)
            if norm < 1.:
                continue
            entry = not spec.oneway or spec.dir == sense
            exit_ = not spec.oneway or spec.dir == -sense
            if not (entry or exit_):
                continue
            axis = outward/norm
            if any(item.entry == entry and item.exit == exit_ and abs(item.point[2]-points[0, 2]) <= 1.
                   and dnp.norm(item.point[:2]-points[0, :2]) <= 1.8 and dnp.dot(item.outward, axis) >= .94
                   for item in unique):
                continue
            portal = Portal(f'{fid}/{sense}', points[0], axis, spec, entry, exit_, length)
            unique.append(portal)
            yield portal


def _approach(portal, rows, entry):
    ranked = []
    mouth, outward = portal.point, portal.outward
    for fid, spec, line, lo, hi in rows:
        if np.any(mouth[:2] < lo-4.) or np.any(mouth[:2] > hi+4.):
            continue
        station, = furniture._project(line, mouth[None, :2])
        (near,), (axis,) = furniture._at(line, np.array([station]))
        delta = mouth-near
        reach = float(dnp.norm(delta[:2]))
        alignment = float(dnp.dot(outward, axis))
        sense = 1 if alignment > 0. else -1
        lateral = abs(dnp.dot(delta[:2], local._right(outward)))
        if reach > 4. or lateral > 2.5 or abs(delta[2]) > 2.25 or abs(alignment) < .70:
            continue
        if spec.oneway and spec.dir != (-sense if entry else sense):
            continue
        total = float(furniture._arclen(line)[-1])
        if (total-station if sense > 0 else station) < STATIONS[0]:
            continue
        ranked.append((reach, 0 if portal.spec.cls == spec.cls else 1, str(fid),
                       line, sense, float(station), total, spec.width))
    return min(ranked, default=None, key=lambda item: item[:3])


def add(tunnels, cells, roads, box, mesh, *, country_at, ground=None, obstacles=None,
        decks=(), guardrails=(), pavement_rings=(), occupied=()):
    """Emit one entrance or exit sign per carriageway at the ground approach."""
    portals = list(_portals(tunnels, cells, box))
    if not portals:
        return []
    if open_parts := getattr(tunnels, 'open_parts', None):
        x0, y0, x1, y1 = box
        near = (x0-HALO_M, y0-HALO_M, x1+HALO_M, y1+HALO_M)
        roads = [*roads, *((fid, spec, np.c_[xy, z], lon) for fid, spec, xy, z, lon in open_parts(cells, near)
                           if np.isfinite(z).all())]
    rows = [(fid, spec, line, line[:, :2].min(0), line[:, :2].max(0)) for fid, spec, line, _ in roads
            if len(line) > 1 and spec.kind in ('paved', 'cobble')]
    pavement = signplacement.pavement([(sp.width/2, line) for _, sp, line, *_ in rows]
                                      + [(half, line) for line, half in decks], rings=pavement_rings)
    clear = local.Clearance(box, lambda x, y, z: country_at(x, y, z) == 'FR', pavement,
                            obstacles or signplacement.Context(ground=ground), local.barrier_context(guardrails),
                            [(np.asarray(p)[:2], 3.4, None) for p in occupied])
    result = []
    for portal in portals:
        for entry, use, code in ((True, portal.entry, 'C111'), (False, portal.exit, 'C112')):
            if not use or (hit := _approach(portal, rows, entry)) is None:
                continue
            _, _, _, line, sense, at, total, width = hit
            size = 1.06 if portal.spec.cls in ('trunk', 'motorway') else .83
            road_sign = (-1 if entry else 1)*sense
            half = width/2
            first, axes = furniture._at(line, np.array([at+sense*STATIONS[0]]))
            nominal = first[0, :2]+local._right(axes[0]*road_sign)*(half+1.20)
            if not geotiles.box_owns(box, *nominal):
                continue
            found = None
            for distance in STATIONS:
                station = at+sense*distance
                if not 0. <= station <= total:
                    continue
                p, axes = furniture._at(line, np.clip(station-road_sign*np.array([0., 12., 25.]), 0., total))
                if dnp.dot(p[0, :2]-portal.point[:2], portal.outward) <= 1.:
                    continue
                travel = axes[0]*road_sign
                for lateral in (1.20, 2.05, 3.35, 4.45):
                    q = p[0, :2]+local._right(travel)*(half+lateral)
                    if not clear.face(q, p[0, 2], travel, size, p[1:, :2]):
                        continue
                    z = clear.obstacles.z(q, p[0, 2])
                    if math.isfinite(z) and abs(z-p[0, 2]) <= 2.:
                        found = q, z, travel
                        break
                if found is not None:
                    break
            if found is None:
                continue
            q, z, travel = found
            p = (*map(float, q), float(z))
            draw(mesh, p, travel, code, size, portal.length if entry else None)
            clear.occupied.append((q, 3.4, None))
            result.append({'kind': 'fr-tunnel-sign', 'id': portal.ident+'/'+code, 'code': code,
                           'pos': list(p), 'into': travel.tolist(), 'length_m': round(portal.length)})
    return result

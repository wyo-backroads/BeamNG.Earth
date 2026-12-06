"""French kilometre reference markers placed from surveyed and mapped anchors."""

from collections import defaultdict
from functools import lru_cache
import hashlib
import io
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

import dnp
import exitsigns
import frroadmesh
import frrouterefs
import geotiles
import signmesh
import signplacement


DATA = Path(__file__).with_name('data') / 'fr_kilometre_markers.npz'
VERSION = 'fr-kilometre-markers-1'
GRID = 1_000_000
MAPPED_HALO_M = 90.
WIDTH = .46
PREFIXES = frozenset('ACDMNT')
CLASSES = {
    'A': frozenset(('motorway',)),
    'N': frozenset(('trunk', 'primary', 'secondary')),
    'D': frozenset(('trunk', 'primary', 'secondary', 'tertiary', 'unclassified')),
    'M': frozenset(('trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential')),
    'T': frozenset(('trunk', 'primary', 'secondary', 'tertiary')),
    'C': frozenset(('secondary', 'tertiary', 'unclassified', 'residential')),
}
ROAD_CLASSES = frozenset().union(*CLASSES.values())
SOURCES = ('IGN BD TOPO valid point de repère', 'OpenStreetMap milestone')
CROWN = {'A': signmesh.RED, 'N': signmesh.RED, 'D': signmesh.YELLOW, 'M': signmesh.CYAN_ROUTE,
         'T': signmesh.CYAN_ROUTE, 'C': signmesh.WHITE}
POINT_DTYPE = np.dtype([('lon', '<i4'), ('lat', '<i4'), ('route', '<u2'), ('km', '<u2'),
                        ('node', '<i8'), ('heading', '<i2')])


class Marker(NamedTuple):
    lon: int
    lat: int
    route: str
    km: int
    node: int = 0
    heading: int = -1


class Placement(NamedTuple):
    row: Marker
    base: np.ndarray
    travel: np.ndarray
    support: str
    bottom: float
    owned: bool


def route_ref(value):
    """Canonical comparison form for a road's own local numbering system."""
    parsed = frrouterefs.parse(value, PREFIXES)
    if parsed is None:
        return ''
    prefix, number = parsed
    return prefix + (number.lstrip('0') or '0')


@lru_cache(maxsize=1)
def _load():
    try:
        raw = DATA.read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as packet:
            if int(packet['version']) == 1:
                keys, offsets = packet['cells'], packet['offsets']
                grid = {tuple(map(int, key)): slice(int(a), int(b)) for key, a, b in zip(keys, offsets, offsets[1:])}
                return hashlib.sha256(raw).hexdigest()[:16], grid, tuple(map(str, packet['routes'])), packet['points']
    except (OSError, EOFError, KeyError, TypeError, ValueError):
        pass
    return 'no-reference-points', {}, (), np.empty(0, dtype=POINT_DTYPE)


def signature():
    return VERSION + ':' + _load()[0]


def nearby(frame, box, halo=MAPPED_HALO_M):
    """Load only spatial cells overlapping the tile and its priority halo."""
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-halo, x1+halo, x0-halo, x1+halo]),
                                       np.array([y0-halo, y0-halo, y1+halo, y1+halo]), 0.)
    lo, la = math.floor(lon.min()*1e7), math.floor(lat.min()*1e7)
    hi, ha = math.ceil(lon.max()*1e7), math.ceil(lat.max()*1e7)
    if hi < -60_000_000 or lo > 101_000_000 or ha < 410_000_000 or la > 515_000_000:
        return []
    _, grid, refs, points = _load()
    return [Marker(int(row['lon']), int(row['lat']), refs[row['route']], int(row['km']), int(row['node']),
                   int(row['heading'])) for x in range(lo//GRID, hi//GRID+1) for y in range(la//GRID, ha//GRID+1)
            for row in points[grid.get((x, y), slice(0, 0))]
            if lo <= row['lon'] <= hi and la <= row['lat'] <= ha]


def eligible(spec):
    return (spec.cls in ROAD_CLASSES and spec.kind == 'paved' and not spec.link and spec.width >= 4.5
            and (not spec.oneway or bool(spec.dir)))


def bridge_roads(parts):
    return [(fid, spec, np.c_[xy, z], lon) for fid, spec, xy, z, lon in parts
            if eligible(spec) and len(xy) >= 2]


def road_refs(network, sources, layers=()):
    """Read physical road references and memberships on the rendered pieces."""
    from frrouteinfo import SECTION, _memberships, _refs, _value

    wanted = {}
    for fid, spec, *_ in network:
        if fid not in sources or not eligible(spec):
            continue
        section = SECTION.fullmatch(fid)
        if section:
            parent, a, b = section.groups()
            wanted[fid] = parent, int(a)/1e9, int(b)/1e9
        else:
            wanted[fid] = fid, 0., 1.
    memberships = _memberships(layers, {key[0] for key in wanted.values()})
    refs = {}
    for fid, (parent, first, last) in wanted.items():
        feats, index, _ = sources[fid]
        raw = (_value(feats, index, 'osm_ref') or _value(feats, index, 'ref')).split(';')
        raw += _refs(memberships.get(parent, ()), first, last)
        refs[fid] = frozenset(ref for item in raw if (ref := route_ref(item)))
    return refs


def _point(frame, row):
    return np.asarray(frame.geodetic_to_enu(row.lat*1e-7, row.lon*1e-7, 0.))[:2]


def suppressed_legacy(frame, legacy, mapped):
    """Keep the photographed assembly and the existing surveyed motorway grid."""
    import frmotorwaymarkers

    points = defaultdict(list)
    for row in mapped:
        if row.node and row.route.startswith('A'):
            points[row.route, row.km].append(_point(frame, row))
    return {tuple(row) for row in legacy if tuple(row) != frmotorwaymarkers.ARDIERE_OSM_PR
            and any(dnp.norm(p - _point(frame, Marker(*row))) <= MAPPED_HALO_M
                    for p in points.get((route_ref(row[2]), row[3]), ()))}


def _matches(point, row, roads, decks, refs, rings):
    centres = []
    competing = float('inf')
    heading = None if row.heading < 0 else np.r_[math.sin(math.radians(row.heading)), math.cos(math.radians(row.heading))]
    for on_deck, network in ((False, roads), (True, decks)):
        for fid, spec, line, lon in network:
            if (fid in rings or spec.cls not in CLASSES[row.route[0]] or not eligible(spec) or len(line) < 2):
                continue
            known = refs.get(fid, ())
            near = exitsigns._nearest(point, [(fid, spec, line, lon)])
            distance, _, _, _, i, t, xy, axis = near
            if known and row.route not in known:
                competing = min(competing, distance)
                continue
            limit = min(18., spec.width/2 + 9.) if row.node or known else 5.
            if distance > limit or abs(dnp.dot(point-xy, axis)) > 2.25:
                continue
            level = (1.-t)*line[i, 2] + t*line[i+1, 2]
            if not np.isfinite(level):
                continue
            travel = axis*(spec.dir or 1)
            if spec.oneway and heading is not None and dnp.dot(travel, heading) < .60:
                continue
            right = np.array([travel[1], -travel[0]])
            # A mapped point beside the carriageway identifies its physical side.
            # Reference-only points mount on the usual right shoulder.
            across = dnp.dot(point-xy, right)
            side = -1 if row.node and across < -2.5 else 1
            centres.append((distance, str(fid), on_deck, xy, travel, right, level, spec.width/2, side, bool(known)))
    centres.sort(key=lambda match: (not match[-1], match[0], match[1], match[2]))
    if not centres:
        return None
    best = centres[0]
    for alternate in centres[1:]:
        if alternate[-1] != best[-1] or alternate[0]-best[0] > 1.1:
            continue
        # A clipped copy at a seam is equivalent to the same piece arriving
        # from the adjacent tile. A crossing, another level or another lane is not.
        if (dnp.norm(alternate[3] - best[3]) > .55 or abs(alternate[6]-best[6]) > .45
                or abs(dnp.dot(alternate[4], best[4])) < .96):
            return None
    if not best[-1] and not row.node:
        # Numbered agency points without a surviving road reference are only
        # supported by a close, unambiguous local carriageway.
        if best[0] > 4. or len(centres) > 1 or competing < best[0]+2.:
            return None
    return best


def _ground_mount(match, french, pavement, obstacles, rails, occupied):
    _, _, _, xy, travel, right, level, half, side, _ = match
    for offset in (.65, 1.05, 1.55, 2.25, 3.15):
        q = xy + side * right * (half+offset)
        a, _, b = signplacement.span(q, travel, WIDTH)
        if (not french(*q, level) or not pavement.visible(a, b, .2) or not rails.clear(q, .16)
                or any(dnp.norm(q - np.asarray(old)[:2]) < 1.3 for old in occupied)
                or not obstacles.post(q, travel, WIDTH, [xy-travel*16.])):
            continue
        z = obstacles.z(q, level)
        if np.isfinite(z) and abs(z-level) <= 1.45:
            return np.r_[q, z], 'shoulder-post', .24
    return None


def _bridge_mount(match, bridge, parapets, lowered, french, occupied):
    import frbridgedecor

    _, fid, _, xy, travel, _, level, half, side, _ = match
    mount = frbridgedecor._parapet(xy, travel, level, half, parapets, lowered, side)
    if mount is None:
        return None
    edge, normal, clearance = mount
    edge = edge.copy()
    edge[:2] -= normal*.07
    if (french(*edge) and frbridgedecor._outside(edge[:2], edge[2], WIDTH, travel, bridge, fid)
            and all(dnp.norm(edge[:2]-np.asarray(old)[:2]) >= 1.3 for old in occupied)):
        return edge, 'deck-parapet', clearance+.09
    return None


def plan(frame, box, data, roads, bridge, parapets, lowered, french, pavement, obstacles, rails,
         *, refs=None, rings=(), occupied=(), legacy=()):
    """Fit posted references only to suitable ground or solved deck geometry."""
    import frmotorwaymarkers

    origin = list(occupied)
    refs = refs or {}
    placed, mapped = [], defaultdict(list)
    points = [(row, point, geotiles.box_owns(box, *point)) for row in data if (point := _point(frame, row)) is not None]
    wanted = {(row.route, row.km) for row, _, own in points if own and not row.node}
    wanted.update((route_ref(row[2]), row[3]) for row in legacy)
    special = _point(frame, Marker(*frmotorwaymarkers.ARDIERE_OSM_PR))
    for row, point, owned in sorted(points, key=lambda state: (not state[0].node, state[0])):
        key = row.route, row.km
        if (not owned and not (row.node and key in wanted)) or not french(*point, 0.):
            continue
        if (key == ('A6', 411) and dnp.norm(point-special) <= MAPPED_HALO_M
                or not row.node and any(dnp.norm(point-p) <= MAPPED_HALO_M for p in mapped.get(key, ()))):
            continue
        match = _matches(point, row, roads, bridge, refs, rings)
        if match is None:
            continue
        if match[2]:
            mount = _bridge_mount(match, bridge, parapets, lowered, french, origin)
        else:
            mount = _ground_mount(match, french, pavement, obstacles, rails, origin)
        if mount is None:
            continue
        base, support, bottom = mount
        if row.node:
            mapped[key].append(point)
        origin.append(base)
        placed.append(Placement(row, base, match[4], support, bottom, owned))
    return placed


def draw(mesh, placed):
    records = []
    for row, base, travel, support, bottom, owned in placed:
        if not owned:
            continue
        route = f'{row.route[0]} {row.route[1:]}'
        frroadmesh.motorway_marker(mesh, base, travel, route, str(row.km), bottom, WIDTH, crown=CROWN[row.route[0]])
        ident = f'n{row.node}' if row.node else f'{row.route}/{row.km}/{row.lon},{row.lat}'
        records.append(dict(id=f'pr/{ident}', kind='motorway-pr' if row.route.startswith('A') else 'road-pr',
                            route=route, pr=row.km, name=f'{route} {row.km}', pos=base.tolist(), into=travel.tolist(),
                            source=SOURCES[bool(row.node)], support=support, inferred=not bool(row.node)))
    return records

"""French motorway reference markers and surveyed roadside assemblies."""

from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import dnp

import exitsigns
import frroadmesh
import furniture
import geotiles
import guardrails
import signmesh
import signplacement

DATA_PATH = Path(__file__).with_name("data") / "fr_motorway_markers.json.gz"
DATA_SHA256 = "c576d0263eef6124e9d6c475bcb22c3c774b142b895c27ced6ab2b7a61e2fa4c"
SIGNATURE = "fr-motorway-pr-3:" + DATA_SHA256
WIDTH = .43
GRID = 1_000_000
# The mapped milestone n14095607907 fixes the longitudinal station. Its pin
# is in the median. The photo places the plate and FM board on the outside
# of the northbound carriageway; that lateral mounting is reconstructed.
ARDIERE_IGN_PR = (47612655, 461123424, 'A 6', 411)
ARDIERE_OSM_PR = (47614110, 461126241, 'A 6', 411)
ARDIERE_NORTHBOUND = 177808035
RADIO_WIDTH = 1.08
# APRR documents the A6 as part of its concession network and 107.7 as its
# traffic-information frequency. These two station estimates use real RRN
# PRs, matched to open ground mainlines tagged operator=APRR in OSM. Neither
# local survey box contains a mapped radio board. The faces carry no plaque.
# https://voyage.aprr.fr/nos-autoroutes
# https://voyage.aprr.fr/autoroute-info/frequence-1077
INFERRED_RADIO = {
    (44174218, 473638204, 'A 6', 247): (94481953, (.821, -.571), 'lyon'),
    (48491485, 463835938, 'A 6', 379): (665333431, (.379, .926), 'paris'),
}


@lru_cache(maxsize=1)
def _catalogue():
    raw = DATA_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError("French motorway reference checksum mismatch")
    doc = json.loads(gzip.decompress(raw))
    if doc["format"] != 1:
        raise ValueError("Unsupported French motorway reference format")
    grid = defaultdict(list)
    for row in doc["rows"]:
        if tuple(row) == ARDIERE_IGN_PR:
            row = list(ARDIERE_OSM_PR)
        grid[row[0] // GRID, row[1] // GRID].append(row)
    return grid


def nearby(frame, box):
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(
        np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), np.zeros(4)
    )
    a, b = math.floor(min(lon) * 1e7), math.floor(min(lat) * 1e7)
    c, d = math.ceil(max(lon) * 1e7), math.ceil(max(lat) * 1e7)
    if c < -55_000_000 or a > 100_000_000 or d < 410_000_000 or b > 515_000_000:
        return []
    grid = _catalogue()
    return [
        row for x in range(a // GRID, c // GRID + 1) for y in range(b // GRID, d // GRID + 1)
        for row in grid.get((x, y), ())
        if a <= row[0] <= c and b <= row[1] <= d
    ]


def _median(highways, at):
    """Opposite ground mainlines must overlap abreast of the reference."""
    near = []
    for fid, spec, line, _ in highways:
        s = furniture._project(line, at[None, :2])
        points, tangents = furniture._at(line, s)
        q, tangent = points[0], tangents[0]
        delta = at[:2] - q[:2]
        if float(dnp.matmul(delta, delta)) <= 34.0**2 and abs(float(dnp.matmul(delta, tangent))) < 2.5:
            near.append((fid, q, tangent * spec.dir, spec.width / 2))
    pairs = []
    for (fa, a, ta, wa), (fb, b, tb, wb) in combinations(near, 2):
        cross = b[:2] - a[:2]
        gap = dnp.norm(cross) - wa - wb
        if not (-.25 <= gap <= 22.0 and abs(a[2] - b[2]) < 1.25
                and float(dnp.matmul(ta, tb)) < -.92 and abs(float(dnp.matmul(cross, ta))) < 3.2):
            continue
        # The median sits to the left of each carriageway on French motorways.
        if signplacement.cross(ta, cross) <= 0 or signplacement.cross(tb, -cross) <= 0:
            continue
        normal = cross / dnp.norm(cross)
        centre = (a + b) / 2
        centre[:2] += normal * (wa - wb) / 2
        distance = dnp.norm(centre[:2] - at[:2])
        if distance <= 22.0:
            pairs.append((distance, centre, ta, normal, gap, (fa, fb)))
    pairs.sort(key=lambda pair: pair[0])
    if not pairs:
        return None
    best = pairs[0]
    if any(p[0] - best[0] < 1.5 and dnp.norm(p[1][:2] - best[1][:2]) > 1.5 for p in pairs[1:]):
        return None
    return best[1:]


def _concrete(centre, travel, rows):
    """A bracket may sit on a parallel concrete module in a very narrow median."""
    for row in rows:
        if len(row) < 17 or int(row[0]) != guardrails.G_JERSEY:
            continue
        q = np.asarray(row[1:4], float)
        along = np.asarray(row[11:13], float)
        if abs(float(dnp.matmul(travel, along))) < .9:
            continue
        offset = float(dnp.matmul(centre[:2] - q[:2], along))
        q[:2] += along * offset
        if abs(offset) <= 1.40 and dnp.norm(q[:2] - centre[:2]) < .45:
            q[2] += row[6] + offset * row[13]
            return q
    return None


def _radio_board(mesh, base, travel, *, aprr=False):
    """CE22 white field with a thick blue ring and optional operator plaque."""
    mesh.transform(base, travel)
    metal, blue, white = signmesh.METAL, signmesh.BLUE, signmesh.WHITE
    y, z = frroadmesh.BOARD_FACE_Y, 2.78 if aprr else 2.43
    top = z + .25
    mesh.box(metal, (0., .058, top / 2), (.035, .035, top / 2))
    mesh.panel_body(RADIO_WIDTH, RADIO_WIDTH, z, .055, face_y=y, close_front=False)
    rings = [frroadmesh._outline(RADIO_WIDTH - 2 * pad, RADIO_WIDTH - 2 * pad, z, max(.02, .055-pad))
             for pad in (0., .018, .135)]
    for outer, inner, material in zip(rings, rings[1:], (metal, blue)):
        for i, a in enumerate(outer):
            j = (i + 1) % len(outer)
            mesh.face(material, [(x, y, height) for x, height in (a, outer[j], inner[j], inner[i])])
    mesh.face(white, [(x, y, height) for x, height in rings[-1]])
    frroadmesh.lettering(mesh, 'FM', z + .19, .213, .66)
    frroadmesh.lettering(mesh, '107.7', z - .14, .235, .71)

    if not aprr:
        return
    plaque_z = 2.02
    frroadmesh.board(mesh, .97, .32, plaque_z, white, edge=metal, r=.041)
    red = signmesh.print_ink(signmesh.RED)
    # Angular red ribbons beside the black italic operator legend.
    for stripe in (((-.37, -.075), (-.19, -.075), (-.166, -.036), (-.349, -.036)),
                   ((-.342, -.023), (-.159, -.023), (-.134, .016), (-.321, .016)),
                   ((-.314, .029), (-.127, .029), (-.098, .075), (-.289, .075))):
        mesh.face(red, [(x, y-signmesh.PRINT_GAP_M, plaque_z+h) for x, h in stripe])
    frroadmesh._italic_label(mesh, 'APRR', .126, plaque_z, .149, .50, 'black')


def _radio_station(highways, point, way_ids, way, direction):
    near = exitsigns._nearest(point[:2], [r for r in highways if way_ids.get(r[0]) == way])
    if near is None or near[0] > 19.:
        return None
    _, _, spec, line, k, t, xy, axis = near
    travel = axis * spec.dir
    if float(dnp.dot(travel, direction)) < .80 or abs(float(dnp.dot(point[:2] - xy, travel))) > 3.2:
        return None
    right = np.array([travel[1], -travel[0]])
    level = float(line[k, 2] * (1-t) + line[k+1, 2] * t)
    return xy, travel, right, level, spec.width / 2


def _shoulder_foundation(q, width, station, french, pavement, obstacles, rails):
    xy, travel, _, level, _ = station
    left, _, right = signplacement.span(q, travel, width)
    if (not french(*q, level) or not pavement.visible(left, right, .25) or not rails.clear(q, .18)
            or not obstacles.post(q, travel, width, [xy - travel * 23.])):
        return None
    z = obstacles.z(q, level)
    return np.r_[q, z] if math.isfinite(z) and abs(z-level) < 1.35 else None


def _ardiere_shoulder(highways, point, row, way_ids, french, mesh, pavement, obstacles, rails):
    station = _radio_station(highways, point, way_ids, ARDIERE_NORTHBOUND, (.35, .937))
    if station is None:
        return []
    xy, travel, right, _, half = station
    for offset in (.58, 1.08, 1.66, 2.28, 3.0):
        marker_xy = xy + right * (half + offset)
        marker = _shoulder_foundation(marker_xy, WIDTH, station, french, pavement, obstacles, rails)
        radio = _shoulder_foundation(marker_xy + right * .87, RADIO_WIDTH, station, french, pavement, obstacles, rails)
        if marker is None or radio is None or abs(marker[2] - radio[2]) > .54:
            continue
        lon, lat, route, pr = row
        frroadmesh.motorway_marker(mesh, marker, travel, route, str(pr), .21, WIDTH)
        _radio_board(mesh, radio, travel, aprr=True)
        return [
            dict(id=f'pr/A6/{pr}/{lon},{lat}', kind='motorway-pr', name=f'{route} {pr}', route=route, pr=pr,
                 pos=marker.tolist(), source='RRN 2026 and OpenStreetMap n14095607907', support='right-shoulder-post'),
            dict(id='radio/aprr/a6/411/north', kind='motorway-radio', name='FM 107.7 APRR', route=route,
                 pos=radio.tolist(), frequency_mhz=107.7, operator='APRR',
                 source='User reference photograph at the mapped PR 411 station', support='right-shoulder-post'),
        ]
    return []


def _inferred_radio(highways, roads, point, row, way_ids, french, mesh, pavement, obstacles, rails, occupied):
    way, direction, toward = INFERRED_RADIO[row]
    station = _radio_station(highways, point, way_ids, way, direction)
    if station is None:
        return None
    xy, travel, right, _, half = station
    ramp = exitsigns._nearest(xy, [r for r in roads if r[1].link])
    if ramp is not None and ramp[0] < 65.:
        return None
    for offset in (1.45, 2.0, 2.65, 3.35):
        q = xy + right * (half + offset)
        if any(dnp.norm(q - np.asarray(p)[:2]) < 14. for p in occupied):
            continue
        base = _shoulder_foundation(q, RADIO_WIDTH, station, french, pavement, obstacles, rails)
        if base is None:
            continue
        _, _, route, pr = row
        _radio_board(mesh, base, travel)
        return dict(id=f'radio/a6/{pr}/{toward}', kind='motorway-radio', name='FM 107.7', route=route,
                    pos=base.tolist(), frequency_mhz=107.7, inferred=True, support='right-shoulder-post',
                    source='Estimated from RRN 2026 reference point and APRR coverage on the mapped A6')
    return None


def add(frame, roads, box, french, mesh, pavement, obstacles, rails, guardrails_rows=(), decks=(), data=None,
        *, way_ids=None, occupied=()):
    highways = [
        r for r in roads if r[1].cls == "motorway" and r[1].kind == "paved"
        and r[1].oneway and r[1].dir and not r[1].link and len(r[2]) > 1
    ]
    if not highways:
        return []
    way_ids = way_ids or {}
    records = []
    for lon, lat, route, pr in nearby(frame, box) if data is None else data:
        at = np.asarray(frame.geodetic_to_enu(lat * 1e-7, lon * 1e-7, 0.))
        if not geotiles.box_owns(box, *at[:2]) or not french(*at):
            continue
        row = lon, lat, route, pr
        if row == ARDIERE_OSM_PR:
            records.extend(_ardiere_shoulder(highways, at, row, way_ids, french, mesh, pavement, obstacles, rails))
            continue
        if row in INFERRED_RADIO and (radio := _inferred_radio(
                highways, roads, at, row, way_ids, french, mesh, pavement, obstacles, rails, occupied)) is not None:
            records.append(radio)
        if len(highways) < 2:
            continue
        pair = _median(highways, at)
        if pair is None:
            continue
        centre, travel, normal, gap, carriageways = pair
        offsets = [s for s in (0., .42, -.42, .8, -.8) if abs(s) < gap / 2 - WIDTH / 2 - .15]
        ground_positions = [centre[:2] + normal * s for s in offsets]
        base = None
        for q in ground_positions:
            a, _, b = signplacement.span(q, travel, WIDTH)
            if not pavement.visible(a, b, .15) or not obstacles.visible(a, b, .14) or not rails.clear(q, .13):
                continue
            z = obstacles.z(q, centre[2])
            if abs(z - centre[2]) <= 1.25:
                base = np.r_[q, z]
                break
        mount = base is None
        if mount:
            base = _concrete(centre, travel, guardrails_rows)
            if base is None:
                continue
            a, _, b = signplacement.span(base, travel, WIDTH)
            # The two paved shoulders sometimes continue under the concrete.
            # The plate fits over that physical barrier. Other roads and decks
            # still need to clear its span.
            crossing = signplacement.pavement(
                [(sp.width / 2, line) for fid, sp, line, _ in roads if fid not in carriageways]
                + [(half, line) for line, half in decks]
            )
            if not crossing.visible(a, b, .15) or not obstacles.visible(a, b, .14):
                continue
        bottom = .15 if mount else max(.92, centre[2] - base[2] + .84)
        frroadmesh.motorway_marker(mesh, base, travel, route, str(pr), bottom, WIDTH)
        records.append({
            "id": f"pr/{route.replace(' ', '')}/{pr}/{lon},{lat}", "kind": "motorway-pr",
            "name": f"{route} {pr}", "route": route, "pr": pr, "pos": base.tolist(),
            "source": "RRN 2026", "support": "median-barrier" if mount else "median-post",
        })
    return records

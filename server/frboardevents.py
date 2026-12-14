"""French advisory signs. Both policies generate possible placements, never legal rules.

H32 uses existing, directed signed-destination plans and live connected arms.
C50 uses a sparse offline index of marked shared lanes, not cycle-path signs.
The common placement pass owns terrain, clearance, budgets and tile ownership.
"""
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np

import dnp
import frdestinations
import frlocaldirections as ld
import frroadmesh as fr
import frrouteinfo
import frrouterefs
import frscenery_signs as art
import furniture
import signmesh as sm
from signpanels import Event

DATA = Path(__file__).with_name('data') / 'fr_shared_routes.json'


@dataclass(frozen=True)
class SharePolicy:
    # Two-way minor roads with the marked shared-lane tag, each direction.
    enabled: bool = True
    width_m: float = 7.
    max_kmh: float = 80.
    offset_m: float = 12.


SHARED = SharePolicy()


@lru_cache(maxsize=1)
def _traces():
    try:
        raw = DATA.read_bytes()
        source = json.loads(raw)
        if source['format'] == 1:
            traces = {int(key): value for key, value in source['traces'].items()}
            return hashlib.sha256(raw).hexdigest()[:16], traces
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return 'none', {}


def version():
    return f'fr-boards-1-{_traces()[0]}-{SHARED}'


def _restricted(tags):
    return any(tags.get(k) for k in ('expressway', 'motorroad', 'roundabout_restricted')) or any(
        tags.get(k) in ('no', 'private', 'customers', 'delivery', 'destination')
        for k in ('access', 'motor_vehicle', 'vehicle', 'bicycle'))


def _shared(frame, roads, box, way_ids, route_tags, roundabouts, policy):
    traces = _traces()[1]
    found = {}
    for fid, sp, line, _ in roads:
        way = way_ids.get(fid)
        if way not in traces or fid in roundabouts:
            continue
        if (sp.cls not in ('tertiary', 'unclassified') or sp.kind != 'paved'
                or sp.link or sp.urban or sp.oneway or sp.median or len(line) < 2
                or not 3.5 <= sp.width <= policy.width_m or (sp.kmh and not 50 < sp.kmh <= policy.max_kmh)
                or (sp.lanes and sp.lanes > 2) or _restricted(route_tags.get(fid, {}))
                or way in frrouteinfo.expressways()):
            continue
        # Long uncut rural ways can appear in many tiles. Stop before
        # projection or clearance work outside the nominal anchor halo.
        if not ld._near_box(box, ld._xy(frame, traces[way][1]), policy.offset_m+25.):
            continue
        # Match the original physical axis as well as the ID. Reversing a
        # GERS feature or splitting it away from the anchor cannot move a sign.
        trace = np.array([ld._xy(frame, p) for p in traces[way]])
        s = furniture._project(line, trace)
        pts, _ = furniture._at(line, s)
        if (np.max(np.sum((pts[:, :2]-trace)**2, axis=1)) > 3.**2
                or not (np.all(np.diff(s) > 20.) or np.all(np.diff(s) < -20.))):
            continue
        length = furniture._arclen(line)[-1]
        if s[0] > s[2]:
            line = line[::-1]
            s = length-s
        found.setdefault(way, []).append((line, length, s[1], sp.width))
    for way, choices in sorted(found.items()):
        if len(choices) != 1:
            continue
        (line, length, at, width), = choices
        for sense, station in ((1, at), (-1, length-at)):
            if station >= policy.offset_m + 8:
                yield Event(f'share/{way}/{sense}', 'C50', line[::sense], station-policy.offset_m,
                            width, 'policy:osm:cycleway=shared_lane', shift=4.)


_WATER = re.compile(r'^(?:(?:LES|LE|MONTS ET) )?(?:LACS?|ETANGS?|PLAN D EAU) (?:DE|DES|DU|D) .+')
_LAND = re.compile(r'^(?:GORGES|PARC NATIONAL|PARC NATUREL REGIONAL|MASSIF|MONT|COL) (?:DE|DES|DU|D) .+')
_ART = {'castle': 'chateau', 'vineyard': 'vineyard', 'museum': 'heritage', 'monument': 'heritage'}


@lru_cache(maxsize=2048)
def _scene(name):
    key = frdestinations.key(name)
    if len(key.split()) < 2 or len(name) > 43:
        return None
    if _WATER.match(key):
        return 'lake'
    if _LAND.match(key):
        return 'mountain'
    return _ART.get(frdestinations.tourist_kind(name))


def _landmarks(panel):
    if (panel.get('source') in ('relation', 'road', 'reviewed') and panel.get('way')
            and not panel.get('legacy_priority')):
        for name in panel.get('names', ()):
            scene = _scene(name)
            if scene:
                yield name, scene


def _follow(panel, outlets, leave, graph):
    # The lower instruction must be a co-signed destination on the same
    # departure or its unique road reference, never the nearest town.
    others = {frdestinations.key(n) for arm, p in outlets if arm.key != leave.key for n in p['names']}
    for name in panel['names']:
        key = frdestinations.key(name)
        if (not _scene(name) and 3 <= len(name) <= 18 and key not in others
                and name[0].isupper() and not name.isupper() and not frdestinations.pictogram(name)
                and key not in ('AUTRES DIRECTIONS', 'TOUTES DIRECTIONS', 'CENTRE', 'CENTRE VILLE')):
            return name
    refs = frrouterefs.labels(panel.get('ref') or graph.route_tags.get(graph.ids[leave.part], {}).get('ref'))
    if len(refs) == 1 and refs[0].startswith(('D ', 'N ', 'M ')):
        for arm, p in outlets:
            if arm.key != leave.key and refs[0] in frrouterefs.labels(p.get('ref')):
                return ''
        return refs[0]
    return ''


def _confirmed_exit(frame, leave, panel, arms, ring):
    if leave.way == panel['way']:
        return True
    # A single mapped OSM turn can cross a later split. Only accept a
    # different feature ID for an explicit relation on an exact approach,
    # if no competing arm carries that ID and the surveyed outward point
    # lies on this branch well beyond the fork.
    if (ring or not panel.get('relation') or panel.get('source') != 'relation'
            or any(arm.way == panel['way'] for arm in arms)):
        return False
    target = ld._xy(frame, panel['out'])[None]
    s = furniture._project(leave.line, target)
    match, _ = furniture._at(leave.line, s)
    return s[0] >= 10. and np.sum((match[0, :2]-target[0])**2) < 1.5**2


def _rural_approach(graph, approach):
    # Keep the live width valid at the mounting point, including on a
    # preceding split. Stop at a real junction or change of road context.
    pieces, seen, reach = [], set(), 0.
    arm = approach
    for _ in range(8):
        sp = arm.spec
        if (arm.part in seen or sp.cls != approach.spec.cls or sp.link or sp.urban or sp.median
                or (sp.kmh and sp.kmh < 50.) or abs(approach.spec.width-sp.width) > .25
                or _restricted(graph.route_tags.get(graph.ids[arm.part], {}))):
            break
        seen.add(arm.part)
        pieces.append(arm.line[1:] if pieces and ld._length(pieces[-1][-1,:2]-arm.vertex[:2]) < .05 else arm.line)
        reach += furniture._arclen(arm.line)[-1]
        if reach >= 90.:
            break
        arm = ld._continuation(graph, arm, False, stop_at_junction=True)
        if arm is None:
            break
    return np.concatenate(pieces)[::-1] if pieces else None


def _tourist(frame, roads, way_ids, route_tags, local_plans, roundabouts):
    candidates = [p for p in local_plans if not p.get('exit_stack') and p.get('way')
                  and any(any(_landmarks(panel)) for panel in p['panels'])]
    if not candidates:
        return
    graph = ld.RoadGraph(roads, way_ids, roundabouts, route_tags)
    choices = []
    for plan in candidates:
        at = ld._xy(frame, plan['at'])
        ring = plan.get('junction') in ('roundabout', 'mini')
        arms = list(graph.arms(at, (2 if ring else 1)*ld.MATCH_M))
        approach = ld._match(arms, at, ld._xy(frame, plan['in']), plan['way'], False, exact=True)
        if approach is None:
            continue
        sp = approach.spec
        if sp.cls not in ld.THROUGH:
            continue
        line = _rural_approach(graph, approach)
        if line is None:
            continue
        station = furniture._arclen(line)[-1] - 62.
        if station < 10.:
            continue
        entries = [a for a in arms if a.ring and a.allows(True) and ld._connected(a, approach)]
        if ring != bool(entries) or len(entries) > 1:
            continue
        path, closed = ld._ring_path(graph, entries[0]) if entries else ([], False)
        if ring and not closed:
            continue
        outlets = list(ld._outlets(frame, graph, plan, at, arms, approach, path))
        travel = ld._incoming_direction(approach)
        for leave, panel in outlets:
            landmarks = list(_landmarks(panel))
            if (not landmarks or not _confirmed_exit(frame, leave, panel, arms, ring)
                    or leave.spec.link or leave.spec.cls not in ld.LOCAL
                    or _restricted(route_tags.get(graph.ids[leave.part], {}))):
                continue
            turn, _ = ld._turn(at, travel, leave, ring)
            follow = _follow(panel, outlets, leave, graph)
            if ring:
                # No straight arrow across a roundabout. Existing D42 owns
                # its diagram. Require a unique signed exit instruction.
                turn = ''
                if not follow:
                    continue
            elif not turn or any(a.key != leave.key and a.key != approach.key and a.allows(True)
                                 and ld._connected(a, approach) and ld._turn(at, travel, a, False)[0] == turn
                                 for a in arms):
                continue
            for name, scene in landmarks:
                if any(a.key != leave.key and name in p['names'] for a, p in outlets):
                    continue
                key = f'tourism/{plan["way"]}/{leave.way}/{plan["id"]}'
                value = dict(name=name, art=scene, follow=follow, turn=turn)
                source = 'destination:' + panel['source']
                rank = (ld.SOURCE_ORDER[panel['source']], frdestinations.key(name), key)
                event = Event(key, 'H32', line, station, sp.width, source, value=value, shift=6.)
                choices.append((rank, approach.way, at, event))
    used, sites = set(), []
    for _, way, at, event in sorted(choices, key=lambda row: row[0]):
        if way in used or any(np.sum((other-at)**2) < 180.**2 for other in sites):
            continue
        used.add(way)
        sites.append(at)
        yield event


def plans(frame, roads, box, *, cells, way_ids, route_tags, records, local_plans=(), roundabouts=(), policy=None):
    result = list(_tourist(frame, roads, way_ids, route_tags, local_plans, roundabouts))
    policy = SHARED if policy is None else policy
    if policy.enabled:
        result.extend(_shared(frame, roads, box, way_ids, route_tags, roundabouts, policy))
    return result


def dimensions(code, value):
    if code == 'C50':
        return 1., 1.415
    if code == 'H32':
        return 2.35, (2.13 if value.get('follow') else 1.70)
    raise ValueError(code)


def _lake(mesh, z):
    # Independent ochre headlands, two cream sails and ripples on brown film.
    cream = art._colour(mesh, art.CREAM)
    ochre = art._colour(mesh, art.OCHRE)
    def paint(ink, points):
        art._paint(mesh, ink, [(x, z+h) for x, h in points])
    paint(ochre, [(-1.,.38),(-1.,.65),(-.82,.70),(-.56,.59),(-.45,.62),(-.31,.57),(-.51,.39)])
    paint(ochre, [(1.,.43),(1.,.72),(.85,.74),(.59,.63),(.36,.65),(.12,.57),(.40,.53),(.71,.48)])
    for x, y, s in ((-.13,.22,.94), (.58,.32,.38)):
        for polygon in (((-.34,.11),(-.015,.74),(-.015,.11)),
                        ((.018,.62),(.24,.10),(.018,.10)),
                        ((-.40,.075),(.35,.075),(.22,0.),(-.30,0.))):
            paint(cream, [(x+a*s,y+b*s) for a,b in polygon])
    for x,h,w in ((-.27,.11,.55),(.56,.17,.43),(-.77,.28,.22),(.49,.06,.22)):
        paint(cream, [(x-w,h),(x,h+.026),(x+w,h),(x+.03,h-.012)])


def _heritage(mesh, z):
    # Pediment and colonnade for museum/monument legends.
    cream, ochre = art._colour(mesh, art.CREAM), art._colour(mesh, art.OCHRE)
    art._paint(mesh, cream, [(-.82,z+.65),(0.,z+.97),(.82,z+.65)])
    for i in range(-2,3):
        x=i*.28
        art._rect(mesh, cream, x-.07,x+.07,z+.20,z+.56)
        art._rect(mesh, ochre, x-.105,x+.105,z+.57,z+.62)
    for w, h in ((.88,.045),(.74,.12)):
        art._rect(mesh, ochre, -w,w,z+h,z+h+.055)


def _share(mesh, z):
    # A neutral local design and a separate legend, not the regulatory
    # motor-only or cycle-path symbol. The wording is original.
    fr.board(mesh, 1., 1., z+.2075, sm.BLUE, sm.WHITE)
    fr.board(mesh, 1., .37, z-.5225, sm.WHITE, sm.BLACK, r=.043)
    for h, text in ((-.46,'PARTAGEONS'),(-.582,'LA ROUTE')):
        fr.lettering(mesh, text, z+h, .092, .845)
    ink = sm.print_ink(sm.WHITE)
    def paint(points):
        art._paint(mesh, ink, [(x, z+.2075+h) for x,h in points])
    paint([(-.405,-.119),(-.405,.03),(-.375,.07),(-.323,.18),(-.132,.18),(-.080,.07),
           (-.05,.03),(-.05,-.119),(-.113,-.119),(-.113,-.073),(-.342,-.073),(-.342,-.119)])
    blue = sm.print_ink(sm.BLUE)
    y = art.ART_Y - sm.PRINT_GAP_M
    art._paint(mesh, blue, [(-.344,z+.274),(-.301,z+.356),(-.155,z+.356),(-.112,z+.274)], y)
    for x in (-.368,-.148):
        art._rect(mesh, blue, x,x+.061,z+.196,z+.229,y)
    # Side-on rider. Short ink segments make the bicycle legible at LOD.
    def circle(x,h,r):
        return [(x+r*dx,z+.2075+h+r*dz) for dx,dz in
                ((1,0),(.866,.5),(.5,.866),(0,1),(-.5,.866),(-.866,.5),
                 (-1,0),(-.866,-.5),(-.5,-.866),(0,-1),(.5,-.866),(.866,-.5))]
    for x in (.098,.337):
        inner, outer = circle(x,-.132,.069), circle(x,-.132,.094)
        for i in range(12):
            mesh.face(ink,[(a,art.ART_Y,b) for a,b in (inner[i-1],outer[i-1],outer[i],inner[i])])
    art._paint(mesh, ink, circle(.236,.206,.048))
    paint([(.102,.025),(.173,.133),(.218,.142),(.267,.066),(.326,.065),(.326,.032),
           (.25,.032),(.207,.077),(.17,.028),(.233,-.013),(.233,-.128),(.191,-.128),
           (.19,-.042),(.106,-.003)])
    paint([(.28,.011),(.307,.011),(.348,-.128),(.324,-.136)])
    paint([(.088,-.13),(.141,-.034),(.171,-.05),(.108,-.14)])


@lru_cache(maxsize=1)
def _share_template():
    template = sm.Mesh()
    _share(template, 0.)
    template.p = np.asarray(template.p)
    return template


def draw(mesh, code, value, centre_z):
    if code == 'C50':
        # A single immutable local frame for the national advisory design.
        # Transform a fresh vertex array and reuse the existing indexed faces.
        plate = copy(_share_template())
        plate.origin = mesh.origin
        plate.p = dnp.matmul(plate.p, mesh.axes) + mesh.offset + (0., 0., centre_z)
        if not mesh.append_mesh(plate):
            # Stage the complete panel. The caller rejects the whole support
            # if the final batch exceeds the per-tile vertex limit.
            _share(mesh, centre_z)
        return
    width, height = dimensions(code, value)
    base = centre_z + height/2 - 1.70
    fr.board(mesh, width, 1.70, base+.85, art._colour(mesh, art.BROWN), sm.WHITE)
    scene = value['art']
    if scene == 'lake':
        _lake(mesh, base+.55)
    elif scene == 'heritage':
        _heritage(mesh, base+.55)
    else:
        art._scenic_art(mesh, scene, width, base+.55)
    turn = value.get('turn')
    direction = 1 if turn == 'right' else -1
    if turn:
        fr._rural_arrow(mesh, .92*direction, base+.31, turn, sm.WHITE)
    span = 1.77 if turn else 2.10
    cap = .16
    rows = art._wrapped(value['name'], span, cap)
    while len(rows) > 2 and cap > .07:
        cap -= .01
        rows = art._wrapped(value['name'], span, cap)
    art._text_rows(mesh, rows, -.155*direction if turn else 0., base+.31+.11*(len(rows)-1), cap, span, .22)
    if value.get('follow'):
        fr.board(mesh, width, .38, base-.24, sm.BLUE, sm.WHITE)
        fr.lettering(mesh, 'SUIVRE ' + value['follow'], base-.24, .146, width-.23, white=True)

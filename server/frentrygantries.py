"""One overhead guide at an explicitly signed fork between motorway entry links."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

import dnp
import exitsigns
import frhighwaysigns
import frsigndecks
import frmotorway_layout
import signlayout
import throughsigns


DATA = Path(__file__).with_name('data') / 'fr_entry_gantries.json'
# Only try the remaining two-lane stretch. An upstream one-lane approach
# cannot safely show drivers their lanes yet.
STATIONS = (27., 20., 34., 42., 15.)
MATCH_M = 4.


@lru_cache(maxsize=1)
def catalogue():
    from frdistanceboards import Index

    try:
        raw = DATA.read_bytes()
        doc = json.loads(raw)
        if doc['format'] == 1:
            rows = [dict(point=row['approach'][-1], entry=row) for row in doc['entries']]
            return hashlib.sha256(raw).hexdigest()[:16], Index(rows)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None, Index(())


def version():
    return catalogue()[0]


def _boards(row):
    content = []
    for i, branch in enumerate(row['branches']):
        names, lanes = branch['names'], branch['lanes']
        label = dict(ref='', direction='', names=names, routes=[branch['route']],
                     fr_blocks=[dict(colour='blue', names=names, toll=branch.get('toll', False))])
        if i == row['straight']:
            label['fr_through_lane_count'] = lanes
        else:
            label.update(fr_entry_arrow=2*i-1, fr_branch_lanes=lanes)
        content.append(label)
    side = 1 if row['straight'] == 0 else -1
    lanes = sum(branch['lanes'] for branch in row['branches'])
    boards = frhighwaysigns.planned_panels(content[row['straight']], content[1-row['straight']], lanes, '', side)
    return boards, lanes, side


def _represented(assembly, existing, fid, point, travel):
    if not frmotorway_layout._support_clear(assembly, existing):
        return True
    # A mapped assembly on this same approach already gives the driver a
    # choice. Nearby signs on a parallel or crossing road stay independent.
    return any(other.get('fr_pavement') == fid and 'panels' in other
               and dnp.dot(travel, other['travel']) > .94
               and dnp.norm(point - np.asarray(other['centre'][:2])) <= 65.
               for other in existing)


def placements(frame, context, box, elev, chunks=(), left_hand=False, existing=()):
    """Fit against rendered pavements and give every assembly one tile owner."""
    if left_hand:
        return []
    x0, y0, x1, y1 = box
    pad = max(STATIONS) + MATCH_M
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-pad, x0-pad, x1+pad, x1+pad]),
                                        np.array([y0-pad, y1+pad, y0-pad, y1+pad]), 0.)
    _, index = catalogue()
    placed = []
    for item in index.query(float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())):
        row = item['entry']
        path = exitsigns._xy(frame, row['approach'])
        geometry = exitsigns._station_data(path)
        length = geometry[2][-1]
        if length < min(STATIONS):
            continue
        boards, lanes, side = _boards(row)
        if len(boards) != 2:
            continue
        wid = row['way']
        obj = dict(id=-wid, through={'main_ids': [wid]})
        pavements = frsigndecks.pavements(context.pavements(frame, row['approach']), chunks)
        for distance in STATIONS:
            if length < distance + 3.:
                continue
            q, travel, _ = exitsigns._station(path, length-distance, geometry)
            match = throughsigns._candidate(pavements, q, travel, (wid,), exact=True,
                                            classes=('motorway',), link=True)
            if match is None or match[0] > MATCH_M or match[2][2].lanes != lanes:
                continue
            attempts = ('cantilever', 'gantry') if row.get('cantilever') else ('gantry',)
            assembly = None
            for support in attempts:
                panels = [dict(p, fr_support=support) for p in boards]
                assembly = throughsigns._assembly(frame, obj, pavements, q, travel, box, elev, chunks, None,
                    side=side, allow_outside=True, branch_panels=panels, check_span=True, match=match)
                if assembly is not None:
                    break
            if assembly is not None:
                if signlayout.owns(box, assembly) and not _represented(assembly, [*existing, *placed], match[1], q, travel):
                    placed.append(assembly)
                break
    return placed

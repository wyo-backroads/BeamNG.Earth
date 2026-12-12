"""Occasional French boards to the next directed, mapped motorway service area."""
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import dnp
import exitsigns
import frdistanceboards
import frservices
import signlayout


DATA = Path(__file__).with_name('data') / 'fr_next_service.json.gz'
HALO_M = 46.
VERSION = 2


@lru_cache(maxsize=1)
def _load():
    try:
        raw = DATA.read_bytes()
        payload = json.loads(gzip.decompress(raw))
        if payload['format'] == 1:
            for row in payload['stations']:
                row['kind'] = frservices.facility_kind(row['osm_site'], row['kind'])
            version = (VERSION, hashlib.sha256(raw).hexdigest()[:16], frservices.facility_version())
            return version, frdistanceboards.Index(payload['stations'])
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        pass
    return (VERSION, None), frdistanceboards.Index(())


def version():
    return _load()[0]


def records(frame, box):
    x0, y0, x1, y1 = box
    h = HALO_M
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0-h, x0-h, x1+h, x1+h]),
                                        np.array([y0-h, y1+h, y0-h, y1+h]), 0.)
    return _load()[1].query(float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max()))


def _station(frame, row, context, elev, chunks, left_hand):
    import frmotorway_layout
    import frscenery_signs
    import frsignshoulder

    approach = exitsigns._xy(frame, row['approach'])
    q, = exitsigns._xy(frame, [row['point']])
    near = exitsigns._nearest(q, [('', None, approach, 0.)])
    if near is None or exitsigns._on_deck(q, chunks, 3.):
        return None
    pavements = context.pavements(frame, np.asarray(row['approach']), left_hand)
    found = frdistanceboards._match(pavements, row, q, approach, near)
    if found is None or (row['class'] != 'motorway' and not frmotorway_layout.divided_expressway(
            pavements, found, mapped=row['class'] in exitsigns.EXPRESSWAY_CLASSES)):
        return None
    _, _, match, travel, road_width = found
    at = match[6]
    if exitsigns._on_deck(at, chunks, 3.):
        return None
    width, height = frscenery_signs.size('next_service', row['name'], detail=row['kind'],
                                        distance_m=row['distance_m'])
    side = -1. if left_hand else 1.
    across = np.array([travel[1], -travel[0]])
    edge = frmotorway_layout.lane_edge(match, road_width, across)
    radius = width/2 + .42
    posts = (-.30, .30) if width > 2. else (0.,)
    outlines = exitsigns._outlines(pavements)
    for verge in (1.5, .85, 2.5, 3.5, 5., 6.5):
        centre = at+across*side*(edge + radius + verge)
        if not exitsigns._clear(centre, radius, outlines) or exitsigns._on_deck(centre, chunks, radius+.45):
            continue
        support = frsignshoulder.supports(frame, elev, at, centre, travel, width, posts)
        if support is None:
            continue
        datum, bases, bottom = support
        return dict(id=row['id'], centre=[*centre, datum], travel=travel, width=width, height=height, bottom=bottom,
                    name=row['name'], service_kind=row['kind'], distance_m=row['distance_m'], bases=bases,
                    post_offsets=posts)
    return None


def placements(frame, context, box, elev, chunks, left_hand, occupied):
    import euguardrails

    result = []
    other = None
    for row in records(frame, box):
        sign = _station(frame, row, context, elev, chunks, left_hand)
        if (sign is None or not signlayout.owns(box, sign)
                or euguardrails.country_at(frame, sign['centre']) != 'FR'):
            continue
        if other is None:
            other = list(occupied() if callable(occupied) else occupied)
        if not any(signlayout.overlap(sign, existing) for existing in (*other, *result)):
            result.append(sign)
    return result


def mesh(placements, origin):
    import frscenery_signs
    import signmesh as sm

    shape = sm.Mesh(origin)
    for sign in placements:
        frscenery_signs.draw(shape, 'next_service', sign['centre'], sign['travel'], legend=sign['name'],
                             detail=sign['service_kind'], distance_m=sign['distance_m'], bottom=sign['bottom'],
                             post_z=sign['bases'], post_offsets=sign['post_offsets'])
    return (np.asarray(shape.p), np.asarray(shape.t), np.asarray(shape.uv),
            getattr(shape, 'materials', sm.MATERIALS), np.asarray(shape.tm)) if shape.t else None

"""French BUS stencils for tagged lanes and mapped bus-only carriageways."""

import numpy as np

import franceroads
import markings
import roadlanes


WIDTH, LENGTH = 1.65, 2.70
STEP_M = 95.
END_GAP_M = 8.
TAG_KEYS = ('bus:lanes', 'bus:lanes:forward', 'bus:lanes:backward', 'psv:lanes')


def has_lane_tags(feats, i):
    import railtags

    parts = feats.attrs.get(railtags.LANE_PARTS)
    if parts is not None and any(key in str(parts[i]) for key in TAG_KEYS):
        return True
    return any(col is not None and col[i] for col in (feats.attrs.get(railtags.lane_attr(key)) for key in TAG_KEYS))


def _reserved(tags, n, *keys):
    for key in keys:
        values = markings._vals(tags.get(key))
        if values is not None and len(values) == n:
            return [i for i, value in enumerate(values) if value.lower() == 'designated']
    return []


def lanes(spec, tags):
    """(travel direction, lane centre offset to its right) in travel order."""
    import roads

    tags = tags or {}
    if tags.get('lane_markings') == 'no':
        return []
    drive, count = roads.lane_layout(spec)
    if (width := drive / count) < WIDTH + .55:
        return []
    if spec.oneway:
        sense = spec.dir or 1
        suffix = 'forward' if sense == 1 else 'backward'
        ids = (range(count) if spec.cls == 'busway' else
               _reserved(tags, count, 'bus:lanes:' + suffix, 'bus:lanes', 'psv:lanes'))
        return [(sense, width * (i + .5) - drive / 2) for i in ids]
    if count < 2:
        return []
    forward, backward, _ = roadlanes.directions(count, tags)
    out = []
    for sense, n, suffix in ((1, forward, 'forward'), (-1, backward, 'backward')):
        ids = range(n) if spec.cls == 'busway' else _reserved(tags, n, 'bus:lanes:' + suffix)
        out.extend((sense, drive / 2 - (n - i - .5) * width) for i in ids)
    return out


def legends(spec, line, parts, box):
    """Yield whole stencils intersecting the tile from exact lane-tag extents."""
    import frpavementtext

    length = franceroads.stations(line)[-1]
    word = frpavementtext.word('BUS', WIDTH, LENGTH)
    w, h = WIDTH / 2 + .15, LENGTH / 2 + .2
    footprint = (np.array([[-w, -h], [w, -h], [w, h], [-w, h]]),)
    for start, end, _, tags in parts:
        span = (end - start) * length
        if span < END_GAP_M * 2 + LENGTH:
            continue
        offsets = lanes(spec, tags)
        if not offsets:
            continue
        count = max(1, int(span / STEP_M + .5))
        stations = start * length + (np.arange(count) + .5) * span / count
        centres, _ = franceroads.sample(line, stations)
        pad = spec.width / 2 + h
        nearby = ((centres[:, 0] >= box[0] - pad) & (centres[:, 0] <= box[2] + pad) &
                  (centres[:, 1] >= box[1] - pad) & (centres[:, 1] <= box[3] + pad))
        for station in stations[nearby]:
            for sense, offset in offsets:
                [bounds] = frpavementtext.chunks(footprint, line, station, sense, offset)
                hull = np.asarray(bounds['poly'])
                yield hull, frpavementtext.chunks(word, line, station, sense, offset)

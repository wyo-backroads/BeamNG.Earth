"""Prioritize mapped and inferred roadside candidates by directed location."""

import numpy as np

import dnp


def directed_conflict(point, travel, other_point, other_travel, *, distance, lateral,
                      ways=(), other_ways=(), alignment=.80):
    """Whether two ENU positions describe the same stretch of directed road."""
    delta = np.asarray(point) - np.asarray(other_point)
    if dnp.dot(delta, delta) > dnp.sq(distance):
        return False
    first, second = np.asarray(travel), np.asarray(other_travel)
    lengths = dnp.norm(first), dnp.norm(second)
    if min(lengths) == 0. or dnp.dot(first, second) < alignment*lengths[0]*lengths[1]:
        return False
    mean = first/lengths[0]+second/lengths[1]
    offset = abs(dnp.dot(delta, (mean[1], -mean[0]))) / dnp.norm(mean)
    return offset <= lateral or not set(ways).isdisjoint(other_ways)


def _ways(row):
    ways = set(row.get('ways', ()))
    if row.get('way') is not None:
        ways.add(row['way'])
    return ways


def prioritized(frame, rows, *, distance, lateral, family=None, mapped_blocks=None):
    """Yield mapped rows first, then inferred rows clear of higher-priority anchors.

    A row has an id, lon/lat point and east/north travel vector. Optional way
    IDs match separate pieces of the same carriageway. Greater inference
    priority wins; the ID resolves ties independently of tile query order.
    """
    rows = tuple(rows)
    mapped = [row for row in rows if not row.get('inferred')]
    yield from mapped
    inferred = sorted((row for row in rows if row.get('inferred')),
                      key=lambda row: (-row.get('inference_priority', 0), row['id']))
    if not inferred:
        return
    blockers = mapped if mapped_blocks is None else [row for row in mapped if mapped_blocks(row)]
    ordered = blockers + inferred
    lon, lat = np.asarray([row['point'] for row in ordered], float).T
    east, north, _ = frame.geodetic_to_enu(lat, lon, 0.)
    anchors = list(zip(np.column_stack((east, north)), [row['travel'] for row in ordered], map(_ways, ordered)))
    families = [None]*len(ordered) if family is None else list(map(family, ordered))

    # Compare anchors before any terrain-dependent relocation so a shared
    # candidate has the same winner in each nearby tile.
    for i in range(len(blockers), len(ordered)):
        point, travel, ways = anchors[i]
        if not any(families[i] == families[j] and
                   directed_conflict(point, travel, other_point, other_travel, distance=distance,
                                     lateral=lateral, ways=ways, other_ways=other_ways)
                   for j, (other_point, other_travel, other_ways) in enumerate(anchors[:i])):
            yield ordered[i]

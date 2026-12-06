"""Optional chain-link enclosures for mapped courts in the existing Forest stream."""

import math

import numpy as np

import fences
import geotiles
import mapgeom


COURT_HEIGHT_M = {'tennis': 3.1, 'basketball': 2.65, 'futsal': 3.0, 'padel': 3.3,
                  'pickleball': 2.45, 'netball': 2.55, 'handball': 2.65}
ENABLED = {'true', 'yes', '1', 'fence', 'chain_link', 'wood', 'metal'}
DISABLED = {'false', 'no', '0', 'none'}
TYPED_BARRIERS = fences.CHAIN_TYPES | {'wall', 'hedge', 'retaining_wall', 'noise_barrier'}
GATES = {'gate', 'lift_gate', 'swing_gate', 'entrance', 'kissing_gate'}
BARRIER_CLASSES = TYPED_BARRIERS | GATES | {'fence'}
GATE_HALF_M = 1.0
GATE_FIND_M = 3.0
MAPPED_CLEAR_M = 2.25


def _court(sport, ring, tags):
    """Validate the area and choose a height for a complete, sufficiently small outdoor perimeter."""
    import roads

    tags = {key: str(value).strip().lower() for key, value in (tags or {}).items()}
    enclosure = tags.get('fenced', tags.get('fence', tags.get('barrier', '')))
    if enclosure in DISABLED or tags.get('indoor') in ENABLED or tags.get('covered') in ENABLED:
        return None
    if tags.get('location') in {'roof', 'rooftop', 'underground', 'indoor'}:
        return None
    explicit = enclosure in ENABLED
    height = COURT_HEIGHT_M.get(sport, 2.1 if explicit else None)
    if height is None:
        return None
    ring = np.asarray(ring, np.float64)
    if ring.ndim != 2 or ring.shape[0] < 3 or ring.shape[1] < 2 or not np.isfinite(ring).all():
        return None
    ring = ring[:, :2]
    if np.linalg.norm(ring[0] - ring[-1]) <= 1e-3:
        ring = ring[:-1]
    # The same area decoded in the opposite direction or starting at a different vertex owns the same panels.
    following = np.roll(ring, -1, axis=0)
    local = ring - ring[0]
    step = following - ring
    area = .5 * np.sum(local[:, 0] * step[:, 1] - local[:, 1] * step[:, 0])
    if abs(area) < 45:
        return None
    if area < 0:
        ring = ring[::-1]
    ring = np.roll(ring, -np.lexsort((ring[:, 0], ring[:, 1]))[0], axis=0)
    ring = np.vstack((ring, ring[0]))
    outline = roads.simplify(np.c_[ring, np.zeros(len(ring))], .20)[:, :2]
    edges = np.diff(outline, axis=0)
    lengths = np.hypot(*edges.T)
    if len(edges) < 3 or (not explicit and (abs(area) > 2250 or lengths.sum() > 210)):
        return None
    if lengths.sum() > 800:
        return None
    return outline, lengths, height


def _mapped(frame, layers, lo, hi, french):
    """Mapped barrier spans and entrances in the small area around the current courts."""
    spans, gates, seen = [], [], set()
    for feats in layers:
        if feats is None or not len(feats):
            continue
        boxes = feats.boxes(frame)
        near = np.flatnonzero(((boxes[:, :2] <= hi) & (boxes[:, 2:] >= lo)).all(axis=1))
        classes = feats.attrs.get('class')
        raw_tags = feats.attrs.get('tags')
        levels = feats.attrs.get('level')
        for i in near:
            identity = str(feats.ids[i])
            cls = str(classes[i]).strip().lower() if classes is not None else ''
            raw = str(raw_tags[i]) if raw_tags is not None else ''
            if identity in seen or (cls not in BARRIER_CLASSES and not any(k in raw for k in ('barrier', 'entrance', 'fence'))):
                continue
            tags = fences._tags(feats, i)
            try:
                level = float(tags.get('layer', levels[i] if levels is not None else 0.0))
            except (TypeError, ValueError):
                level = 0.0
            if (math.isfinite(level) and abs(level) > .1) or tags.get('bridge') in ENABLED or tags.get('tunnel') in ENABLED:
                continue
            barrier = tags.get('barrier')
            if feats.kind[i] == mapgeom.POINT and (cls in GATES or barrier in GATES
                                                   or tags.get('entrance', 'no') not in DISABLED):
                gates.append(boxes[i, :2])
            elif feats.kind[i] != mapgeom.POINT and (
                    cls in TYPED_BARRIERS or barrier in TYPED_BARRIERS
                    or fences.kind_of(feats, i, tags) is not None
                    or (french and (cls == 'fence' or barrier == 'fence'))):
                for part in feats.parts(i, feats.xy_in(frame)):
                    if part and len(part[0]) > 1:
                        spans.append(part[0])
            # Keep separately clipped copies of a mapped fence; their geometry can differ between cells.
            if feats.clipped is None or not feats.clipped[i]:
                seen.add(identity)
    return spans, np.asarray(gates, np.float64).reshape(-1, 2)


def _openings(outline, lengths, gates):
    """Gate intervals along their own fence sides, in metres. Inferred enclosures get one access gap."""
    a, b = outline[:-1], outline[1:]
    axis = (b - a) / np.maximum(lengths, 1e-9)[:, None]
    openings = [[] for _ in lengths]
    if len(gates):
        offset = gates[:, None] - a[None]
        along = (offset * axis).sum(-1).clip(0., lengths)
        d2 = ((offset - along[:, :, None] * axis) ** 2).sum(-1)
        for j, i in enumerate(d2.argmin(axis=1)):
            if d2[j, i] < GATE_FIND_M ** 2:
                openings[i].append(float(along[j, i]))
    if not any(openings):
        middle = (a + b) / 2.
        # Both directions of a ring choose the same edge and a gate near its southwesterly end.
        i = min(np.flatnonzero(lengths >= lengths.max() - .1), key=lambda j: (middle[j, 1], middle[j, 0]))
        fraction = .25 if tuple(a[i][::-1]) <= tuple(b[i][::-1]) else .75
        openings[i].append(float(lengths[i]) * fraction)
    return axis, openings


def _panels(outline, lengths, openings, axes, height):
    """Land each straight panel on a single side, leaving its gate gaps open."""
    nominal = fences.CHAIN_LEN * height / fences.CHAIN_H
    panels = []
    for start, extent, breaks, direction in zip(outline, lengths, openings, axes):
        end = 0.0
        for lo, hi in [(max(0., g - GATE_HALF_M), min(extent, g + GATE_HALF_M)) for g in sorted(breaks)] + [(extent, extent)]:
            span = lo - end
            if span >= .95:
                count = max(1, round(span / nominal))
                stations = np.linspace(end, lo, count + 1)
                panels.extend(start + np.stack((stations[:-1], stations[1:]), axis=1)[:, :, None] * direction)
            end = max(end, hi)
    return np.asarray(panels, np.float64).reshape(-1, 2, 2)


def rows(frame, box, elev, courts, *, infrastructure=(), roads=(), paths=(), french=False):
    """Forest rows for ``courts`` as (sport, full ENU perimeter, source tags) triples.

    Existing mapped barrier lines keep priority. Plain fences outside France are left to the sports enclosure
    fallback, as the normal fence stream omits them. Carriageways and paths stay open, and each panel is owned
    by the tile containing its centre. ``elev(lat, lon)`` samples the same ground as mapped roadside fences.
    """
    from roads import _Segs

    candidates = [got for sport, ring, tags in courts if (got := _court(sport, ring, tags)) is not None]
    if not candidates:
        return []
    points = np.concatenate([c[0] for c in candidates])
    spans, gates = _mapped(frame, infrastructure, points.min(0) - GATE_FIND_M, points.max(0) + GATE_FIND_M, french)
    mapped = _Segs({i: (line, MAPPED_CLEAR_M) for i, line in enumerate(spans)})
    traffic = {i: (line, spec.width / 2 + .32) for i, (_, spec, line, *_) in enumerate(roads)}
    traffic.update({f'path-{i}': (line, 1.25) for i, line in enumerate(paths)})
    access = _Segs(traffic)
    pending, shared = [], set()
    for outline, lengths, height in candidates:
        axis, openings = _openings(outline, lengths, gates)
        panels = _panels(outline, lengths, openings, axis, height)
        if not len(panels):
            continue
        centres = panels.mean(1)
        own = geotiles.box_owns(box, *centres.T)
        if not own.any():
            continue
        panels, centres = panels[own], centres[own]
        samples = panels[:, :1] + np.diff(panels, axis=1) * np.linspace(0., 1., 5)[None, :, None]
        clear = ~access.near(samples.reshape(-1, 2), 0.).reshape(samples.shape[:2]).any(axis=1)
        clear &= ~mapped.near(centres, 0.)
        for panel, centre in zip(panels[clear], centres[clear]):
            key = tuple(sorted(tuple(np.rint(point * 10.).astype(int)) for point in panel))
            if key in shared:
                continue
            shared.add(key)
            edge = panel[1] - panel[0]
            length = np.linalg.norm(edge)
            scale = length / fences.CHAIN_LEN
            pivot = centre + edge / length * (fences.CHAIN_OX * scale)
            pending.append((centre, pivot, fences._yaw(*edge), scale))
    if not pending:
        return []

    def ground(xy):
        return fences._ground_samples(frame, elev, xy)

    z = ground(np.asarray([p[0] for p in pending]))
    placed = [[fences.G_CHAIN, round(x, 2), round(y, 2), round(float(base) + fences.CHAIN_LIFT * scale, 2),
               round(yaw, 1) % 360., 1., fences.CHAIN_H * scale, 0.]
              for (_, (x, y), yaw, scale), base in zip(pending, z) if math.isfinite(base)]
    return fences._slope_rows(placed, ground)

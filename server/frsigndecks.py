"""French motorway sign supports on the road renderer's solved bridge profiles."""

import numpy as np

import dnp
import exitsigns
import lanesections
import roads
import roadmesh
import signroads


MATCH_M = 9.
PORTAL_MARGIN_M = 8.
EDGE_MARGIN_M = roadmesh.PARAPET_W / 2
CLEARANCE_M = 6.


def add_profiles(frame, box, features, chunks, bridge_view, urban=None, widths=None, left_hand=False):
    """Add profiled carriageways to the horizontal exclusion ribbons already used by sign tiles."""
    eligible, aliases_of, visible = {}, {}, {}
    for i, spec in enumerate(roads.bridge_specs(features)):
        if spec is not None:
            visible[str(features.ids[i])] = signroads.feature_id(features, i)
        if spec is None or not spec.oneway or spec.cls not in exitsigns.MAIN_CLASSES:
            continue
        fid = signroads.feature_id(features, i)
        aliases = signroads.way_ids(features, i)
        if exitsigns._way_id(fid) is not None or aliases:
            name = str(features.ids[i])
            eligible[name] = (fid, i)
            aliases_of.setdefault(name.split('~lanes', 1)[0], set()).update(aliases)
    if not visible:
        return chunks
    shift_of = roads.deck_shift_fn(frame, [features], urban, widths, left_hand)
    width_of = roads.deck_width_fn(frame, [features])
    replaced = lanesections.replaced_roads([features])
    solved, profiles = [], {}
    view = bridge_view()
    import roadsys
    drawn = None
    if roadsys.SURFACE and getattr(view, 'cell_fn', None) is not None:
        import frsignsurface
        drawn = frsignsurface.Deck(frame, view)
    for fid, spec, xy, z, _ in view.parts([features], box):
        if len(xy) < 2 or not np.isfinite(z).all():
            continue
        # Secondary road bridges can hide mainline boards. Use their
        # height solve for visibility without admitting new mounting roads.
        if fid in visible:
            profiles.setdefault(visible[fid], []).append((np.c_[xy, z], spec.width))
        if fid not in eligible or fid in replaced:
            import frmillau

            # The permanent Millau profile uses the parent ID when a local deck solve
            # is missing. Keep the lane section's live identity for directed signs.
            base = fid.split('~lanes', 1)[0]
            sections = [candidate for candidate in eligible
                        if candidate not in replaced and candidate.split('~lanes', 1)[0] == base]
            if len(sections) != 1 or not frmillau.is_span(fid, xy, frame):
                continue
            fid = sections[0]
        line = np.c_[xy, z]
        shift = shift_of(fid, line)
        if shift is not None:
            line = roads.offset_polyline(line, shift)
        measured = width_of(fid, line)
        deck_width = spec.width if measured is None else float(np.max(measured))
        if not np.isfinite(deck_width) or deck_width <= 0.:
            continue
        deck = exitsigns.deck_chunk(line, deck_width)
        road_id, index = eligible[fid]
        if spec.link:
            import frentrygantries
            spec = frentrygantries.deck_paint(frame, features, index, spec, line)
        aliases = frozenset(aliases_of[fid.split('~lanes', 1)[0]])
        road_spec = signroads.spec(spec, link=spec.link, left_hand=left_hand)._replace(deck=True, way_ids=aliases)
        deck.update(bridge_id=road_id, sign_road=(road_id, road_spec, line, deck_width), widths=measured,
                    fid=fid, ws=measured)
        if drawn is not None:
            import frmillau
            if not frmillau.is_span(fid, xy, frame):
                deck['drawn_top'] = drawn
        solved.append(deck)
    out = [dict(d, sight_profiles=profiles[d['bridge_id']]) if d.get('bridge_id') in profiles else d
           for d in chunks] + solved
    if out and hasattr(view, 'piers_in'):
        x, y, a, b = box
        solids = []
        for pier in view.piers_in((x-20., y-20., a+20., b+20.)):
            for centre, along, across, low, high, taper in roadmesh.pier_boxes(pier):
                if high <= low:
                    continue
                grow = taper*(high-low)
                axis = np.asarray(pier[2:4])*(along+.5*grow)
                solids.append([*(centre-axis), *(centre+axis), across+grow, low, high])
        if solids:
            out[0] = dict(out[0], sight_piers=solids)
    return out


def pavements(rows, chunks, *, links=False):
    """Expose solved deck rows only to the French motorway planners that can use them."""
    elevated = [d['sign_road'] for d in chunks if 'sign_road' in d and (links or not d['sign_road'][1].link)]
    if not elevated:
        return rows
    outlines = list(exitsigns._outlines(rows))
    outlines.extend(exitsigns._outline(r[2], r[3]) for r in elevated)
    combined = signroads.Pavements([*rows, *elevated], outlines)
    combined.welded = getattr(rows, 'welded', None)
    return combined


def supports(match, chunks, panel_height, side=0, *, span=()):
    """Return edge mounts and clearance above this carriageway; side=0 spans the deck."""
    _, fid, near, travel, _ = match
    _, _, spec, line, k, t, point, _ = near
    if not getattr(spec, 'deck', False):
        return None
    deck = next((d for d in chunks if d.get('sign_road') is not None and d['sign_road'][2] is line), None)
    if deck is None or dnp.norm(line[[0, -1], :2] - point, axis=1).min() < PORTAL_MARGIN_M:
        return None
    across = np.array([travel[1], -travel[0]])
    widths = deck['widths']
    if widths is None:
        widths = deck['w']
    section = exitsigns._spans(signroads.polygon(line, widths), point, travel, across)
    edges = next(((lo, hi) for lo, hi in section if lo <= 0. <= hi), None)
    if edges is None:
        return None
    z = float(line[k, 2] * (1. - t) + line[k+1, 2] * t)
    bases = [z, z]
    peak = z
    if 'drawn_top' in deck:
        actual = deck['drawn_top'].section(deck['fid'], point, travel, z)
        if actual is not None:
            lo_edge, hi_edge, left_z, right_z, peak = actual
            edges, bases = (lo_edge, hi_edge), [left_z, right_z]
    poles = [edges[0] - EDGE_MARGIN_M, edges[1] + EDGE_MARGIN_M]
    if side:
        index = 0 if side < 0 else 1
        poles, bases = [poles[index]], [bases[index]]
    bottom = max(z, peak) + CLEARANCE_M
    lo, hi = min(0., *poles, *span), max(0., *poles, *span)
    samples = point + np.linspace(lo, hi, int(np.ceil(hi-lo))+1)[:, None] * across
    source = fid.split('~lanes', 1)[0]
    solved = {d['bridge_id'].split('~lanes', 1)[0] for d in chunks if 'sign_road' in d}
    for other in chunks:
        other_source = str(other.get('bridge_id')).split('~lanes', 1)[0]
        if not other.get('deck') or other_source == source:
            continue
        if 'sign_road' not in other:
            if other_source not in solved and any(exitsigns._on_deck(p, (other,), .2) for p in samples):
                return None
        else:
            for p in samples:
                if not exitsigns._on_deck(p, (other,), .2):
                    continue
                _, _, _, other_line, j, f, *_ = exitsigns._nearest(p, [other['sign_road']])
                other_z = other_line[j, 2] * (1. - f) + other_line[j+1, 2] * f
                if z - .5 <= other_z <= bottom + panel_height + .5:
                    return None
    return poles, bases, z, bottom

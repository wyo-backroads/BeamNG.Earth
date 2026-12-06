"""Same-direction French speed limit replicas for safe divided-road medians."""
import numpy as np

import dnp
import euguardrails
import exitsigns
import frmotorway_layout
import frregulatory
import frsignshoulder


CLASSES = {4: 'secondary', 5: 'primary', 6: 'trunk', 7: 'motorway'}
CLEARANCE = .23
POST_CLEARANCE = .15
# Allow space for the longitudinal barrier and keep the post clear of it.
POST_OFFSETS = (.57, .84, 1.12)


def _carriageway(pavements, at, travel, cls=None, fid=None):
    """Identify the actual directed source, including a possible nearby ramp."""
    matches = []
    for i in exitsigns._near_rows(pavements, at, 2.):
        row = pavements[i]
        key, spec, _, width = row
        near = exitsigns._nearest(at, [row])
        if near is None or near[0] > 1.50:
            continue
        directed = dnp.dot(near[7], travel) * spec.dir
        if (spec.oneway and directed > .94) or (not spec.oneway and abs(dnp.dot(near[7], travel)) > .94):
            matches.append((near[0], key, near, travel, width))
    matches.sort(key=lambda item: (item[0], item[1]))
    if not matches or (fid is None and any(match[1] != matches[0][1] and match[0] < matches[0][0]+.85
                                           for match in matches[1:])):
        return None
    found = next((match for match in matches if fid is None or match[1] == fid), None)
    if found is None:
        return None
    spec = found[2][2]
    if (not spec.oneway or spec.link or spec.sides or spec.kind != 'paved'
            or spec.cls not in CLASSES.values() or (cls is not None and spec.cls != cls)):
        return None
    return found


def _support(frame, elev, pavements, found, width, decks, *, own_face=False):
    opposite = frmotorway_layout.opposing_carriageway(pavements, found)
    if opposite is None:
        return None
    separation, _, facing, facing_width = opposite
    _, _, near, travel, road_width = found
    at, far = near[6], facing[6]
    right = np.array([travel[1], -travel[0]])
    other = facing[2]
    if (other.sides or other.kind != 'paved' or abs(dnp.dot(far - at, travel)) > 2.0
            or dnp.dot(facing[7]*other.dir, travel) > -.94
            or (near[2].cls != 'motorway' and (min(road_width, facing_width) < 7.
                or min(near[2].kmh or 0., other.kmh or 0.) < 70.))):
        return None
    edge = -frmotorway_layout.lane_edge(near, road_width, right)
    far_edge = frmotorway_layout.lane_edge(facing, facing_width, right)-separation
    gap = edge - far_edge
    radius = width/2 + CLEARANCE
    if gap < 2*radius or gap > 22.:
        return None
    outlines = exitsigns._outlines(pavements)
    # On narrow dividers a short cantilever carries the panel over the divider,
    # with its footing off both paved ribbons and the median barrier itself.
    centre = at + right * (edge + far_edge) / 2 + .14 * travel
    for post_offset in POST_OFFSETS:
        if post_offset + POST_CLEARANCE > gap/2:
            continue
        face_offset = min(post_offset, max(0., gap/2-radius-.08))
        foot = centre + right * post_offset
        panel = centre + right * face_offset
        if (not exitsigns._clear(foot, POST_CLEARANCE, outlines) or not exitsigns._clear(panel, radius, outlines)
                or exitsigns._on_deck(foot, decks, radius+.55) or exitsigns._on_deck(panel, decks, radius+.55)):
            continue
        support = frsignshoulder.supports(frame, elev, at, foot, travel, width, (0.,),
                                          clearance=1.8, road_clearance=1.8)
        if support is None:
            continue
        base, _, bottom = support
        if own_face:
            # An exact directed station may have a sloped median. Its face
            # and both paved profiles are already horizontally disjoint.
            return [*panel, base], bottom, post_offset-face_offset
        near_z, far_z = frsignshoulder._heights(frame, elev, np.vstack((at, far)))
        if not np.isfinite([near_z, far_z]).all() or abs(near_z-far_z) > 1.25:
            continue
        return [*panel, base], max(bottom, float(far_z)+1.8), post_offset-face_offset
    return None


def placements(frame, box, context, elev, native, roadside, decks=()):
    """Use only shoulders already owned by this tile, keeping the pair in one speed mesh."""
    plain = native[(native[:, 9] >= 0) & (native[:, 9] <= 3) & (native[:, 11] >= 4)] if native.shape[1] >= 12 else ()
    stacks = [sign for sign in roadside if 'road_id' in sign]
    if context is None or (not len(plain) and not stacks):
        return []
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]), 0.)
    pavements = context.pavements(frame, np.column_stack((lon, lat)), False)
    candidates = [(sg['centre'][:2], sg['road_point'], sg['travel'], None, sg['road_id'], sg['kind'], sg['kmh'])
                  for sg in stacks]
    candidates.extend((row[:2], row[6:8], row[2:4], CLASSES.get(row[11]), None, 'speed', row[4]) for row in plain)
    placed = []
    for shoulder, at, travel, cls, fid, kind, kmh in candidates:
        if ((kind == 'speed' and cls is None) or euguardrails.country_at(frame, shoulder) != 'FR'
                or exitsigns._on_deck(shoulder, decks, 1.5) or exitsigns._on_deck(at, decks, 2.)):
            continue
        travel = np.asarray(travel, float)
        found = _carriageway(pavements, at, travel, cls, fid)
        if found is None:
            continue
        width = frregulatory.WIDTH if kind == 'rappel' else frregulatory.DIAMETER
        mount = _support(frame, elev, pavements, found, width, decks)
        if mount is None:
            continue
        centre, bottom, post_offset = mount
        if any(dnp.dot(travel, sign['travel']) > .94 and dnp.norm(np.asarray(centre[:2])-sign['centre'][:2]) < 1.5
               for sign in placed):
            continue
        if euguardrails.country_at(frame, centre) == 'FR':
            placed.append(dict(kind=kind, centre=centre, bottom=bottom, travel=travel, kmh=kmh,
                               side=-1, post_offset=post_offset))
    return placed

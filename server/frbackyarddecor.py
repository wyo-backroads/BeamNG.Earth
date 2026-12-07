"""Boundaries and planting for inferred French back gardens."""
import numpy as np

import dnp
import fences
import furniture
import house_regions


_PRIVACY_STYLES = {"wood", "slats", "limestone", "dark_stone", "brick", "mesh"}
_HEDGE_INSET_M = 2.05
_CORNER_TRIM_M = .15
_PLANTER = "fr_stone_planter"
_PLANTER_HEIGHT_M = .61


def _panel_runs(boundaries):
    for line in boundaries:
        if len(line) != 4:
            yield line
            continue
        # Keep the back fence continuous. Its corner posts meet the ends of the side fences.
        front_left, back_left, back_right, front_right = line
        left = front_left - back_left
        right = front_right - back_right
        yield np.asarray([front_left, back_left + left * min(.1, _CORNER_TRIM_M / max(dnp.norm(left), .01))])
        yield line[1:3]
        yield np.asarray([back_right + right * min(.1, _CORNER_TRIM_M / max(dnp.norm(right), .01)), front_right])


def _hedge_run(garden, along, rearward, width, depth):
    if (not garden.green or width < 8.5 or depth < 8.5 or len(garden.boundaries) != 1
            or len(garden.boundaries[0]) != 4 or furniture._h01("back garden hedge", garden.seed) >= .24):
        return None
    # The stock shrub's largest crown reaches just under 2 m from its centre.
    # Inset both sides and the rear so foliage does not spill onto other lots or the access side.
    a, b, c, d = garden.poly
    if (abs(along @ rearward) > .035 or dnp.norm(c - b - (d - a)) > .12
            or not np.allclose(garden.boundaries[0], [a, d, c, b], rtol=0., atol=.01)):
        return None
    x, y = _HEDGE_INSET_M * along, _HEDGE_INSET_M * rearward
    return np.asarray([a + x + y, d + x - y, c - x - y, b - x + y])


def rows(frame, gardens, z_at):
    """Ground the rear fence panels and leave the house-facing opening usable."""
    if not gardens:
        return []
    centres = np.array([garden.poly.mean(axis=0) for garden in gardens])
    lat, lon, _ = frame.enu_to_geodetic(*centres.T, np.zeros(len(centres)))
    pending, planters = [], []
    for garden, la, lo in zip(gardens, lat, lon):
        a, b, _, d = garden.poly
        along, rearward = b - a, d - a
        width, depth = dnp.norm(along), dnp.norm(rearward)
        if min(width, depth) < 2.:
            continue
        along, rearward = along / width, rearward / depth
        hedge = _hedge_run(garden, along, rearward, width, depth)
        if hedge is not None:
            pending.extend(fences._french_panel_row("hedge", p, tangent, length)
                           for p, tangent, length in fences._french_panels("hedge", hedge))
            continue

        region = house_regions.profile(float(la), float(lo)) or "central"
        region_styles = fences.FR_PALETTES.get(region, fences.FR_PALETTES["central"])
        palette = [style for style in region_styles if style in _PRIVACY_STYLES]
        style = palette[int(furniture._h01("back garden fence", garden.seed) * len(palette))]
        pending.extend(fences._french_panel_row(style, p, tangent, length)
                       for run in _panel_runs(garden.boundaries)
                       for p, tangent, length in fences._french_panels(style, run))
        if width >= 5.5 and depth >= 6. and furniture._h01("back garden planter", garden.seed) < .40:
            side = .24 if furniture._h01("back garden planter side", garden.seed) < .5 else .76
            front = a + side * (b - a)
            back = d + side * (garden.poly[2] - d)
            point = front + .69 * (back - front)
            # Probe both ends and both sides of the stone trough's footprint.
            dx, dy = .50 * along, .27 * np.array([-along[1], along[0]])
            planters.append((np.asarray([point, point + dx + dy, point + dx - dy, point - dx + dy, point - dx - dy]),
                             fences._yaw(*along)))

    xy = np.asarray([row[1:3] for row in pending], dtype=float).reshape(-1, 2)
    planted = np.asarray([probes for probes, _ in planters], dtype=float).reshape(-1, 2)
    samples = np.concatenate((xy, planted))
    if not len(samples):
        return []
    z = np.asarray(z_at(*samples.T), dtype=float)
    supported = np.isfinite(z[:len(pending)])
    anchored = fences._forest_rows([row for row, keep in zip(pending, supported) if keep], z[:len(pending)][supported])
    result = fences._slope_rows(anchored, lambda points: np.asarray(z_at(*points.T), dtype=float))
    for (probes, yaw), surface in zip(planters, z[len(pending):].reshape(-1, 5)):
        if np.isfinite(surface).all() and np.ptp(surface) <= .16:
            x, y = probes[0]
            result.append([_PLANTER, round(float(x), 2), round(float(y), 2), round(float(surface.min()), 2),
                           round(yaw, 1) % 360., 1., _PLANTER_HEIGHT_M, 0.])
    return result

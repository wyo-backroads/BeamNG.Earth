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
    if (abs(dnp.matmul(along, rearward)) > .035 or dnp.norm(c - b - (d - a)) > .12
            or not np.allclose(garden.boundaries[0], [a, d, c, b], rtol=0., atol=.01)):
        return None
    x, y = _HEDGE_INSET_M * along, _HEDGE_INSET_M * rearward
    return np.asarray([a + x + y, d + x - y, c - x - y, b - x + y])


def _bed_models(region):
    if region in {"mediterranean", "southwest", "toulouse", "basque"}:
        return ("gold", "coral", "trough", "box")
    if region in {"brittany", "normandy", "north", "alpine", "pyrenees"}:
        return ("sedge", "box", "sedge", "gold")
    return ("box", "coral", "sedge", "trough")


def _details(garden, region):
    """A short supported border on one side. The centre and door end stay open."""
    import frplanting

    a, b, c, d = garden.poly
    width = min(dnp.norm(b - a), dnp.norm(c - d))
    seed = garden.seed
    attached = garden.house in {"terrace", "semi", "semidetached_house"}
    if width < 4.5 or furniture._h01("garden border", seed) > (.76 if garden.green or garden.fitted else .42):
        return
    axis = (b - a) / dnp.norm(b - a)
    if furniture._h01("garden flank", seed) < .5:
        first, last, inward = a, d, axis
    else:
        first, last, inward = b, c, -axis
    length = dnp.norm(last - first)
    if length < 5.:
        return
    along = (last - first) / length
    if abs(dnp.matmul(along, inward)) > .38:
        return
    count = 1 if length < 8. else (2 if length < 14. or attached else 3)
    midpoint = length * (.54 + .12 * furniture._h01("garden depth", seed))
    palette = _bed_models(region)
    index = int(furniture._h01("garden palette", seed) * len(palette))
    stone = furniture._h01("back garden planter", seed) < (.50 if attached else .3)
    yaw = fences._yaw(*along)
    for slot in range(count):
        station = midpoint + (slot - (count - 1) * .5) * 1.67
        point = first + station * along + 1.03 * inward
        if not garden.plots.free(point, 1.05, garden.entry, garden.poly):
            continue
        model = palette[(index + slot // 2) % len(palette)]
        if slot == 0 and stone:
            group, height, size = _PLANTER, _PLANTER_HEIGHT_M, (1., .54)
        else:
            group, height, size = "fr_bed_" + model, frplanting.HEIGHTS[model], frplanting.SIZE
        dx = along * (size[0] / 2)
        dy = np.array([-along[1], along[0]]) * (size[1] / 2)
        yield (np.asarray([point, point + dx + dy, point + dx - dy, point - dx + dy, point - dx - dy]),
               yaw, group, height)


def _available(garden, runs):
    """Only infer enclosure where a private side or rear has independent support."""
    from francehouses import HOUSE_CLASSES

    if garden.plots.enclosed(garden.poly):
        return
    likely_home = garden.house in HOUSE_CLASSES
    for side, run in enumerate(runs):
        # A shrunken lawn inside a real property must not acquire a new
        # cross-wall. Compact courts also keep their sides unenclosed.
        support = not garden.fitted and garden.green and dnp.norm(run[1] - run[0]) >= 4.
        if side == 1:
            # A plausible built house with a usable deep yard is stronger
            # evidence than an untyped footprint or a compact side court.
            depth = dnp.norm(garden.poly[3] - garden.poly[0])
            deep = likely_home and not garden.fitted and depth >= 6.
            support = (support or deep) and furniture._h01("back garden rear", garden.seed) < (.42 if support else .30)
        elif not garden.fitted and dnp.norm(run[1] - run[0]) >= 4.5:
            support |= furniture._h01("back garden side " + str(side), garden.seed) < (.58 if likely_home else .32)
        for part in garden.plots.runs(run, garden.own, bool(support), True):
            yield np.asarray(part)


def rows(frame, gardens, z_at, *, mapped_edges=None):
    """Ground the rear fence panels and leave the house-facing opening usable."""
    if not gardens:
        return []
    centres = np.array([garden.poly.mean(axis=0) for garden in gardens])
    # The Alpine and high Pyrenean profiles depend on altitude. Reuse the
    # same final ground as the support checks, sampled once per property.
    planned = any(getattr(garden, "plots", None) is not None for garden in gardens)
    ground = np.asarray(z_at(*centres.T), dtype=float) if planned else np.zeros(len(centres))
    lat, lon, alt = frame.enu_to_geodetic(*centres.T, np.where(np.isfinite(ground), ground, 0.))
    pending, planters = [], []
    for garden, la, lo, z in zip(gardens, lat, lon, alt):
        a, b, _, d = garden.poly
        along, rearward = b - a, d - a
        width, depth = dnp.norm(along), dnp.norm(rearward)
        if min(width, depth) < 2.:
            continue
        along, rearward = along / width, rearward / depth
        # Reserve the mapped sides even when a smaller U fits inside the real enclosure.
        # Keep the lawn and planter. An inset U hedge would duplicate the same sides.
        runs = list(_panel_runs(garden.boundaries))
        layout = getattr(garden, "plots", None)
        available = (list(_available(garden, runs)) if layout is not None else
                     [run for run in runs if not fences.garden_occupied(run, mapped_edges)])
        hedge = (_hedge_run(garden, along, rearward, width, depth)
                 if layout is None and len(available) == len(runs) else None)
        if hedge is not None:
            pending.extend(fences._french_panel_row("hedge", p, tangent, length)
                           for p, tangent, length in fences._french_panels("hedge", hedge))
            continue

        region = (house_regions.profile(float(la), float(lo), float(z)) if layout is not None
                  else house_regions.profile(float(la), float(lo))) or "central"
        region_styles = fences.FR_PALETTES.get(region, fences.FR_PALETTES["central"])
        palette = [style for style in region_styles if style in _PRIVACY_STYLES]
        style = palette[int(furniture._h01("back garden fence", garden.seed) * len(palette))]
        if layout is not None and garden.green and furniture._h01("back garden hedge", garden.seed) < .30:
            style = "trim"
        pending.extend(fences._french_panel_row(style, p, tangent, length)
                       for run in available
                       for p, tangent, length in fences._french_panels(style, run))
        if layout is not None:
            if len(planters) < 64:
                planters.extend(list(_details(garden, region))[:64 - len(planters)])
            continue
        if width >= 5.5 and depth >= 6. and furniture._h01("back garden planter", garden.seed) < .40:
            side = .24 if furniture._h01("back garden planter side", garden.seed) < .5 else .76
            front = a + side * (b - a)
            back = d + side * (garden.poly[2] - d)
            point = front + .69 * (back - front)
            # Probe both ends and both sides of the stone trough's footprint.
            dx, dy = .50 * along, .27 * np.array([-along[1], along[0]])
            planters.append((np.asarray([point, point + dx + dy, point + dx - dy, point - dx + dy, point - dx - dy]),
                             fences._yaw(*along), _PLANTER, _PLANTER_HEIGHT_M))

    xy = np.asarray([row[1:3] for row in pending], dtype=float).reshape(-1, 2)
    planted = np.asarray([item[0] for item in planters], dtype=float).reshape(-1, 2)
    samples = np.concatenate((xy, planted))
    if not len(samples):
        return []
    z = np.asarray(z_at(*samples.T), dtype=float)
    supported = np.isfinite(z[:len(pending)])
    anchored = fences._forest_rows([row for row, keep in zip(pending, supported) if keep], z[:len(pending)][supported])
    result = fences._slope_rows(anchored, lambda points: np.asarray(z_at(*points.T), dtype=float))
    for (probes, yaw, group, height), surface in zip(planters, z[len(pending):].reshape(-1, 5)):
        bed = group != _PLANTER
        if np.isfinite(surface).all() and np.ptp(surface) <= (.11 if bed else .16):
            x, y = probes[0]
            base = surface.max() - .02 if bed else surface.min()
            result.append([group, round(float(x), 2), round(float(y), 2), round(float(base), 2),
                           round(yaw, 1) % 360., 1., height, .03 if bed else 0.])
    return result

"""Reviewed French junction controls available to both the tiles and the AI graph."""

from dataclasses import dataclass

import numpy as np


SIGNATURE = 'fr-junction-controls-jalinard-1'
ARM_HALO_M = 35.
# OSM give-way nodes for the two forest-road entrances and D31f at Route du
# Valromey. The surrounding roads are still matched against the loaded map.
JALINARD = (
    ('n12858526424', 46.0566451, 5.6589299, 1),
    ('n12858526425', 46.0564171, 5.6593752, 1),
    ('n12858526423', 46.0561723, 5.6600980, -1),
)


@dataclass(frozen=True)
class Evidence:
    rows: np.ndarray | None
    sites: tuple

    def __len__(self):
        return (0 if self.rows is None else len(self.rows)) + len(self.sites)


def reviewed_sites(frame, box, halo=ARM_HALO_M):
    from frprioritywarning import Site

    lat = np.asarray([record[1] for record in JALINARD])
    lon = np.asarray([record[2] for record in JALINARD])
    x, y, _ = frame.geodetic_to_enu(lat, lon, 0.)
    x0, y0, x1, y1 = box
    return [Site(ident, (float(a), float(b)), 'yield', side=side)
            for (ident, _, _, side), a, b in zip(JALINARD, x, y)
            if x0-halo <= a <= x1+halo and y0-halo <= b <= y1+halo]


def supplement(frame, box, sites=(), halo=ARM_HALO_M):
    """Mapped nodes lead, with reviewed observations filling missing snapshots."""
    sites = tuple(sites or ())
    known = {site.ident for site in sites}
    return (*sites, *(site for site in reviewed_sites(frame, box, halo) if site.ident not in known))


def with_reviewed(frame, box, priority=None, sites=()):
    """Share typed direction metadata across prop, paint and graph placement."""
    x0, y0, x1, y1 = box
    controls = tuple(site for site in supplement(frame, box, sites)
                     if site.kind in ('stop', 'yield')
                     and x0-ARM_HALO_M <= site.point[0] <= x1+ARM_HALO_M
                     and y0-ARM_HALO_M <= site.point[1] <= y1+ARM_HALO_M)
    return Evidence(priority, controls) if controls else priority


def legacy(priority):
    return priority.rows if isinstance(priority, Evidence) else priority


def add_rows(priority, new):
    rows = legacy(priority)
    added = np.vstack((rows, new)) if rows is not None and len(rows) else new
    return Evidence(added, priority.sites) if isinstance(priority, Evidence) else added


def for_arms(arms, priority):
    """Return a single confirmed mapped stop/yield decision for each relevant arm."""
    import designs
    from frprioritywarning import _direction

    rows = legacy(priority)
    found = {}
    if isinstance(priority, Evidence):
        points = np.asarray([(*site.point, site.kind == 'stop') for site in priority.sites], np.float64)
        for site, ix in zip(priority.sites, designs.mapped_arms(arms, points)):
            if ix < 0 or site.all_way:
                continue
            arm = arms[ix]
            if not _direction(site, -np.asarray(arm[2]), -1 if arm[4] else 1):
                continue
            found[ix] = found.get(ix, False) or site.kind == 'stop'
        if rows is not None and len(rows):
            rows = np.asarray(rows, np.float64).reshape(-1, 3)
            # A duplicate untyped node must not undo an explicit direction or arm selection.
            distances = np.linalg.norm(rows[:, None, :2] - points[None, :, :2], axis=2)
            rows = rows[np.all(distances > 2., axis=1)]
    if rows is not None and len(rows):
        rows = np.asarray(rows, np.float64).reshape(-1, 3)
        for row, ix in zip(rows, designs.mapped_arms(arms, rows)):
            if ix >= 0:
                found[ix] = found.get(ix, False) or bool(row[2])
    return found

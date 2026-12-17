"""Evidence for the outer shoulder pass of euguardrails, independent of median pairing.

ICTAAL §7.1.1 as summarised by Cerema, Dispositifs de retenue en section
courante (2022), p.12. Class L1/L2 is approximated from speed. These
are scenery estimates on the rendered road, not engineering designs.
"""
import numpy as np

import dnp
import droprails
import franceroads
import furniture
import roads


def _outside(line, stations, side, fast):
    """Signed turn between 25 m chords. Avoid noise in individual drape segments."""
    before = furniture._at(line, stations - 25.)[0][:, :2]
    centre = furniture._at(line, stations)[0][:, :2]
    after = furniture._at(line, stations + 25.)[0][:, :2]
    a, b = centre - before, after - centre
    la, lb = dnp.norm(a, axis=1), dnp.norm(b, axis=1)
    radius = 1.5 * (1000. if fast else 650.)
    turn = -side * (a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])
    return (la > 1.) & (lb > 1.) & (turn * radius > la * lb * .5 * dnp.norm(a + b, axis=1))


class Context:
    """One local set of access corridors and obstacles for the whole road tile."""
    def __init__(self, nearby, decks, *, walks=(), walls=(), tunnels=(), drives=(), widened=()):
        self.nearby = nearby
        self.pending = []
        access = list(drives)
        self.widened = furniture.RoadClearance(widened)._fast if widened else None
        access.extend((wk['pts'], float(wk.get('w') or 1.5)) for wk in walks if 'pts' in wk)
        # Tunnel lining and approaches have different owners. Ground runs stop at the mouth.
        access.extend((d['n'], d['w']/2 + 1.) for d in tunnels)
        obstacles = [(w['base'], float(np.max(w.get('thick', .5)))) for w in walls if 'base' in w]
        self.clear = roads._Segs(dict(enumerate(access + obstacles)))
        self.walls = roads._Segs(dict(enumerate(obstacles)))
        self.structures = roads._Segs(dict(enumerate((d['n'], d['w']/2) for d in (*decks, *tunnels))))
        self.traffic = roads._Segs({fid: (line, sp.width/2) for fid, sp, line, *_ in nearby
                                    if sp is not None and sp.kind == 'paved'})

    def _paired(self, fid, spec, points, normals):
        """Reserve tight opposing connector intervals for the French median planner only.
        The main road-clearance test already rejects most of these stations. Two
        narrow links can still put both steel rails on the same divider.
        """
        import frmedians
        reserved = np.zeros(len(points), bool)
        drive = frmedians.link_width(spec)
        if not drive:
            return reserved
        lo, hi = points[:, :2].min(0), points[:, :2].max(0)
        for oid, other, path, *_ in self.nearby:
            if (oid == fid or other is None or not other.link or not other.oneway
                    or not franceroads.enabled(other) or frmedians.category(other) != 'B'
                    or not frmedians.compatible(spec, other) or len(path) < 2):
                continue
            width = frmedians.link_width(other)
            if not width:
                continue
            limit = (drive+width)/2 + frmedians.LINK_MAX_GAP_M
            path = np.asarray(path)
            if path.shape[1] < 3:
                continue
            a, b = path[:-1, :3], path[1:, :3]
            near = ((np.minimum(a[:, :2], b[:, :2]) <= hi+limit)
                    & (np.maximum(a[:, :2], b[:, :2]) >= lo-limit)).all(1)
            a, b = a[near], b[near]
            if other.dir < 0:
                a, b = b, a
            # Bound the projection matrix even with an unusually dense source polyline.
            for k in range(0, len(a), 64):
                start, end = a[k:k + 64], b[k:k + 64]
                delta = end - start
                distance = dnp.norm(delta[:, :2], axis=1)
                direction = delta / np.maximum(distance[:, None], 1e-9)
                lateral = np.c_[-direction[:, 1], direction[:, 0]]
                rel = points[:, None, :] - start
                along = (rel[:, :, :2] * direction[:, :2]).sum(2)
                across = (rel[:, :, :2] * lateral).sum(2)
                reserved |= ((dnp.matmul(normals, lateral.T) < -.92) & (along >= 0.) & (along <= distance)
                             & (across > 0.) & (across <= limit)
                             & (np.abs(rel[:, :, 2] - along * direction[:, 2]) < 1.4)).any(1)
        return reserved

    def keep(self, fid, spec, line, stations, side, verge, normals, owned):
        """A station mask and whether its final values depend on the batched terrain query."""
        # A full 3 m module plus the 45 cm inward support adjustment must stay clear.
        safe = ~self.clear.near(verge[owned, :2], 2.05)
        if spec.link and spec.oneway and side == spec.dir and franceroads.freeway_link(spec):
            # A long speed taper changes both the offset and the verge tangent.
            # Compare the two source axes at their actual stations. Subtracting
            # a nominal half width can wrongly reserve an independent ramp.
            points, axis = furniture._at(line, stations[owned])
            normals = side * np.c_[-axis[:, 1], axis[:, 0]]
            return safe & ~self._paired(fid, spec, points, normals), False
        if not spec.oneway or spec.link or spec.cls != 'motorway' or franceroads.paint_layout(spec)[1] != 2:
            return safe, False
        # A built-up or positively identified divided autoroute has a
        # continuing roadside constraint. Do not reset to the isolated
        # rural hazard test at each source split or gap in the wall layer.
        if spec.urban or getattr(spec, 'median', None) or getattr(spec, 'express', False):
            return safe, False
        # Four or more consecutive 2.8 m modules with lead-in and run-out.
        # Read a halo across ownership boundaries for the runs and short gaps.
        fast = (spec.kmh or 130) > 110
        reach = 10. if fast else 8.5
        pad = 12
        i0, i1 = max(0, owned[0]-pad), min(len(stations), owned[-1]+pad+1)
        selection = slice(i0, i1)
        q = verge[selection, :2]
        normal = normals[selection]
        danger = _outside(line, stations[selection], side, fast)
        # Solved floors and graded road fragments can end 20–30 m apart
        # at a portal (the apron forms the intervening surface). A short
        # remaining fragment still needs the full approach treatment.
        approach = self.structures.near(q, 45.)
        danger |= approach
        danger |= self.walls.near(q, reach)
        # Sample only outboard. The opposite carriageway must not trigger this test.
        danger |= self.traffic.near(q + normal * (reach/2.), reach/2., skip=fid)
        need = np.flatnonzero(~danger)
        if len(need):
            offsets = np.array([-1., 1., 4., reach-1., 13.])
            probes = q[need, None] + normal[need, None] * offsets[None, :, None]
            # The terrain callback grades the complete DEM neighbourhood. Sample
            # every pending carriageway in a single batch before emitting modules.
            self.pending.append((probes, safe, danger, need, approach, owned - i0))
            return safe, True
        return safe & (approach | droprails.runs(danger, lead=6))[owned-i0], False

    def resolve(self, frame, elev, ground):
        """Finish deferred terrain checks in place on the station masks."""
        from dem import DemUnavailable
        import revisit

        probes = np.concatenate([p[0] for p in self.pending])
        xy = probes.reshape(-1, 2)
        try:
            heights = (ground(xy) if ground is not None else droprails._ground(frame, elev, xy)).reshape(probes.shape[:2])
        except DemUnavailable:
            # Keep the conservative pre-existing shoulder coverage until the retry.
            revisit.fault(here=True)
            return
        start = 0
        for probes, safe, danger, need, approach, indices in self.pending:
            z = heights[start:start+len(need)]
            start += len(need)
            drops = z[:, :1] - z[:, 1:]
            # Abrupt steps, substantial fills over 25%, or a cut face in the safety zone.
            danger[need] = ((drops[:, 0] > 1.) | (drops.max(axis=1) > 4.)
                            | (drops[:, :3].min(axis=1) < -3.) | ~np.isfinite(z).all(axis=1))
            safe &= (approach | droprails.runs(danger, lead=6))[indices]

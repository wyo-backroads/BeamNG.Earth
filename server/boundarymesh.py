"""Marshalling of French mapped property sections and tile-local, batched CDAE shapes.

The non-Forest shapes share their visual and near-collision lifecycle with
other geotile content. Structural and elevated walls use their own passes.
"""
import logging

import numpy as np

import dnp
import fast
import geotiles

log = logging.getLogger("earthd.boundarymesh")


def dimensions(feats, i, tags):
    """Prefer the explicit OSM measurement, then Overture's normalized value."""
    from fences import _measurement
    heights = feats.attrs.get("height")
    explicit = _measurement(tags.get("height"), .10, 12., "height")
    column = None if heights is None else heights[i]
    normalized = None if str(column).lower() in {"none", "nan", ""} else _measurement(column, .10, 12., "column height")
    if normalized and explicit and abs(explicit - normalized) > .05:
        log.debug("mapped boundary: conflicting height, using source %.3f m over normalized %.3f m", explicit, normalized)
    return explicit or normalized, _measurement(tags.get("width"), .04, 6., "width")


def source(feats, i, tags, style, fid, line):
    """Keep wire, chain and welded mesh distinct after the legacy panel lookup."""
    import fences
    import furniture
    fence = tags.get("fence_type") or tags.get("fence:type") or ""
    if style == "hedge":
        style = "trim"
    elif fence in {"wire", "barbed_wire", "plain_wire", "electric"}:
        style = "wire"
    elif fences.kind_of(feats, i, tags) == fences.G_CHAIN:
        style = "chain"
    elif tags.get("material") in {"concrete", "render", "stucco", "plaster"}:
        style = "render"
    elif fence in {"mesh", "wire_mesh", "welded_mesh"}:
        style = "mesh"
    h, width = dimensions(feats, i, tags)
    env = 0
    if tags.get("hedge") in {"trimmed", "maintained", "formal"} or tags.get("landuse") == "residential":
        env = 1
    elif tags.get("hedge") in {"wild", "untrimmed"} or tags.get("landuse") in {"farmland", "meadow", "pasture"}:
        env = 2
    nominal = {"chain": 1.80, "render": 1.50, "wire": 1.16}.get(style, fences.FR_HEIGHTS.get(style, 1.25))
    if tags.get("wall") in {"privacy", "screen"}:
        nominal = 1.85
    return (style, h or 0., width or 0., nominal, furniture._h01("mapped-boundary", fid), env, line.tolist())


def _blocks(gates, roads, walks, drives, signs, buildings, crossings):
    """Swept bands at final grade. The sidewalk's source path alone can
    describe the curb, so reserve the slab between its actual two edges."""
    from sidewalks import _slab_edges

    def segments(xy, radius, mode):
        pts = np.asarray(xy)[:, :2].tolist()
        return [(a, b, float(radius), mode) for a, b in zip(pts, pts[1:])]

    obs = list(gates)
    for _, spec, line, *_ in roads:
        if getattr(spec, "bridge", False) or getattr(spec, "tunnel", False):
            continue
        urban = getattr(spec, "cls", "") in {"residential", "living_street", "pedestrian", "footway", "cycleway"}
        obs.extend(segments(line, spec.width / 2 + .12, 2 if urban else 0))
    for walk in walks:
        if not ("pts" in walk or "corner" in walk):
            continue
        curb, back = _slab_edges(walk)
        if "corner" in walk:
            # Corner returns often have seven or more curb stations and only
            # three rear vertices. Reserve their whole outline and the apron
            # infill, also when the two polylines cannot be paired.
            corner = walk["corner"]
            for patch in (np.vstack((curb, back)), corner.get("fill"), *corner.get("fills", ())):
                if patch is not None and len(patch):
                    ring = np.asarray(patch)[:, :2]
                    point = ring.mean(axis=0)
                    radius = float(dnp.hypot(*(ring - point).T).max())
                    obs.append((point.tolist(), point.tolist(), radius + .10, 2))
            obs.extend(segments(back, 1.15, 1))
            continue
        mid = (curb + back) / 2
        half = dnp.hypot(*(curb - mid).T)
        for a, b, w, v in zip(mid, mid[1:], half, half[1:]):
            obs.append((a.tolist(), b.tolist(), float(max(w, v)) + .08, 2))
    for row in crossings or ():
        obs.extend(segments([row["a"], row["b"]], float(row["w"]) * .5 + 1.5, 0))
    for line, half in drives:
        obs.extend(segments(line, half + .20, 0))
    for ring in buildings:
        if len(ring) >= 3:
            obs.extend(segments(np.vstack([ring, ring[:1]]), .05, 4))
    for _, records in signs or ():
        for record in records:
            if isinstance(record, dict) and record.get("pos") is not None:
                p = list(record["pos"][:2])
                if len(p) == 2:
                    obs.append((p, p, 1.12, 1))
    return obs


def sections(box, sources, gates, ground, roads=(), walks=(), drives=(), signs=(), buildings=(), crossings=()):
    """Return the observable matched runs in world ENU, also used for offline audits."""
    if not sources:
        return []
    fast.require(0, "boundary_fit")
    ids, inputs = zip(*sorted(sources, key=lambda pair: pair[0]))
    blocks = _blocks(gates, roads, walks, drives, signs, buildings, crossings)
    fitted = fast._ef.boundary_fit(list(inputs), blocks, list(box))
    if not fitted:
        return []
    starts = np.asarray([r[4] for r in fitted])
    ends = np.asarray([r[5] for r in fitted])
    keep = np.flatnonzero(geotiles.box_owns(box, *((starts + ends) * .5).T))
    if not len(keep):
        return []
    a, b = starts[keep], ends[keep]
    near = np.asarray([fitted[i][6:8] for i in keep])
    side = near * np.asarray([fitted[i][3] for i in keep])[:, None, None] / 2
    centre = np.stack([a, (a + b) * .5, b], axis=1)
    offset = np.stack([side[:, 0], side.mean(axis=1), side[:, 1]], axis=1)
    probes = np.stack([centre, centre + offset, centre - offset], axis=2)
    heights = np.asarray(ground(probes.reshape(-1, 2)), float).reshape(-1, 3, 3)
    z = heights[:, ::2, 0]
    mid_z = z.mean(axis=1)
    level = np.stack([z[:, 0], mid_z, z[:, 1]], axis=1)
    burial = np.maximum(.055, (level - heights.min(axis=2)).max(axis=1) + .055)
    out = []
    for j, index in enumerate(keep):
        i, style, h, w, p, q, na, nb, u, head, tail = fitted[index]
        if not np.isfinite(burial[j]) or burial[j] > 3.:
            log.debug("mapped boundary: unsupported ground over %.2f m section", float(dnp.norm(b[j] - a[j])))
            continue
        out.append(dict(fid=ids[i], style=style, height=h, width=w, a=(*p, z[j, 0]), b=(*q, z[j, 1]),
                        na=na, nb=nb, u=u, start=head, end=tail, burial=float(burial[j])))
    return out


def meshes(panels, origin):
    """Visual, reduced-detail and rigid geometry. UVs are in physical metres."""
    fast.require(0, "boundary_mesh")
    offset = np.asarray(origin)
    inputs = [(r["style"], r["height"], r["width"], r["a"] - offset, r["b"] - offset, r["na"], r["nb"],
               r["u"], r["start"], r["end"], r["burial"]) for r in panels]
    return fast._ef.boundary_mesh(inputs)


def write(path, collision_path, panels, origin):
    """One resident shape and a separate distance-parked collider. Empty
    collider means foliage only. The CDAE writer splits 16-bit meshes."""
    import cdae

    near, far, rigid = meshes(panels, origin)
    pos, tri, uv, names, tm = near
    palette = list(dict.fromkeys([*names, *far[3]]))
    far_ids = np.asarray([palette.index(m) for m in far[3]], np.int64)[far[4]]
    materials = ["bne_fr_fence_mat_" + m for m in palette]
    detail = dict(positions=far[0], tris=far[1], uvs=far[2], tri_materials=far_ids)
    cdae.write(path, pos, tri, uvs=uv, material=materials, tri_materials=tm, object_name="boundaries",
               close=False, lods=[(650, detail)])
    xyz, faces, _, _, _ = rigid
    if not len(faces):
        return []
    cdae.write(collision_path, xyz, faces, material="bne_fr_fence_mat_render", collision_only=True,
               collision_vertices=24 * 200, close=False)
    # Group successive short pieces of the same mapped run for broad phase.
    # Each collision solid has exactly six quads.
    xyz = (xyz + origin).reshape(-1, 24, 3)
    return [np.round(np.r_[part.min(axis=(0, 1)) - .01, part.max(axis=(0, 1)) + .01], 3).tolist()
            for part in (xyz[i:i + 8] for i in range(0, len(xyz), 8))]

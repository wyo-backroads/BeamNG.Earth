"""Render-only rock on engineered banks, using the actual TerrainBlock lattice.

The geographic pass supplies a compact clearance mask to each anchor. Run the
existing native connected-face test on drawn terrain, then use the native
TerrainBlock diagonals and wall charts. There is no displacement map, contact
generation, cliff collider, new asset or change to ground physics.
"""
import math

import numpy as np

import cliffmaterial
import cliffstrips
import fast
import geotiles

HALO = 16
LIMIT = cliffstrips.PART_TRIANGLES  # one spare visual part, never displace a real contact
CONTEXT = 32.0


def mapped_walls(frame, layers):
    """Reserve masonry even if no local stone-wall model was generated.

    Reuse the infrastructure cells already visited by the road worker. Lines
    can be simplified, so allow 2.5 m in addition to the grid margin.
    """
    import mapgeom
    walls = []
    for features in layers:
        if features is None or "class" not in features.attrs:
            continue
        kind = features.attrs["class"]
        indices = np.flatnonzero((features.kind == mapgeom.LINE) &
                                 np.isin(kind, ("retaining_wall", "city_wall", "wall")))
        if len(indices):
            xy = features.xy_in(frame)
            for i in indices:
                walls.extend((part[0], 2.5) for part in features.parts(i, xy) if part and len(part[0]) >= 2)
    return walls


def prepare(frame, box, xs, ys, domain, context, roads, rings, structures):
    """Index only supported dry land close to infrastructure, at 1 m pitch.

    A cached mask texel must clear the pavement shoulder or a footprint by
    both its own half diagonal and the receiver's. This also protects a bank
    projected in an anchor with a different grid phase.
    """
    import cliffcuts
    import roads as roadmod
    from cliffrocks import GRID_M, WORLD_M_PER_DEG
    if not domain.any() or not (len(roads.h) or rings):
        return None
    x0, y0 = math.floor(box[0])-HALO, math.floor(box[1])-HALO
    x1, y1 = math.ceil(box[2])+HALO, math.ceil(box[3])+HALO
    if max(x1-x0, y1-y0) > 512:
        return None
    xx, yy = np.meshgrid(np.arange(x0,x1)+.5, np.arange(y0,y1)+.5)
    la, lo, _ = frame.enu_to_geodetic(xx, yy, 0.)
    lo = frame.lon0 + (lo-frame.lon0+180)%360 - 180
    i = np.floor((la*WORLD_M_PER_DEG-ys[0])/GRID_M).astype(int)
    j = np.floor((lo*WORLD_M_PER_DEG-xs[0])/GRID_M).astype(int)
    valid = domain[i,j]
    if not valid.any():
        return None
    xy = np.column_stack((xx[valid], yy[valid]))
    radius = (1.0 + cliffstrips.GROUND_GRID_M) / math.sqrt(2.) + .02
    near = roads.near(xy, CONTEXT)
    blocked = roads.near(xy, cliffcuts.SHOULDER_M + radius)
    if rings:
        polygons = [np.ascontiguousarray(r, float) for r in rings]
        near |= fast._ef.cliff_foundations(polygons, xy, CONTEXT)
        blocked |= fast._ef.cliff_foundations(polygons, xy, .50 + radius)
    if structures:
        blocked |= roadmod._Segs(dict(enumerate(structures))).near(xy, .25 + radius)
    # Canopy alone cannot authorize a wall. Require both a nearby road
    # and an engineered change for those cells.
    permitted = near & ~blocked & (context[i[valid],j[valid]] | roads.near(xy, 10.))
    if not permitted.any():
        return None
    valid[valid] = permitted
    r,c = np.nonzero(valid)
    if not geotiles.box_owns(box, x0+c+.5, y0+r+.5).any():
        return None
    a,b = int(c.min()),int(r.min())
    return dict(mask=valid[b:r.max()+1,a:c.max()+1].copy(), origin=(x0+a,y0+b))


def _chart(tri, frame):
    """The same geographic chart and mineral tint as the detailed cut."""
    import cliffrocks
    import farcliffs
    p, inverse = np.unique(tri.reshape(-1,3), axis=0, return_inverse=True)
    t = np.ascontiguousarray(inverse.reshape(-1,3), np.int64)
    labels = np.zeros(len(t), np.int8)
    axes = farcliffs.projection_axes(p, t, labels)
    lat,lon,h = frame.enu_to_geodetic(*p.T)
    chart = np.column_stack((lon*cliffrocks.WORLD_M_PER_DEG, lat*cliffrocks.WORLD_M_PER_DEG, h))
    blank = np.zeros((len(p),2))
    scales = np.array([[cliffmaterial.WIDTH_M, cliffmaterial.HEIGHT_M, 1., 1.]]*3)
    groups = fast._ef.cliff_far_layout(t, labels, axes, chart, blank, blank, blank, scales)
    pos = np.concatenate([p[g[1]] for g in groups])
    tris = np.concatenate([g[2] for g in groups])
    uv = np.concatenate([g[3] for g in groups])
    rgb = cliffrocks.rock_colors(np.zeros(len(pos),np.int32), family=cliffmaterial.LIMESTONE_CUT)
    colors = np.column_stack((rgb,np.full(len(pos),255,np.uint8)))
    pos[:,2] += cliffstrips.GROUND_CLEARANCE_M
    return pos, tris, uv, colors, None


def project(inputs, source, box, frame, surface, capacity):
    """Recheck steepness on the current terrain and only shade owned cells."""
    if inputs is None or capacity <= 0:
        return []
    import cliffrocks
    mask = inputs['mask']
    ox,oy = inputs['origin']
    corners = geotiles.world_xy_map(source,frame,np.array(
        [[ox,oy],[ox+mask.shape[1],oy],[ox,oy+mask.shape[0]],[ox+mask.shape[1],oy+mask.shape[0]]]))
    step = cliffstrips.GROUND_GRID_M
    lo = np.floor(corners.min(0)/step)*step
    hi = np.ceil(corners.max(0)/step)*step
    x,y = np.meshgrid(*(np.arange(a,b+step,step) for a,b in zip(lo,hi)))
    pts = np.column_stack((x[:-1,:-1].ravel(), y[:-1,:-1].ravel())) + step/2
    centers = geotiles.world_xy_map(frame,source,pts)
    col,row = np.floor(centers-[ox,oy]).astype(int).T
    use = (row>=0) & (col>=0) & (row<mask.shape[0]) & (col<mask.shape[1])
    use[use] = mask[row[use],col[use]]
    owned = geotiles.box_owns(box,*centers.T).reshape(x.shape[0]-1,x.shape[1]-1)
    domain = use.reshape(owned.shape)
    if not (domain & owned).any():
        return []
    # Only sample heights adjacent to a valid mask cell. Unknowns are
    # deliberately left invalid for the native selector and profile tests.
    nodes = np.zeros(x.shape, bool)
    for sl in (slice(1,None),slice(None,-1)):
        for sc in (slice(1,None),slice(None,-1)):
            nodes[sl,sc] |= domain
    h = np.full(x.shape,np.nan)
    h[nodes] = surface.corners(np.column_stack((x[nodes], y[nodes])))
    # Eligibility was already checked against cover and fine exclusions.
    # Use the standard non-bare profile, without a second city dilation.
    neutral = np.full(h.shape,30,np.uint8)
    for core,base in ((48.,38.),(58.,48.),(66.,56.)):
        keep = cliffrocks.qualifying_cells(h, neutral, ~domain, step=step, min_area=26.,
            min_slope=core, city_buffer=0., support_slope=base, min_core_area=6., min_footprint=14.) & owned
        count = int(keep.sum())
        if 2*count <= LIMIT:
            break
    if not count or 2*count > LIMIT:
        return []
    def ground(p):
        i,j = np.rint((p-lo)/step).astype(int).T
        return np.ascontiguousarray(h[j,i])
    # Use the TerrainBlock's alternating diagonals, including negative cells.
    rows,cols = np.nonzero(keep)
    pieces = []
    for j in range(int(rows.min()), int(rows.max())+1, 96):
        sub = cols[(rows>=j)&(rows<j+96)]
        if not len(sub):
            continue
        lower = lo+np.array([sub.min(),j])*step
        upper = lo+np.array([sub.max()+1,min(j+96,h.shape[0]-1)])*step
        faces = cliffstrips.ground_faces(ground,lower,upper)
        u,v = np.rint((faces[:,:,:2].min(1)-lo)/step).astype(int).T
        pieces.append(faces[keep[v,u]])
    return [_chart(np.concatenate(pieces), frame)]

"""Depth-buffered, matched diagnostic projections of the paired compiled geometry."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

W, H = 672, 349
SKY = (240, 246, 249)
PALETTE = ((225, 220, 201), (16, 164, 146), (229, 105, 58))


def unit(a):
    return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-9)


def camera(base, changed):
    """Look toward the densest change. Prefer a clear sightline on a nearby ground road."""
    n = len(base['raw'])
    hit = base['hits'] != changed['hits']
    if not hit.any() and len(base['bank']):
        xy = base['bank'].mean(axis=1)[:, :2]
        x, y = ((xy+n)/2).astype(int).clip(0, n-1).T
        hit[y, x] = True
    if not hit.any():
        hit = base['hits']
    if not hit.any():
        hit = base['rise'] == base['rise'].max()
    j, i = np.unravel_index(gaussian_filter(hit.astype(float), 3.).argmax(), hit.shape)
    target = np.array([2*i-n+1, 2*j-n+1, base['drawn'][j, i]], float)

    xyz = base['ground'].reshape(-1, 3)
    pitch = np.diff(np.unique(xyz[:, 0])).min()
    offset = xyz[:, 0].min()
    x, y = np.rint((xyz[:, :2]-offset)/pitch).astype(int).T
    surface = np.zeros((y.max()+1, x.max()+1))
    surface[y, x] = xyz[:, 2]

    def height(p):
        uv = ((p-offset)/pitch)[..., ::-1]
        return map_coordinates(surface, np.moveaxis(uv, -1, 0), order=1, mode='nearest')

    road = base['roads_xy']
    a = np.radians(np.arange(0., 360., 8.))
    free = np.vstack([target[:2] + r*np.stack((np.cos(a), np.sin(a)), axis=1) for r in (24, 48, 75)])
    points = [np.linspace(p[:2], p[2:4], 1+int(np.ceil(np.linalg.norm(p[2:4]-p[:2])/4))) for p in road]
    candidates = np.vstack([free] + points)
    r = np.linalg.norm(target[:2]-candidates, axis=1)
    keep = (r > 16) & (r < 108) & (abs(candidates).max(axis=1) < n-4)
    road = np.flatnonzero(keep) >= len(free)
    pts, r = candidates[keep], r[keep]
    z = height(pts)+1.5
    t = np.linspace(0., .95, 24)[None, :]
    line = pts[:, None, :]*(1.-t[:, :, None])+target[:2]*t[:, :, None]
    obstruction = (height(line)-z[:, None]*(1.-t)-target[2]*t).max(axis=1)
    pitch = np.degrees(np.arctan2(target[2]-z, r))
    occupied = base['hits'] | changed['hits']
    x, y = ((pts+n)/2).astype(int).T
    score = (np.maximum(obstruction, 0.)*10 + abs(r-42)/20 + abs(pitch-14)/20
             + 3*(~road) + 15*occupied[y, x] + np.maximum(0, abs(pitch)-40))
    k = score.argmin()
    eye = np.r_[pts[k], z[k]]
    forward = unit(target-eye)
    right = unit(np.cross(forward, [0, 0, 1]))
    oblique = unit(np.r_[unit(forward[:2]), -.72])
    heading = np.degrees(np.arctan2(*forward[:2])) % 360
    return eye, forward, oblique, right, heading, bool(road[k])


def project(scene, view, raster, perspective):
    eye, direction, oblique, right, *_ = view
    forward = direction if perspective else oblique
    axes = np.stack((right, np.cross(forward, right), forward), axis=1)
    ground = scene['ground']
    q = ground.reshape(-1, 3) @ axes
    scale = .96*min(W/np.ptp(q[:, 0]), H/np.ptp(q[:, 1]))
    centre = (q.max(axis=0)+q.min(axis=0))*.5
    sun = unit(.85*right-.55*direction+[0., 0., 1.])
    z = np.full(W*H, -np.inf)
    image = np.full((W*H, 3), SKY, np.uint8)
    for tri, colour in zip((ground, scene['face'], scene['bank']), PALETTE):
        if not len(tri):
            continue
        if perspective:
            pts = (tri-eye) @ axes
            visible = np.all(pts[:, :, 2] > 1.25, axis=1)
            pts = pts[visible]
            tri = tri[visible]
            pts[:, :, 2] = 1./pts[:, :, 2]
            pts[:, :, :2] *= pts[:, :, 2:]*(W*.67)
        else:
            pts = (tri @ axes-centre)*[scale, scale, -1.]
        pts[:, :, :2] += (W*.5, H*.5)
        normal = unit(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]))
        # The compiled index buffer is clockwise. Use two-sided geometric light.
        light = .48 + .55*abs(normal @ sun)
        colors = np.clip(light[:, None]*colour, 0, 255).astype(np.uint8)
        for pix, depth, ids in raster(pts, H, W, batch=512 if perspective else 4096):
            np.maximum.at(z, pix, depth)
            show = depth >= z[pix]
            image[pix[show]] = colors[ids[show]]
    return Image.fromarray(image.reshape(H, W, 3))


def preview(dst, row, info, base, changed, raster):
    view = camera(base, changed)
    eye, _, _, _, angle, road = view
    out = Image.new('RGB', (2*W+72, H*2+210), 'white')
    draw = ImageDraw.Draw(out)

    def title(x, y, s, size=16, col='#20374a', bold=False):
        try:
            font = ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), s, col, font=font)

    title(24, 15, f"{row['name'].upper()}    /    {row['region']}    /    {row['group']}    /    {row['split']}", 23, bold=True)
    title(900, 17, 'OFFLINE    •    COMPILED NEAR MESH    /    1.5 m EYE', 16, '#15665d', True)
    for x, label, data in [(24, 'before', base), (W+48, 'after', changed)]:
        f, b = info['face_tris_'+label], info['bank_tris_'+label]
        title(x, 56, f'{label.upper()}      {f:,} fitted triangles    /    {b:,} overlay triangles', 17, bold=True)
        out.paste(project(data, view, raster, False), (x, 88))
        out.paste(project(data, view, raster, True), (x, H+99))
    title(24, 2*H+117, 'Fitted rock', 17, '#07796e', True)
    title(164, 2*H+117, 'Bank overlay', 17, '#bd4926', True)
    where = 'road centreline' if road else 'off-road ground'
    title(348, 2*H+117, f'Looking {angle:05.1f}° from {where}    /    {row["lat"]}, {row["lon"]} sample    /    {info["tile"]}')
    title(24, 2*H+155, 'Same locally graded terrain and views. Diagnostic colours omit client textures, roads, water, buildings, vegetation and contacts.')
    out.save(dst, quality=91, subsampling=0)
    return dict(bearing=round(float(angle), 2), view='road' if road else 'off-road',
                eye_lat=round(info['lat0'] + eye[1]/111150., 6),
                eye_lon=round(info['lon0'] + eye[0]/(111500.*np.cos(np.radians(info['lat0']))), 6),
                eye_east_m=round(eye[0], 2), eye_north_m=round(eye[1], 2), eye_z_m=round(eye[2], 2))

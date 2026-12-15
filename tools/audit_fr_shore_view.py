"""Matched local views of the serialized grid and the measured water reach."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from audit_fr_cliff import raster
from audit_fr_cliff_view import W, H, project, unit


def ribbons(pairs, lo, hi):
    # Diagnostic ruled strips between successive River nodes. The client
    # chooses its own interpolation and render materials.
    a, b = pairs[:, 0], pairs[:, 1]
    n = unit((b-a)[:, [1, 0, 2]] * [-1., 1., 0.])
    # Share one normal at a node where two segments meet.
    normals = {}
    for left, right, normal in zip(a, b, n):
        for end in (left, right):
            normals[tuple(end)] = normals.get(tuple(end), 0.) + normal
    if not normals:
        return np.empty((0, 3, 3))
    x = unit(np.stack([normals[tuple(p)] for p in a])) * (a[:, 3:4]/2.)
    y = unit(np.stack([normals[tuple(p)] for p in b])) * (b[:, 3:4]/2.)
    points = np.stack((a[:, :3]-x, a[:, :3]+x, b[:, :3]-y, b[:, :3]+y), axis=1)
    clipped = []
    for quad in points[:, [0, 1, 3, 2]]:
        poly = list(quad)
        for axis, side, value in ((0, 1, lo[0]), (0, -1, hi[0]), (1, 1, lo[1]), (1, -1, hi[1])):
            vertices = []
            for p, q in zip(poly, poly[1:]+poly[:1]):
                u, v = side*(p[axis]-value), side*(q[axis]-value)
                if u >= 0:
                    vertices.append(p)
                if (u >= 0) != (v >= 0):
                    vertices.append(p + (q-p)*(u/(u-v)))
            poly = vertices
        clipped.extend((poly[0], p, q) for p, q in zip(poly[1:], poly[2:]))
    return np.asarray(clipped).reshape(-1, 3, 3)


def cameras(a, b, known):
    from audit_fr_shore import pits
    x, y = a['x'], a['y']
    pitch = x[1]-x[0]
    if known:
        # Centre the reference on the campground side of the bend.
        j, i = np.argmin(abs(y-4.)), np.argmin(abs(x-94.))
    else:
        change = np.maximum(pits(a['z'])-pits(b['z']), 0.) + .1 * np.abs(a['z']-b['z'])
        val = gaussian_filter(change if change.any() else a['d'] > 0, 6./pitch)
        j, i = np.unravel_index(val.argmax(), val.shape) if val.any() else (len(y)//2, len(x)//2)
    focus = np.array([x[i], y[j], b['z'][j, i]])
    # View across the channel from unchanged dry ground. Include room
    # around the target rather than a close-up of one triangle.
    def sample(v, p):
        ij = (p-[x[0], y[0]])/pitch
        return map_coordinates(v, np.moveaxis(ij[..., ::-1], -1, 0), order=1, mode='nearest')

    ang = np.radians(np.arange(0, 360, 5))
    points = np.vstack([focus[:2] + r*np.column_stack((np.cos(ang), np.sin(ang))) for r in (20, 28, 36, 48)])
    ok = ((points > [x[2], y[2]]) & (points < [x[-3], y[-3]])).all(axis=1)
    points = points[ok]
    z = sample(a['z'], points) + 1.5
    t = np.linspace(0., .94, 32)[None, :]
    path = points[:, None, :]*(1-t[:, :, None]) + focus[:2]*t[:, :, None]
    heights = sample(np.maximum(a['z'], b['z']), path)
    sight = z[:, None]*(1-t) + (focus[2]+.3)*t
    obstruction = (heights - sight).max(axis=1)
    over_water = np.mean(sample(a['d'], path) > 0, axis=1)
    score = (15*np.maximum(0., obstruction) + abs(z-focus[2])*.16 + abs(np.linalg.norm(points-focus[:2], axis=1)-30.)/26.
             + 20*(sample(a['d'], points) != 0) + 50*abs(sample(b['z'], points)+1.5-z) - 4*over_water)
    k = score.argmin()
    eye = np.r_[points[k], z[k]]
    direction = unit(focus-eye)
    right = unit(np.cross(direction, [0., 0., 1.]))
    oblique = unit(np.r_[unit(direction[:2]), -1.25])
    bearing = np.degrees(np.arctan2(*direction[:2])) % 360.
    return (eye, direction, oblique, right), bearing, focus


def scene(s, focus, perspective):
    import fast
    x, y = s['x'], s['y']
    pitch = x[1]-x[0]
    r = 75 if perspective else 34
    lo = np.maximum(focus[:2]-r, [x[0], y[0]])
    hi = np.minimum(focus[:2]+r, [x[-1], y[-1]])
    def corners(xy):
        i, j = np.rint((xy-[x[0], y[0]])/pitch).astype(int).T
        return s['z'][j, i]
    ground = fast._ef.cliff_terrain_faces(tuple(lo), tuple(hi), pitch, corners).reshape(-1, 3, 3)
    water = ribbons(s['pairs'], lo, hi)
    # The diagnostic perspective renderer drops triangles straddling
    # its near plane. Keep the long node strips narrow there.
    for _ in range(5 if perspective and len(water) else 0):
        mid = (water + np.roll(water, -1, axis=1))*.5
        water = np.concatenate((water, mid), axis=1)[:, [[0, 3, 5], [1, 4, 3], [2, 5, 4], [3, 4, 5]]].reshape(-1, 3, 3)
    return dict(ground=ground, face=water, bank=[])


def preview(a, b, target, tag, metrics):
    camera, bearing, focus = cameras(a, b, tag.startswith('08_'))
    out = Image.new('RGB', (2*W+72, 2*H+210), 'white')
    draw = ImageDraw.Draw(out)
    def text(x, y, s, size=16, col='#20374a', bold=False):
        try:
            font = ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), s, col, font=font)

    title = 'Peyreleau   /   08' if tag.startswith('08_') else tag.upper()
    text(24, 15, f'{title}    /    riverbanks    /    {metrics["pitch"]} m grid', 23, bold=True)
    text(892, 17, 'OFFLINE    •    TERRAINBLOCK    /    RIVER NODES', 16, '#15665d', True)
    for start, label, s in [(24, 'before', a), (W+48, 'after', b)]:
        text(start, 56, f'{label.upper()}     /     {metrics["teeth_"+label]:,} dry-bank dips in 240 m window', 17, bold=True)
        for perspective in (False, True):
            panel = project(scene(s, focus, perspective), camera, raster, perspective)
            out.paste(panel, (start, H+99 if perspective else 88))
    text(24, 2*H+117, 'Water ribbon', 17, '#07796e', True)
    eye = camera[0]
    text(195, 2*H+117, f'Looking {bearing:05.1f}°    /    upper oblique    /    lower 1.5 m eye at E {eye[0]:+.1f}, N {eye[1]:+.1f} m from pin')
    text(24, 2*H+155, 'Terrain triangles from serialized heights. Water joins sampled nodes linearly. No client shaders, roads, buildings, trees or distant terrain.')
    out.save(target, quality=92, subsampling=0)
    return round(float(bearing), 2)

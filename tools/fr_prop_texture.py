"""Write small normal maps from the hand-authored height patterns of French props."""

import numpy as np


def write_normal(path, rgb, relief):
    """Create a wrap-safe tangent-space surface and average normals per mip."""
    import bc7

    height = np.asarray(rgb, dtype=np.float64).mean(axis=2) / 255.
    across = (np.roll(height, 1, 1) - np.roll(height, -1, 1)) * relief
    vertical = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * relief
    vectors = np.stack((across, vertical, np.ones_like(height)), axis=2)
    levels = []
    while True:
        vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
        levels.append(bc7.encode(np.rint((vectors * .5 + .5) * 255).astype(np.uint8)))
        if len(vectors) == 1:
            break
        vectors = vectors.reshape(len(vectors)//2, 2, len(vectors)//2, 2, 3).mean(axis=(1, 3))
    size = len(height)
    path.write_bytes(bc7.header(size, size, len(levels), dxgi=bc7.DXGI_BC7_UNORM) + b''.join(levels))

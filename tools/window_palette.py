"""Keep emissive building glazing in the white-to-warm-amber range."""

import numpy as np
from PIL import Image


_LUMA = np.array((.2126, .7152, .0722), dtype=np.float32)


def natural_glow(image):
    """Retain the room mask and brightness while softening its light colour."""
    pixels = np.asarray(image.convert('RGB'), dtype=np.float32)
    peak = pixels.max(axis=-1)
    tint = (pixels[..., 0] - pixels[..., 2]) / np.maximum(peak, 1)
    warm = np.clip(tint / .60, 0, 1)
    cool = np.clip(-tint / .20, 0, 1)
    white = np.stack((1 - .06 * cool, 1 - .13 * warm - .025 * cool, 1 - .26 * warm), axis=-1)
    level = np.minimum(255, (pixels @ _LUMA) / (white @ _LUMA))
    return Image.fromarray(np.rint(white * level[..., None]).astype(np.uint8))

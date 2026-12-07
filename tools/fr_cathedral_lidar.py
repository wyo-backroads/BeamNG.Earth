"""Measure supported roof and tower shapes from IGN's 50 cm height-above-ground grid.

Used by the offline cathedral catalogue build. Requires numpy, scipy and pyproj.
Raster peaks are lower-bound evidence. Small or poorly scanned tips can be missed.
"""

from http.client import IncompleteRead
import math
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from pyproj import Transformer
from scipy import ndimage


SOURCE = "https://geoservices.ign.fr/lidarhd"
WMS = "https://data.geopf.fr/wms-r"
LAYER = "IGNF_LIDAR-HD_MNH_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
CELL_M = 0.5
MAX_GRID = 512
MIN_TOWER_CELLS = 12
MAX_TOWERS = 3
MIN_TOWER_SEPARATION_M = 8
_LAMBERT = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
_WGS84 = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)
_NEIGHBOURS = np.ones((3, 3), bool)
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST = 0.0


def _shape(bounds):
    left, bottom, right, top = bounds
    return round((top - bottom) / CELL_M), round((right - left) / CELL_M)


def _wait_for_request():
    """Respect the anonymous WMS limit of one request per second across workers."""
    global _LAST_REQUEST
    with _REQUEST_LOCK:
        delay = 1.1 - (time.monotonic() - _LAST_REQUEST)
        if delay > 0:
            time.sleep(delay)
        _LAST_REQUEST = time.monotonic()


def fetch_raster(bounds):
    height, width = _shape(bounds)
    if not (1 <= height <= MAX_GRID and 1 <= width <= MAX_GRID):
        raise ValueError("IGN grid outside supported dimensions")
    query = urlencode({
        "SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": LAYER,
        "STYLES": "", "CRS": "EPSG:2154", "BBOX": ",".join(map(str, bounds)),
        "WIDTH": width, "HEIGHT": height, "FORMAT": "image/x-bil;bits=32",
    })
    request = Request(f"{WMS}?{query}", headers={"User-Agent": "BeamNG.Earth offline cathedral catalogue"})
    size = height * width * 4
    for attempt in range(3):
        _wait_for_request()
        try:
            with urlopen(request, timeout=25) as response:
                if response.headers.get_content_type() != "image/x-bil":
                    raise ValueError("IGN WMS returned a non-raster response")
                data = response.read(size + 1)
            if len(data) != size:
                raise ValueError("IGN WMS raster has an unexpected length")
            return np.frombuffer(data, dtype="<f4").reshape(height, width)
        except HTTPError as error:
            if attempt == 2 or error.code not in (429, 500, 502, 503, 504):
                raise
            retry_after = error.headers.get("Retry-After", "")
            delay = min(15, int(retry_after)) if retry_after.isdecimal() else 2 ** attempt
        except (URLError, TimeoutError, IncompleteRead):
            if attempt == 2:
                raise
            delay = 2 ** attempt
        time.sleep(delay)


def _project(polygons):
    projected = []
    for polygon in polygons:
        rings = []
        for ring in polygon:
            coords = np.asarray(ring, dtype=np.float64)
            if coords.ndim != 2 or coords.shape[0] < 3 or coords.shape[1] != 2:
                raise ValueError("invalid cathedral footprint ring")
            if not np.isfinite(coords).all() or (np.abs(coords) > (180, 90)).any():
                raise ValueError("invalid longitude or latitude")
            rings.append(np.column_stack(_LAMBERT.transform(*coords.T, errcheck=True)))
        if not rings:
            raise ValueError("empty cathedral footprint polygon")
        projected.append(rings)
    return projected


def _in_ring(ring, x, y):
    """Even-odd crossing test at the raster's cell centres."""
    filled = np.zeros((len(y), len(x)), bool)
    for (x0, y0), (x1, y1) in zip(ring, np.roll(ring, -1, axis=0)):
        if y0 != y1:
            rows = (y0 > y) != (y1 > y)
            crossing = x0 + (y[rows] - y0) * (x1 - x0) / (y1 - y0)
            filled[rows] ^= x[None, :] < crossing[:, None]
    return filled


def _footprint_mask(polygons, x, y):
    mask = np.zeros((len(y), len(x)), bool)
    for outer, *holes in polygons:
        inside = _in_ring(outer, x, y)
        for hole in holes:
            inside &= ~_in_ring(hole, x, y)
        mask |= inside
    return mask


def _tower_width(surface, row, col, roof, peak):
    # Use the tower's shoulder, below a narrow tip. A local radius keeps the
    # width from growing into an adjacent tower or a distant transept.
    mask = np.zeros(surface.shape, bool)
    rows, cols = np.ogrid[:surface.shape[0], :surface.shape[1]]
    near = (rows - row) ** 2 + (cols - col) ** 2 <= (8 / CELL_M) ** 2
    lower = max(roof + 3, peak - max(12, 0.65 * (peak - roof)))
    np.greater_equal(surface, lower, where=near, out=mask)
    labels, _ = ndimage.label(mask, structure=_NEIGHBOURS)
    label = labels[row, col]
    if label == 0:
        return 1.5
    area = np.count_nonzero(labels == label) * CELL_M ** 2
    return float(np.clip(math.sqrt(area) / 2, 1.5, 6.5))


def _measure_towers(values, mask, roof, x, y):
    smoothed = ndimage.median_filter(values, size=3)
    # A substantial contiguous area is evidence of a tower. A very tall
    # single cell can instead be noise in the survey and should not win.
    supported = np.where(values <= smoothed + 5, values, smoothed)
    interior = ndimage.distance_transform_edt(mask) * CELL_M >= 1.25
    highest = float(smoothed.max())
    # A strong high tower increases the threshold enough to reject ordinary
    # ridge crowns, while keeping shorter towers plausible on the same church.
    cutoff = roof + max(10, min(18, 0.33 * (highest - roof)))
    if highest < cutoff:
        return []
    selected = []
    for level in (*np.arange(highest, cutoff, -3), cutoff):
        components, _ = ndimage.label((smoothed >= level) & mask, structure=_NEIGHBOURS)
        sizes = np.bincount(components.ravel())
        candidates = []
        for key, slc in enumerate(ndimage.find_objects(components), 1):
            if sizes[key] < MIN_TOWER_CELLS or any(components[r, c] == key for _, r, c in selected):
                continue
            area = (components[slc] == key) & interior[slc]
            if not area.any():
                continue
            local = np.where(area, supported[slc], -np.inf)
            r, c = np.unravel_index(np.argmax(local), local.shape)
            candidates.append((float(local[r, c]), r + slc[0].start, c + slc[1].start))
        for peak, row, col in sorted(candidates, key=lambda c: (-c[0], c[1], c[2])):
            separated = all(CELL_M * math.hypot(row - r, col - c) >= MIN_TOWER_SEPARATION_M
                            for _, r, c in selected)
            if separated:
                selected.append((peak, row, col))
            if len(selected) == MAX_TOWERS:
                break
        if len(selected) == MAX_TOWERS:
            break
    out = []
    for peak, row, col in sorted(selected, key=lambda c: (-c[0], c[1], c[2])):
        lon, lat = _WGS84.transform(x[col], y[row])
        out.append({"lat": round(lat, 7), "lon": round(lon, 7), "peak_m": round(peak, 1),
                    "half_width_m": round(_tower_width(smoothed, row, col, roof, peak), 2)})
    return out


def measure(polygons, *, fetch=fetch_raster):
    """Return a roof height and up to three surveyed tower candidates.

    Each polygon is a sequence of exterior and hole rings in longitude,
    latitude order. None means the footprint lacks usable surface coverage.
    Loading or response errors propagate so the builder can retry them later.
    """
    projected = _project(polygons)
    rings = [ring for ring, *_ in projected]
    if not rings:
        return None
    exteriors = np.concatenate(rings)
    left, bottom = np.floor(exteriors.min(axis=0) / CELL_M) * CELL_M
    right, top = np.ceil(exteriors.max(axis=0) / CELL_M) * CELL_M
    bounds = (left, bottom, right, top)
    height, width = _shape(bounds)
    if not (4 <= height <= MAX_GRID and 4 <= width <= MAX_GRID):
        return None
    x = left + CELL_M * (np.arange(width) + 0.5)
    y = top - CELL_M * (np.arange(height) + 0.5)
    mask = _footprint_mask(projected, x, y)
    count = np.count_nonzero(mask)
    if count < 64:
        return None
    raster = np.asarray(fetch(bounds), np.float32)
    if raster.shape != (height, width):
        raise ValueError("IGN WMS raster shape doesn't match the requested grid")
    valid = mask & np.isfinite(raster) & (raster >= -2) & (raster <= 220)
    elevated = valid & (raster >= 4)
    if np.count_nonzero(valid) < 0.80 * count or np.count_nonzero(elevated) < 0.55 * count:
        return None
    roof = float(np.percentile(raster[elevated], 70))
    values = np.where(elevated, raster, 0)
    return {"roof_m": round(roof, 1), "towers": _measure_towers(values, mask, roof, x, y)}

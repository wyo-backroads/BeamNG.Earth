"""Build the compact historic-district boundaries used for French street paving.

Source: Ministère de la Culture, Sites patrimoniaux remarquables (AC4),
published by IGN / Géoportail de l'urbanisme. Bundled extract: 6 December 2026.
Licence Ouverte: https://www.geoportail-urbanisme.gouv.fr/cgu/

The official boundaries indicate heritage protection. This selection keeps
compact SPR polygon components as candidates for street paving inference.
The output is a list of GeoJSON Polygon coordinates in longitude/latitude
order. Shapely 2 is needed for the offline build.
"""

import argparse
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
from urllib.parse import urlencode
from urllib.request import urlopen

from shapely import make_valid, set_precision
from shapely.geometry import shape


ROOT = Path(__file__).resolve().parents[1]
WFS = "https://data.geopf.fr/wfs/ows"
QUERY = {
    "SERVICE": "WFS",
    "VERSION": "2.0.0",
    "REQUEST": "GetFeature",
    "TYPENAMES": "wfs_sup:assiette_sup_s",
    "CQL_FILTER": "suptype='ac4'",
    "PROPERTYNAME": "typeass,the_geom",
    "outputFormat": "application/json",
    "srsName": "EPSG:4326",
}
METRES_PER_DEGREE = 111195
MIN_AREA_M2 = 3000
MAX_AREA_M2 = 4_000_000
MAX_SPAN_M = 4500


def _read(source):
    if source is None:
        with urlopen(f"{WFS}?{urlencode(QUERY)}", timeout=90) as response:
            data = json.load(response)
    else:
        opener = gzip.open if source.suffix == ".gz" else open
        with opener(source, "rt", encoding="utf-8") as response:
            data = json.load(response)
    if data.get("type") != "FeatureCollection":
        raise ValueError("expected an AC4 GeoJSON FeatureCollection")
    features = data["features"]
    for name in ("numberMatched", "totalFeatures"):
        expected = data.get(name)
        if isinstance(expected, int) and expected != len(features):
            raise ValueError(f"incomplete AC4 extract: received {len(features)} of {expected} features")
    return features


def _polygons(geometry):
    if geometry.geom_type == "Polygon" and not geometry.is_empty:
        yield geometry
    elif geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        for part in geometry.geoms:
            yield from _polygons(part)


def _compact(geometry):
    left, bottom, right, top = geometry.bounds
    if not (-180 <= left < right <= 180 and -90 <= bottom < top <= 90):
        return False
    lon_metres = METRES_PER_DEGREE * math.cos(math.radians((bottom + top) / 2))
    return (
        MIN_AREA_M2 <= geometry.area * lon_metres * METRES_PER_DEGREE <= MAX_AREA_M2
        and max((right - left) * lon_metres, (top - bottom) * METRES_PER_DEGREE) <= MAX_SPAN_M
    )


def build(features):
    unique = {}
    for feature in features:
        raw = feature.get("geometry")
        if not raw or raw.get("type") not in {"Polygon", "MultiPolygon"}:
            continue
        label = str(feature["properties"].get("typeass") or "").strip().lower()
        if unicodedata.normalize("NFD", label).encode("ascii", "ignore") != b"perimetre du spr":
            continue
        geometry = shape(raw)
        if not geometry.is_valid:
            geometry = make_valid(geometry)
        for part in _polygons(geometry):
            if not _compact(part):
                continue
            # Submetre simplification and 1e-6 degree precision keep tile lookups small.
            simplified = part.simplify(6e-6, preserve_topology=True)
            for polygon in _polygons(set_precision(simplified, 1e-6)):
                canonical = polygon.normalize()
                unique[canonical.wkb] = canonical
    return [
        [list(ring.coords) for ring in (polygon.exterior, *polygon.interiors)]
        for polygon in sorted(unique.values(), key=lambda part: (part.bounds, part.wkb))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="local WFS GeoJSON snapshot")
    parser.add_argument("--out", type=Path, default=ROOT / "server/fr_historic_districts.json.gz")
    args = parser.parse_args()
    features = _read(args.source)
    districts = build(features)
    if not districts:
        raise ValueError("no compact French historic districts in the AC4 extract")
    payload = json.dumps(districts, separators=(",", ":"), allow_nan=False).encode("ascii")
    with TemporaryDirectory(dir=args.out.parent) as staging:
        output = Path(staging) / args.out.name
        output.write_bytes(gzip.compress(payload, mtime=0))
        output.replace(args.out)
    print(f"{len(districts):,} polygon components from {len(features):,} AC4 records")


if __name__ == "__main__":
    main()

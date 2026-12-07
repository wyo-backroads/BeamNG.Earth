"""Bundled French cathedral evidence from the offline survey refresh."""

from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
import logging
import math
from pathlib import Path
import re
import unicodedata


PATH = Path(__file__).with_name("fr_cathedral_measurements.json.gz")
_LOG = logging.getLogger(__name__)
_OSM_ID = re.compile(r"[wr][1-9][0-9]*$")
_STYLES = {"gothic", "romanesque", "renaissance", "baroque", "neoclassical"}
_LAYOUTS = {"twin_spire", "crossing_spire", "single_spire", "square_towers"}


@dataclass(frozen=True)
class Tower:
    lat: float
    lon: float
    half_width_m: float
    peak_m: float | None


@dataclass(frozen=True)
class Cathedral:
    id: str
    center: tuple[float, float]
    style: str | None
    height_m: float | None
    height_source: str | None
    eave_m: float | None
    roof_m: float | None
    layout: str | None
    towers: tuple[Tower, ...]
    body_only: bool = False

    @property
    def measured_peak(self):
        """Highest supported survey return. The raster can miss a narrow tip."""
        return max((tower.peak_m for tower in self.towers if tower.peak_m is not None), default=0.)

    def near(self, lat, lon, radius=120.):
        ref_lat, ref_lon = self.center
        return math.hypot((lat - ref_lat) * 111_200,
                          (lon - ref_lon) * 111_200 * math.cos(math.radians(ref_lat))) <= radius


def _number(value, low, high):
    return float(value) if type(value) in (float, int) and low <= value <= high else None


def _name(value):
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c))))


def _index_aliases(aliases):
    result = {}
    for key, record in aliases:
        if key:
            # A shared notice or conflicting ID has no unambiguous match.
            result[key] = record if key not in result or result[key] is record else None
    return result


@lru_cache(maxsize=1)
def _indices():
    try:
        with gzip.open(PATH, "rt", encoding="utf-8") as stream:
            bundle = json.load(stream)
        if bundle["version"] != 1:
            raise ValueError("unsupported French cathedral data version")
        identities, entities, notices = [], [], []
        by_name = {}
        for row in bundle["records"]:
            if not _OSM_ID.fullmatch(row["id"]):
                raise ValueError("invalid cathedral outline identifier")
            lat, lon = row["center"]
            if _number(lat, -90., 90.) is None or _number(lon, -180., 180.) is None:
                raise ValueError("invalid cathedral outline coordinates")
            towers = []
            for tower in row["towers"]:
                width = _number(tower["half_width_m"], .65, 14.)
                tlat = _number(tower["lat"], -90., 90.)
                tlon = _number(tower["lon"], -180., 180.)
                if width is not None and tlat is not None and tlon is not None:
                    towers.append(Tower(tlat, tlon, width, _number(tower.get("peak_m"), 12., 200.)))
            record = Cathedral(
                row["id"], (lat, lon),
                row["style"] if row["style"] in _STYLES else None,
                _number(row["height_m"], 10., 200.) if row["height_source"] in {"documented", "osm"} else None,
                row["height_source"], _number(row["eave_m"], 3., 85.), _number(row["roof_m"], 5., 115.),
                row["layout"] if row["layout"] in _LAYOUTS else None, tuple(towers[:3]), row.get("body_only") is True,
            )
            identities.extend((key, record) for key in (row["id"], *row["osm_ids"]) if _OSM_ID.fullmatch(key))
            entities.append((row["wikidata"], record))
            name = _name(row["name"])
            notices.append(((row["heritage_ref"], name) if row["heritage_ref"] and name else None, record))
            if name and re.match(r"^(?:co |basilique )?cathedrale? ", name):
                by_name.setdefault(name, []).append(record)
        return _index_aliases(identities), _index_aliases(entities), _index_aliases(notices), by_name
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _LOG.warning("French cathedral catalogue unavailable: %s", exc)
        return {}, {}, {}, {}


def match(attrs, lat=None, lon=None, *, source=None):
    """Match building evidence to an outline. Never classify the closest building by location alone."""
    source = source or attrs.get("_src_way")
    tag = attrs.get("wikidata")
    reference = attrs.get("ref:mhs")
    if not (source or tag or reference or attrs.get("name")):
        return None
    identities, entities, notices, by_name = _indices()
    record = identities.get(source.split("@", 1)[0]) if isinstance(source, str) else None
    if record is None and tag and (not source or attrs.get("class") == "cathedral"
                                  or attrs.get("building") == "cathedral"):
        record = entities.get(tag)
    if record:
        return record if lat is None or lon is None or record.near(lat, lon) else None
    if lat is None or lon is None:
        return None
    name = _name(attrs.get("name"))
    record = notices.get((reference, name)) if reference else None
    if record and record.near(lat, lon, 45.):
        return record
    # Old decoded tiles may supply only the mapped name. Require a unique nearby
    # copy of an explicit cathedral name. A different OSM outline stays separate.
    if source:
        return None
    candidates = [item for item in by_name.get(name, ()) if item.near(lat, lon, 45.)]
    return candidates[0] if len(candidates) == 1 else None

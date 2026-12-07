"""Build the French cathedral bundle offline from a pinned OSM snapshot and IGN measurements.

Run this on the data-building machine, then bundle the result with the game.
Pass --offline to replay the same snapshot from the completed survey cache.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "server/fr_cathedral_measurements.json.gz"
DEFAULT_AUTHORITIES = Path(__file__).with_name("fr_cathedral_survey_refs.json")
IGN_SOURCE = "https://geoservices.ign.fr/lidarhd"
OSM_ID = re.compile(r"[wr][1-9]\d*")
VALID_LAYOUTS = {"twin_spire", "crossing_spire", "single_spire", "square_towers"}
MAX_MATCH_DISTANCE_M = 175
MIN_RETAINED_SHARE = .8
MAX_REVIEW_PEAK_DIFFERENCE_M = 10


class IncompleteRefresh(ValueError):
    """A build did not have enough complete input to replace the previous bundle."""


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def number(value, lo, hi):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value <= hi:
        return round(value, 3)
    return None


def height(value):
    return number(value, 1, 220)


def point(value):
    if isinstance(value, (list, tuple)) and len(value) == 2:
        lat = number(value[0], -90, 90)
        lon = number(value[1], -180, 180)
        if lat is not None and lon is not None:
            return [round(value[0], 7), round(value[1], 7)]
    return None


def ids(record):
    return {record["id"], *record.get("osm_ids", ())}


def identities(record):
    tokens = ids(record)
    for key in ("wikidata", "heritage_ref"):
        if record.get(key):
            tokens.add(f"{key}:{record[key]}")
    return tokens


def distance(a, b):
    lat = math.radians((a[0] + b[0]) / 2)
    return 111_195 * math.hypot(a[0] - b[0], (a[1] - b[1]) * math.cos(lat))


def documented_matches(candidate, authorities):
    # A monument notice can cover both the cathedral and an adjacent cloister.
    # An OSM ID is strongest. A heritage or Wikidata ID needs spatial support.
    exact = [row for row in authorities if ids(candidate) & ids(row)]
    if exact:
        return exact
    center = candidate["center"]
    return [row for row in authorities
            if point(row.get("center")) is not None
            and distance(center, row["center"]) <= MAX_MATCH_DISTANCE_M
            and any(candidate.get(key) and candidate[key] == row.get(key) for key in ("wikidata", "heritage_ref"))]


def inside_ring(lon, lat, ring):
    inside = False
    x0, y0 = ring[-1]
    for x1, y1 in ring:
        if (y0 > lat) != (y1 > lat) and lon < (x1 - x0) * (lat - y0) / (y1 - y0) + x0:
            inside = not inside
        x0, y0 = x1, y1
    return inside


def supported_towers(rows, polygons):
    towers = []
    for row in rows:
        center = point([row.get("lat"), row.get("lon")])
        width = number(row.get("half_width_m"), 1, 30)
        if center is None or width is None:
            continue
        lat, lon = center
        if not any(inside_ring(lon, lat, outer) and not any(inside_ring(lon, lat, hole) for hole in holes)
                   for outer, *holes in polygons):
            continue
        tower = {"lat": lat, "lon": lon, "half_width_m": width}
        peak = height(row.get("peak_m"))
        if peak is not None:
            tower["peak_m"] = peak
        towers.append(tower)
    return sorted(towers, key=lambda row: (-row["lat"], row["lon"]))


def measurements(candidate, cache, vintage, digest, measure):
    fingerprint = hashlib.sha256(json_bytes([vintage, digest, candidate["polygons"]])).hexdigest()
    path = cache / f"{fingerprint}.json"
    cached = path.exists()
    if cached:
        result = json.loads(path.read_bytes())
    elif measure is None:
        raise IncompleteRefresh("survey result not cached")
    else:
        result = measure(candidate["polygons"])
    if result is not None and (not isinstance(result, dict) or not isinstance(result.get("towers"), list)):
        raise IncompleteRefresh("survey returned an invalid result")
    if not cached:
        atomic_write(path, json_bytes(result))
    return result


def build_record(candidate, authorities, survey):
    issues = []
    matching = documented_matches(candidate, authorities)
    document = matching[0] if len(matching) == 1 else {}
    if len(matching) > 1:
        issues.append("multiple_documented_records")
    if document and point(document.get("center")) is not None and distance(
            candidate["center"], document["center"]) > MAX_MATCH_DISTANCE_M:
        issues.append("documented_coordinates_conflict")
        document = {}

    mapped_heights = [height(candidate.get("height_m")), *(height(value) for value in candidate.get("part_heights_m", []))]
    mapped = max((value for value in mapped_heights if value is not None), default=None)
    surveyed = height(document.get("height_m"))
    if surveyed is not None and mapped is not None and abs(surveyed - mapped) > MAX_REVIEW_PEAK_DIFFERENCE_M:
        issues.append("mapped_height_conflicts_with_documentation")

    polygons = candidate["polygons"]
    survey_roof = height((survey or {}).get("roof_m"))
    survey_towers = supported_towers((survey or {}).get("towers", []), polygons)
    peaks = [tower["peak_m"] for tower in survey_towers if "peak_m" in tower]
    # A coherent roof above the tagged total, or two independent taller tower
    # clusters, is evidence that a generic OSM height described only the body.
    body_only = surveyed is None and mapped is not None and (
        (survey_roof is not None and survey_roof > mapped + 4)
        or sum(peak > mapped + 8 for peak in peaks) >= 2
    )
    if body_only:
        issues.append("mapped_height_likely_body_only")
        mapped = None
    total = surveyed if surveyed is not None else mapped
    if total is None:
        issues.append("no_documented_or_mapped_tip_height")
    if not survey_towers:
        issues.append("no_supported_survey_towers")
    if survey_roof is None:
        issues.append("no_supported_survey_roof")
    if total is not None:
        if peaks and total - max(peaks) > MAX_REVIEW_PEAK_DIFFERENCE_M:
            issues.append("survey_tip_below_reported_height")
        if peaks and max(peaks) > total + 4:
            issues.append("survey_tip_above_reported_height")
            survey_towers = [tower for tower in survey_towers if tower.get("peak_m", 0) <= total + 4]
        if survey_roof is not None and survey_roof > total + 4:
            issues.append("survey_roof_above_reported_height")
            survey_roof = None

    documented_towers = supported_towers(document.get("towers", []), polygons)
    if len(documented_towers) != len(document.get("towers", [])):
        issues.append("documented_tower_outside_footprint")
    eave = height(document.get("eave_m"))
    if eave is not None and total is not None and eave >= total:
        issues.append("documented_eave_at_or_above_tip")
        eave = None
    style = document.get("style") or candidate.get("style")
    if not style:
        issues.append("no_architecture_style")
    elif document.get("style") and candidate.get("style") and document["style"] != candidate["style"]:
        issues.append("architecture_style_conflict")
    layout = document.get("layout")
    if layout not in VALID_LAYOUTS:
        layout = None
        if survey_towers:
            issues.append("tower_layout_needs_confirmation")

    urls = set(candidate.get("source_urls", [])) | set(document.get("source_urls", []))
    if survey_roof is not None or survey_towers:
        urls.add(IGN_SOURCE)
    return {
        "id": candidate["id"],
        "osm_ids": sorted(ids(candidate) | ids(document) if document else ids(candidate)),
        "name": candidate["name"],
        "center": candidate["center"],
        "style": style,
        "height_m": total,
        "height_source": "documented" if surveyed is not None else "osm" if mapped is not None else None,
        "body_only": body_only,
        "eave_m": eave,
        "roof_m": survey_roof,
        "layout": layout,
        "towers": documented_towers or survey_towers,
        "wikidata": document.get("wikidata") or candidate.get("wikidata"),
        "heritage_ref": document.get("heritage_ref") or candidate.get("heritage_ref"),
        "source_urls": sorted(urls),
    }, document.get("id"), issues


def build(candidates, authorities, output, review, cache, vintage, measure, minimum_sites=100, workers=2):
    if len(candidates) < minimum_sites:
        raise IncompleteRefresh(f"only {len(candidates)} cathedral candidates, expected at least {minimum_sites}")
    if any(not OSM_ID.fullmatch(row["id"]) or not row["polygons"] or point(row["center"]) is None
           for row in candidates):
        raise IncompleteRefresh("candidate inventory contains an invalid identity, footprint, or center")
    source_ids = [osm_id for row in candidates for osm_id in ids(row)]
    if not all(OSM_ID.fullmatch(osm_id) for osm_id in source_ids) or len(source_ids) != len(set(source_ids)):
        raise IncompleteRefresh("candidate inventory contains invalid or duplicate OSM IDs")
    if len({row["id"] for row in authorities}) != len(authorities):
        raise IncompleteRefresh("duplicate authoritative OSM IDs")

    lidar_file = Path(__file__).with_name("fr_cathedral_lidar.py")
    digest = hashlib.sha256(lidar_file.read_bytes()).hexdigest()

    def resolve(candidate):
        try:
            survey = measurements(candidate, cache, vintage, digest, measure)
        except (OSError, ValueError) as exc:
            return candidate, None, str(exc)
        return candidate, survey, None

    records, issues, failures, matched = [], [], [], set()
    # IGN request starts are spaced in the raster adapter. Bounded overlap hides response latency.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        work = executor.map(resolve, sorted(candidates, key=lambda row: row["id"]))
        for index, (candidate, survey, error) in enumerate(work, 1):
            if error is not None:
                failures.append({"id": candidate["id"], "reason": error})
            record, document_id, flags = build_record(candidate, authorities, survey)
            records.append(record)
            if document_id:
                matched.add(document_id)
            if flags:
                issues.append({"id": record["id"], "name": record["name"], "issues": flags})
            if index % 20 == 0:
                print(f"Processed {index}/{len(candidates)} cathedral surveys", flush=True)

    all_ids = [osm_id for row in records for osm_id in row["osm_ids"]]
    outcome = []
    if failures:
        outcome.append(f"{len(failures)} survey requests could not be completed")
    if len(all_ids) != len(set(all_ids)):
        outcome.append("a documented alias matched more than one cathedral")
    if output.exists():
        previous = json.loads(gzip.decompress(output.read_bytes()))["records"]
        new_ids = set().union(*(identities(row) for row in records))
        kept = sum(bool(identities(row) & new_ids) for row in previous)
        if kept < len(previous) * MIN_RETAINED_SHARE:
            outcome.append(f"only {kept} of {len(previous)} previously bundled identities still match")
        current_heights = set().union(*(identities(row) for row in records if row["height_source"] == "documented"))
        if any(row.get("height_source") == "documented" and not (identities(row) & current_heights) for row in previous):
            outcome.append("the refresh would remove previously documented cathedral heights")

    report = {
        "version": 1,
        "survey_vintage": vintage,
        "candidates": len(records),
        "documented_heights": sum(row["height_source"] == "documented" for row in records),
        "mapped_heights": sum(row["height_source"] == "osm" for row in records),
        "survey_roofs": sum(row["roof_m"] is not None for row in records),
        "positions": sum(bool(row["towers"]) for row in records),
        "review": issues,
        "unmatched_documentation": sorted({row["id"] for row in authorities} - matched),
        "failed_surveys": failures,
        "blocking_issues": outcome,
    }
    atomic_write(review, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode())
    if outcome:
        raise IncompleteRefresh("; ".join(outcome) + f"; see {review}; existing bundle retained")
    atomic_write(output, gzip.compress(json_bytes({"version": 1, "records": records}), mtime=0))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osm", type=Path, required=True, help="pinned OSM input or canonical candidate JSON")
    parser.add_argument("--heritage", type=Path, help="optional pinned Mérimée catalogue")
    parser.add_argument("--authorities", type=Path, default=DEFAULT_AUTHORITIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--review", type=Path, default=ROOT / "build/fr_cathedral_review.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "build/fr_cathedral_surveys")
    parser.add_argument("--survey-vintage", required=True, help="IGN snapshot label, also used as the cache key")
    parser.add_argument("--offline", action="store_true", help="rebuild from completed survey cache without fetching")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2, help="bounded overlapping survey requests")
    parser.add_argument("--minimum-sites", type=int, default=100, help="candidate-count guard against partial snapshots")
    args = parser.parse_args()
    if args.minimum_sites < 1:
        parser.error("--minimum-sites must be at least 1")
    paths = [value.resolve() for value in (args.osm, args.heritage, args.authorities, args.output, args.review) if value]
    if len(paths) != len(set(paths)):
        parser.error("input, bundle, and review files must be separate")

    from fr_cathedral_sources import read_candidates

    if args.offline:
        measure = None
    else:
        from fr_cathedral_lidar import measure

    try:
        report = build(read_candidates(args.osm, args.heritage), json.loads(args.authorities.read_bytes()),
                       args.output, args.review, args.cache, args.survey_vintage, measure, args.minimum_sites, args.workers)
    except IncompleteRefresh as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{report['candidates']} cathedrals, {report['survey_roofs']} surveyed roofs, "
          f"{report['positions']} sites with tower positions, {len(report['review'])} review entries")


if __name__ == "__main__":
    main()

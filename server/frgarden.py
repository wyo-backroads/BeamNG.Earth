"""Ground-level source inputs for both French frontage and backyard planners."""

import numpy as np

import dnp
import fast
import fences
import mapgeom

# Keep structural utilities and the planted edge of a neighbouring property
# distinct from a private fence. The regular V4 paving mask stays separate.
BOUNDARY = {"fence", "wall", "hedge"} | fences.CHAIN_TYPES
BLOCKER = {"ditch", "drain", "retaining_wall", "noise_barrier", "guard_rail", "guardrail",
           "railing", "cycle_barrier", "embankment", "canal", "stream", "rail", "railway"}
PROTECTED = {"courtyard", "driveway", "parking", "parking_space", "path", "footway", "cycleway", "steps",
             "service", "pedestrian", "track", "utility", "substation", "wastewater_plant", "water_works",
             "basin", "reservoir", "pond", "pool", "swimming_pool", "greenhouse_horticulture", "farmyard",
             "vineyard", "hedge", "flowerbed", "allotments", "plant_nursery", "construction", "quarry",
             "garden_centre", "dog_park", "public_square", "square", "plaza", "forecourt", "common",
             "scrub", "orchard", "farmland", "cemetery", "playground", "park", "recreation_ground"}
EQUIPMENT = {"transformer", "pole", "tower", "fire_hydrant", "street_cabinet", "utility_pole", "well",
             "charging_station", "sign", "traffic_sign", "information", "traffic_signals", "pedestrian_crossing"}


def _segments(lines):
    if not lines:
        return []
    return np.concatenate([np.stack((p[:-1], p[1:]), axis=1) for p in lines]).tolist()


def _sources(frame, features, box):
    x0, y0, x1, y1 = box
    seen = set()
    for feats in features:
        if feats is None or not len(feats):
            continue
        layer = getattr(feats, "layer", "")
        if layer not in {"land_use", "infrastructure", "water", "land"}:
            continue
        classes = feats.attrs.get("class")
        bounds = feats.boxes(frame)
        near = (bounds[:, 2] >= x0) & (bounds[:, 0] <= x1) & (bounds[:, 3] >= y0) & (bounds[:, 1] <= y1)
        for i in np.flatnonzero(near):
            cls = str(classes[i]).strip().lower() if classes is not None else ""
            tags = fences._tags(feats, i)
            if not fences.is_ground_boundary(feats, i, tags):
                continue
            barrier = tags.get("barrier", "")
            if feats.kind[i] == mapgeom.POINT:
                radius = fences.gate_radius(feats, i)
                if radius is None and (cls in EQUIPMENT or tags.get("power") in EQUIPMENT
                                       or tags.get("man_made") in EQUIPMENT or tags.get("highway") in EQUIPMENT):
                    radius = 1.2
                if radius is not None:
                    yield "gate", [*bounds[i, :2], radius], str(feats.ids[i])
                continue
            polygon = feats.kind[i] == mapgeom.POLYGON
            structural = cls in BLOCKER or barrier in BLOCKER or tags.get("wall") in {
                "retaining", "retaining_wall", "seawall", "flood_wall", "dyke", "castle_wall", "noise_barrier"}
            gate = (fences.gate_radius(feats, i)
                    if layer == "infrastructure" and (barrier or cls).endswith(("gate", "entrance")) else None)
            boundary = layer == "infrastructure" and (cls in BOUNDARY or barrier in BOUNDARY) and not structural
            garden = polygon and (cls == "garden" or tags.get("leisure") == "garden")
            public = (tags.get("access") in {"public", "yes", "permissive", "customers", "designated"}
                      or tags.get("garden:type") in {"botanical", "community", "public"})
            names = {cls, barrier, tags.get("amenity"), tags.get("highway"), tags.get("landuse"),
                     tags.get("leisure"), tags.get("power"), tags.get("man_made"), tags.get("waterway")}
            protected = public or bool(names & PROTECTED) or structural
            if not (boundary or garden or protected or gate is not None):
                continue
            clipped = getattr(feats, "clipped", None)
            for part in feats.parts(i):
                for hole, raw in enumerate(part):
                    if len(raw) < 2:
                        continue
                    line = np.column_stack(mapgeom.enu_xy(feats, frame, raw))
                    if not np.isfinite(line).all():
                        continue
                    # Cell overlaps repeat complete features. Keep distinct
                    # pieces of one clipped feature and paired hedge + wall.
                    key = layer, str(feats.ids[i]), min(line.tobytes(), line[::-1].tobytes())
                    if key in seen:
                        continue
                    seen.add(key)
                    if gate is not None:
                        for a, b in zip(line[:-1], line[1:]):
                            yield "gate", [*((a + b) * .5), max(gate, .5 * dnp.norm(b - a) + .1)], key[1]
                    elif boundary:
                        yield "boundary", line, key[1]
                    elif protected and not polygon:
                        yield "line", line, key[1]
                    if polygon and len(line) >= 3:
                        if protected or hole:
                            yield "reserved", line, key[1]
                        elif garden and not (clipped is not None and clipped[i]):
                            # The artificial edge of a clipped polygon is not
                            # reliable evidence for reconstructing a divider.
                            yield "plot", line, key[1]


def prepare(frame, features, near, rings, mapped_trees=(), props=()):
    """One spatial index shared by the front, rear and furnishing passes."""
    inputs = {name: [] for name in ("gate", "line", "reserved", "boundary", "plot")}
    for kind, value, _ in _sources(frame, features, near):
        inputs[kind].append(value)
    # Include already emitted street trees and sign supports in the same
    # point-clearance pass as mapped gates. Never move a source feature.
    for row in props:
        if len(row) < 3 or not isinstance(row[0], str):
            continue
        if row[0] in {"deciduous", "fr_street_tree", "hydrant", "streetlight", "pole", "polelamp"}:
            inputs["gate"].append([row[1], row[2], .85])
        elif row[0].startswith(("signal", "stop", "giveway", "fr_sign", "fr_direction", "fr_bed_")):
            inputs["gate"].append([row[1], row[2], 1.35])
    homes = [(r.min(axis=0) + r.max(axis=0)) * .5 for r in rings if len(r) >= 3]
    trees = np.stack(mapped_trees, axis=1).tolist() if len(mapped_trees) else []
    fast.require(699, "GardenLayout")
    plots = fast._ef.GardenLayout(_segments(inputs["boundary"]), _segments(inputs["plot"]),
                                  inputs["gate"], trees, homes)
    return plots, inputs["line"], inputs["line"] + inputs["boundary"], inputs["reserved"]


def paths(frame, cells, box, *, lines_only=False):
    """The same ground pieces and widths the path grader sees, never decks."""
    import frbackyards
    import frpaths
    import roads

    seen, lines = set(), []
    x0, y0, x1, y1 = box
    for feats in cells:
        if feats is None or not len(feats) or "class" not in feats.attrs:
            continue
        bounds = feats.boxes(frame)
        near = (bounds[:, 2] >= x0) & (bounds[:, 0] <= x1) & (bounds[:, 3] >= y0) & (bounds[:, 1] <= y1)
        tracks = (np.asarray(feats.attrs["subtype"]) == "rail" if "subtype" in feats.attrs
                  else np.zeros(len(feats), dtype=bool))
        for i in np.flatnonzero(near & (tracks | np.isin(feats.attrs["class"], tuple(frpaths.WIDTH)))):
            if tracks[i]:
                # Keep a three-metre working envelope either side of tracks.
                if roads.unbuilt(feats, i):
                    continue
                half_width = 3.
            else:
                profile = frpaths.profile(feats, i)
                if profile is None:
                    continue
                half_width = profile.width * .5
            for ring in roads.ground_parts(feats, i):
                key = str(feats.ids[i]), np.asarray(ring).tobytes()
                if key in seen:
                    continue
                seen.add(key)
                lines.append((np.column_stack(mapgeom.enu_xy(feats, frame, ring)), half_width))
    if lines_only:
        return lines
    return frbackyards._linear_obstructions((), (), (), (), box, paths=lines)

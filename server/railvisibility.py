"""Country-scoped rail visibility, applied once to each joined roads layer before dependent generation.

World → Show abandoned railways is a startup setting. Keep the map files intact. Data for countries
without this policy, uncertain border features and separate paths/bridges remain available as before.
"""
import os

import numpy as np

import fast
import franceroads
import mapgeom

SHOW = os.environ.get("BNE_SHOW_ABANDONED_RAILWAYS", "off") == "on"
VERSION = "rail-visibility-v1"


def hidden():
    """The French tester configures the default. Other profiles keep the previous scenery."""
    return franceroads.ON and not SHOW


def identity():
    import house_regions
    return (VERSION, "FR", house_regions.VERSION) if hidden() else None


def _owned_in(feats, indices, region_codes):
    """Require every mapped vertex to be in the policy country. Do not use the viewer's location or tile."""
    out = np.zeros(len(feats), bool)
    if len(indices):
        offsets = feats.coord_off[feats.ring_off[feats.part_off]]
        for i in indices:
            coords = feats.lonlat[offsets[i]:offsets[i + 1]]
            if len(coords) and all(region_codes(coords[:, ::-1])):
                out[i] = True
    return out


def _shared_nodes(feats, frame, rail, drop):
    """Retain independent nodes and crossing equipment shared with visible lines.

    Use the raw, unsmoothed centre lines. Only retire a node within the crossing snap radius of
    the removed railway, allowing the normal crossing-kit search distance to a retained owner.
    """
    import levelways
    import railways
    nodes = feats.__dict__["_rail_nodes"]
    if not nodes or feats.en is None:
        return nodes
    owners = fast.Others([(bool(drop[i]), 0., line) for i in np.flatnonzero(rail)
                          for part in feats.parts(i, feats.en) for line in part])
    ll = np.array([(lat, lon) for lon, lat, _ in nodes])
    x, y, _ = frame.geodetic_to_enu(ll[:, 0], ll[:, 1], 0.)
    # clear(p, own, m) excludes the owner named by own. False tests hidden lines, True tests survivors.
    return [node for node, pt in zip(nodes, zip(x, y))
            if owners.clear(pt, False, levelways.ON_WAY_M) or not owners.clear(pt, True, railways.OSM_KIT_M)]


def filter_layer(feats, frame):
    """A fresh subset only if needed, preserving GERS IDs, renumbered rule tables and tag sidecars."""
    if not hidden() or not len(feats) or "subtype" not in feats.attrs:
        return feats
    rail = np.asarray(feats.attrs["subtype"]) == "rail"
    if not rail.any():
        return feats
    import railways
    import roadlayercache
    t = feats.rules.get("flags")
    flags = None if t is None else (
        np.asarray(t.feature, np.int64), np.asarray(t.start, np.float64), np.asarray(t.end, np.float64),
        railways._str_rows(t.value))
    cols = (railways._str_rows(feats.attrs.get("osm_" + k)) for k in ("railway", "usage", "railway:preserved"))
    fast.require(699, "rail_abandoned_mask")
    retired = fast._ef.rail_abandoned_mask(rail, *cols, flags)
    import house_regions
    # Local administrative polygons stay available when a regional download is pending.
    drop = _owned_in(feats, np.flatnonzero(retired), house_regions.departments)
    if not drop.any():
        return feats
    out = mapgeom.take(feats, ~drop)
    for key in roadlayercache.STATE:
        if key in feats.__dict__:
            out.__dict__[key] = feats.__dict__[key]
    if "_rail_nodes" in out.__dict__:
        out.__dict__["_rail_nodes"] = _shared_nodes(feats, frame, rail, drop)
    return out

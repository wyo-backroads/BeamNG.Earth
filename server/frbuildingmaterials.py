"""French material replacements for the generically textured building mesh."""

import countrybounds
import house_regions


# The overseas departments can have their own country codes in the territory index.
_FRENCH_CODES = {"FR", "GF", "GP", "MQ", "RE", "YT"}
_OVERSEAS_BOXES = (
    (1.5, 6.0, -55.0, -50.5),      # Guyane
    (14.0, 16.8, -62.0, -60.5),    # Martinique and Guadeloupe
    (-21.5, -20.7, 55.0, 56.0),    # La Réunion
    (-13.2, -12.5, 44.9, 45.5),    # Mayotte
)


def at(lat, lon):
    if lat is None or lon is None:
        return False
    if 41.2 < lat < 51.3 and -5.5 < lon < 10.0:
        # The bundled department shapes also work before the optional country download.
        return bool(house_regions.department(lat, lon)) or countrybounds.bundled().at(lat, lon) == "FR"
    if any(s < lat < n and w < lon < e for s, n, w, e in _OVERSEAS_BOXES):
        return countrybounds.bundled().at(lat, lon) in _FRENCH_CODES
    return False


def replacement(material):
    # The New Zealand roof sheet has no French replacement.
    if material.startswith("bne_bld_") and material != "bne_bld_roof_corrugated":
        return "bne_fr_bld_" + material.removeprefix("bne_bld_")
    if material == "bne_bridge_concrete":
        return "bne_fr_bld_concrete"
    return material

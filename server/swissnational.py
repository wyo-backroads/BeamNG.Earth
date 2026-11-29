"""Apply regional scenery only at positions inside Switzerland."""
import os

import countrybounds

ON = os.environ.get("BNE_CH_SCENERY", "off").lower() in {"1", "on", "true"}

def contains(frame, x, y):
    if not ON:
        return False
    lat, lon, _ = frame.enu_to_geodetic(float(x), float(y), 0.)
    return 45.75 <= lat <= 48.0 and 5.70 <= lon <= 10.75 and countrybounds.bundled().at(lat, lon) == "CH"

def walls(frame, entries):
    return [
        dict(wall, swiss_stone=True)
        if not wall.get("concrete") and len(wall["base"]) and contains(frame, *wall["base"][len(wall["base"]) // 2])
        else wall
        for wall in entries
    ]

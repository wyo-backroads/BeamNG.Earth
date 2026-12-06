"""Local A75 sign faces for the Millau rest area and the Larzac plateau."""

from pathlib import Path

import frroadmesh as fr
import frscenery_signs as art
import frservices
import signmesh as sm


DATA = Path(__file__).with_name('data') / 'fr_scenery_millau.json'
SERVICE = 'millau_service_advance'
LARZAC = 'larzac_scenic'
KINDS = {SERVICE, LARZAC}
AMENITIES = ('information', 'wooded_picnic', 'viewpoint', 'exhibition', 'coach')
LARZAC_SIZE = (3.55, 2.24)

# Pale limestone shelves, a caussenarde barn and an ewe above the name strip.
# Original graphic, composed at actual sign scale in the local plane.
_PLATEAU = (
    ((-1.54, 1.50), (-1.16, 1.66), (-.70, 1.73), (-.36, 1.91), (.01, 1.86),
     (.29, 1.93), (.70, 1.79), (1.04, 1.82), (1.55, 1.63), (1.55, 1.55),
     (1.03, 1.73), (.67, 1.70), (.26, 1.85), (.02, 1.77), (-.34, 1.82),
     (-.68, 1.64), (-1.12, 1.58), (-1.54, 1.42)),
    ((-1.54, .69), (-.93, .83), (-.41, .81), (-.02, .89), (.51, .84), (1.03, .91),
     (1.55, .86), (1.55, .78), (1.03, .83), (.51, .76), (-.02, .82),
     (-.42, .74), (-.92, .75), (-1.54, .62)),
    ((-1.46, .95), (-.94, 1.06), (-.42, 1.04), (-.10, 1.10), (-.10, 1.16),
     (-.42, 1.12), (-.94, 1.14), (-1.46, 1.02)),
    ((-1.46, 1.06), (-1.13, 1.13), (-.80, 1.13), (-.80, 1.19),
     (-1.13, 1.20), (-1.46, 1.12)),
)
_FARM = (
    ((.68, 1.40), (.93, 1.61), (1.27, 1.62), (1.52, 1.41)),
    ((.76, 1.15), (.76, 1.36), (1.44, 1.36), (1.44, 1.15), (1.32, 1.15),
     (1.32, 1.25), (1.26, 1.30), (1.17, 1.30), (1.11, 1.25), (1.11, 1.15)),
)
_EWE = (
    ((-.34, -.08), (-.39, .025), (-.31, .14), (-.12, .18), (.09, .17), (.27, .105),
     (.33, .019), (.27, -.10), (.13, -.15), (-.17, -.13)),
    ((.23, .07), (.30, .145), (.38, .154), (.47, .116), (.54, .055), (.49, -.006),
     (.40, -.026), (.29, .027)),
    ((.37, .133), (.38, .196), (.49, .193), (.45, .125)),
    ((-.24, -.11), (-.16, -.11), (-.18, -.252), (-.24, -.252)),
    ((.14, -.12), (.22, -.12), (.26, -.252), (.19, -.252)),
    ((-.32, .093), (-.40, .012), (-.46, .029), (-.39, .154)),
)


def size(kind, legend):
    if kind == SERVICE:
        return frservices.size(legend, AMENITIES)
    return LARZAC_SIZE


def draw(mesh, sign):
    if sign['kind'] == SERVICE:
        distance = art._distance(sign['distance_m'])
        frservices.draw(mesh, dict(sign, service=sign['legend'], distance=distance, icons=AMENITIES))
        return

    mesh.transform(sign['centre'], sign['travel'])
    bottom = sign['bottom'] - sign['centre'][2]
    width, height = sign['width'], sign['height']
    offsets = [offset*width for offset in sign['post_offsets']]
    art._supports(mesh, offsets, sign['bases']-sign['centre'][2], bottom, bottom+height)
    green = art._colour(mesh, 'bne_fr_highway_green')
    cream = art._colour(mesh, art.CREAM)
    fr.board(mesh, width, height, bottom+height/2., green, edge=sm.METAL, r=.075)
    for outline in (*_PLATEAU, *_FARM):
        art._paint(mesh, cream, [(x, z+bottom) for x, z in outline])
    for x, z, scale in ((-.44, 1.30, 1.), (.26, 1.12, .64)):
        for outline in _EWE:
            art._paint(mesh, cream, [(x+a*scale, bottom+z+b*scale) for a, b in outline])
    fr.lettering(mesh, sign['legend'], bottom+.35, .36, width-.56, white=True, mixed=True)

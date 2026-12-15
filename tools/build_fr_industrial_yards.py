"""Build the original equipment and storage models for industrial yards."""

import json
import math
from pathlib import Path
import uuid

from build_rail_crossing_props import Mesh, write_dae


OUT = (Path(__file__).resolve().parents[1] / 'mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth'
       / 'fr_industrial_yards')
PREFIX = 'bne_fr_yard_'
COLORS = {
    'steel': ((.32, .37, .40), .48), 'dark': ((.049, .063, .068), .15),
    'rubber': ((.025, .028, .027), 0.), 'orange': ((.78, .242, .035), .16),
    'yellow': ((.82, .60, .095), .12), 'glass': ((.23, .38, .43), .30),
    'timber': ((.34, .185, .084), 0.), 'endgrain': ((.52, .327, .158), 0.),
    'cardboard': ((.56, .35, .17), 0.), 'cream': ((.63, .58, .44), 0.),
    'ivory': ((.75, .77, .70), 0.), 'blue': ((.11, .22, .32), .08),
    'label': ((.86, .82, .69), 0.),
}


def box(mesh, material, centre, half):
    mesh.box(PREFIX + material, centre, half)


def drum(mesh, material, x, y, z, r, width):
    lo, hi = y - width/2, y + width/2
    ring = [(x + r*math.cos(i*math.tau/mesh.segs), z + r*math.sin(i*math.tau/mesh.segs))
            for i in range(mesh.segs)]
    mat = PREFIX + material
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        mesh.face(mat, [(a, lo, b), (a, hi, b), (c, hi, d), (c, lo, d)])
    mesh.face(mat, [(a, lo, b) for a, b in ring])
    mesh.face(mat, [(a, hi, b) for a, b in reversed(ring)])


def pallet(mesh, x, y, z, *, width=1.14, depth=.98, detail=True):
    for dx in (-.37, 0., .37) if detail else (-.36, .36):
        box(mesh, 'timber', (x+dx*width, y, z+.064), (.061*width, depth/2, .064))
    for dy in (-.39, -.2, 0., .2, .39) if detail else (0.,):
        box(mesh, 'endgrain', (x, y+dy*depth, z+.138), (width/2, (.076 if detail else .49)*depth, .016))


def forklift(detail):
    mesh = Mesh(14 if detail else 8)
    box(mesh, 'dark', (-.25, 0., .44), (1.08, .48, .20))
    box(mesh, 'orange', (-.87, 0., .75), (.43, .51, .30))
    box(mesh, 'orange', (-.14, 0., .68), (.35, .44, .20))
    box(mesh, 'dark', (-.45, 0., .97), (.23, .23, .08))
    box(mesh, 'dark', (-.63, 0., 1.14), (.07, .23, .20))
    for y in (-.40, .40):
        box(mesh, 'dark', (-.90, y, 1.60), (.045, .043, .66))
        box(mesh, 'dark', (.27, y, 1.59), (.047, .043, .67))
        box(mesh, 'steel', (.95, y*.74, 1.13), (.072, .060, 1.01))
        box(mesh, 'dark', (1.05, y*.44, .40), (.050, .048, .32))
        box(mesh, 'steel', (1.44, y*.44, .14), (.39, .045, .035))
        for x, radius in ((-.92, .245), (.59, .33)):
            cy = y*1.16
            drum(mesh, 'rubber', x, cy, radius, radius, .24)
            if detail:
                drum(mesh, 'steel', x, cy*1.25, radius, radius*.49, .025)
    box(mesh, 'dark', (-.31, 0., 2.26), (.67, .49, .045))
    box(mesh, 'dark', (.98, 0., .66), (.065, .35, .09))
    box(mesh, 'steel', (.96, 0., 2.05), (.060, .36, .05))
    if detail:
        box(mesh, 'glass', (.17, 0., 1.57), (.023, .34, .27))
        box(mesh, 'yellow', (-.76, .24, 2.34), (.07, .064, .035))
        box(mesh, 'dark', (.20, 0., 1.28), (.15, .13, .055))
    return mesh


def freight(detail):
    mesh = Mesh(8)
    for x, height, color in ((-.61, 1.08, 'cardboard'), (.61, .79, 'cream')):
        pallet(mesh, x, 0., 0., detail=detail)
        base = .154
        box(mesh, color, (x, 0., base + height/2), (.52, .42, height/2))
        for dx in (-.31, .31):
            box(mesh, 'blue', (x+dx, 0., base+height+.003), (.019, .425, .008))
            for y in (-.423, .423):
                box(mesh, 'blue', (x+dx, y, base+height/2), (.019, .006, height/2))
        if detail:
            box(mesh, 'label', (x+.09, -.428, base+.58*height), (.114, .006, .079))
            box(mesh, 'dark', (x+.09, -.436, base+.56*height), (.086, .003, .012))
            for y in (-.427, .427):
                box(mesh, 'timber', (x, y, base+height/2), (.52, .003, .013))
    return mesh


def reels(detail):
    mesh = Mesh(16 if detail else 10)
    for x, y, r in ((-.59, .03, .68), (.69, -.12, .46)):
        drum(mesh, 'dark', x, y, r, .72*r, .73)
        for end in (-1, 1):
            axis = y + end*.40
            drum(mesh, 'timber', x, axis, r, r, .084)
            drum(mesh, 'endgrain', x, axis + end*.043, r, .94*r, .008)
            drum(mesh, 'steel', x, axis + end*.049, r, .15*r, .026)
            if detail:
                for z in (r*.56, r, r*1.44):
                    box(mesh, 'timber', (x, axis + end*.052, z), (.78*r, .003, .007))
        if detail:
            for dy in (-.32, -.24, -.16, -.08, 0., .08, .16, .24, .32):
                drum(mesh, 'rubber', x, y+dy, r, .74*r, .038)
    return mesh


def totes(detail):
    mesh = Mesh(10 if detail else 6)
    for x, levels in ((-.61, 2), (.61, 1)):
        for k in range(levels):
            z = k*1.11
            pallet(mesh, x, 0., z, detail=detail)
            box(mesh, 'ivory', (x, 0., z+.59), (.49, .435, .44))
            for dy in (-.46, .46):
                for dx in ((-.51, -.25, 0., .25, .51) if detail else (-.51, 0., .51)):
                    box(mesh, 'steel', (x+dx, dy, z+.605), (.015, .016, .455))
                for dz in ((.19, .48, .77, 1.05) if detail else (.19, .62, 1.05)):
                    box(mesh, 'steel', (x, dy, z+dz), (.525, .014, .015))
            for dx in (-.51, .51):
                for dz in (.19, .62, 1.05):
                    box(mesh, 'steel', (x+dx, 0., z+dz), (.015, .46, .015))
            mesh.cylinder(PREFIX + 'dark', x, -.045, z+1.027, z+1.07, .10)
            if detail:
                box(mesh, 'blue', (x+.28, -.481, z+.53), (.11, .008, .075))
                box(mesh, 'dark', (x, -.469, z+.27), (.033, .032, .036))
    return mesh


def container(length, detail):
    """ISO dry box. Local +X is the door end. Dimensions include the gear."""
    mesh = Mesh(6)
    h, w, a = 2.591, 1.219, length / 2.
    paint = 'blue' if length > 10 else 'orange'
    if not detail:
        box(mesh, paint, (0., 0., h/2.), (a, w, h/2.))
        for y in (-.60, .60):
            box(mesh, 'steel', (a+.002, y, h/2.), (.002, .018, 1.12))
        return mesh
    # A continuous folded sheet avoids one extra solid per rib. The flat
    # backing, header and sill close the corrugations at either end.
    box(mesh, paint, (-.026, 0., h/2.), (a-.046, w-.052, h/2.-.018))
    n = 41 if length > 10 else 20
    step = (length-.32)/n
    for side in (-1, 1):
        for i in range(n):
            x = -a+.16+i*step
            profile = [(x+t*step, side*(w-d)) for t, d in ((0, .048), (.37, .048), (.50, .009), (.87, .009), (1., .048))]
            for (x0, y0), (x1, y1) in zip(profile, profile[1:]):
                quad = [(x0, y0, .12), (x1, y1, .12), (x1, y1, h-.12), (x0, y0, h-.12)]
                mesh.face(PREFIX+paint, quad if side < 0 else quad[::-1])
        for z in (.065, h-.065):
            box(mesh, paint, (0., side*(w-.041), z), (a-.085, .039, .065))
        for end in (-1, 1):
            box(mesh, paint, (end*(a-.084), side*(w-.065), h/2.), (.082, .061, h/2.-.08))
            for z in (.058, h-.058):
                box(mesh, 'steel', (end*(a-.089), side*(w-.081), z), (.089, .081, .058))
        # Paired doors, weather seals, locking rods, handles and hinges.
        box(mesh, 'dark', (a-.064, 0., h/2.), (.010, 1.104, 1.205))
        box(mesh, paint, (a-.053, .552*side, h/2.), (.009, .54, 1.174))
        for z in (.36, 1.29, 2.23):
            box(mesh, 'steel', (a-.028, 1.084*side, z), (.012, .092, .039))
        for y in (.205*side, .872*side):
            box(mesh, 'steel', (a-.025, y, h/2.), (.015, .018, 1.196))
            box(mesh, 'dark', (a-.010, y+.092*side, .933), (.009, .101, .019))
    return mesh


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    designs = (
        ('forklift', forklift, (.0, .0, 1.186), (1.84, .60, 1.186)),
        ('freight', freight, (.0, .0, .625), (1.18, .50, .625)),
        ('reels', reels, (.0, .0, .68), (1.27, .60, .68)),
        ('totes', totes, (.0, .0, 1.09), (1.18, .49, 1.09)),
    )
    designs += tuple((name, lambda detail, size=size: container(size, detail),
                      (0., 0., 1.2955), (size/2., 1.219, 1.2955))
                     for name, size in (('iso20', 6.058), ('iso40', 12.192)))
    for kind, build, centre, half in designs:
        name = PREFIX + kind
        collision = Mesh(6)
        box(collision, 'dark', centre, half)
        write_dae(OUT / f'{name}.dae', name, [(28, build(True)), (5, build(False))], collision)
    materials = {}
    for short, (color, metal) in COLORS.items():
        name = PREFIX + short
        materials[name] = {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5,
                           'persistentId': str(uuid.uuid5(uuid.NAMESPACE_OID, 'BeamNGEarth/' + name)),
                           'Stages': [{'baseColorFactor': [*color, 1.0],
                                       'roughnessFactor': .88 if not metal else .58, 'metallicFactor': metal}]}
    (OUT / 'main.materials.json').write_text(json.dumps(materials, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

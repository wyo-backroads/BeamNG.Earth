"""Generate original low flower borders, clipped box and grasses. Run from the repo root."""
import math

from build_fr_urban_furniture import (OUT, PLANTER_SOIL, PLANTER_STONE, PLANT_GREEN,
                                      PLANT_LIGHT, PLANT_BLOOM)
from build_rail_crossing_props import Mesh, write_dae


def mound(mesh, x, y, z, a, b, h, n):
    # Faceted low foliage, offset tips and alternating highlights.
    equator = [(x + a * math.cos(i * math.tau/n), y + b * math.sin(i * math.tau/n), z + h*.43)
               for i in range(n)]
    for i, point in enumerate(equator):
        after = equator[(i+1) % n]
        mesh.face(PLANT_LIGHT if i % 3 == 1 else PLANT_GREEN, [point, after, (x+a*.17, y+b*.12, z+h)])
        mesh.face(PLANT_GREEN, [after, point, (x, y, z-.06)])


def tuft(mesh, x, y, z, count, reach, height):
    for i in range(count):
        angle = 2.39996*i + x
        c, s = math.cos(angle), math.sin(angle)
        length = reach * (.45+.18*(i % 4))
        top = z + height * (.72+.09*(i % 4))
        tip = x+c*length, y+s*length
        mesh.face(PLANT_LIGHT if i % 3 else PLANT_GREEN,
                  [(x-s*.026, y+c*.026, z), (x+s*.026, y-c*.026, z), (*tip, top)])


def blossom(mesh, x, y, h, colour, detailed):
    if not detailed:
        mesh.face(colour, [(x-.105, y, h), (x, y-.09, h-.04), (x+.105, y, h), (x, y+.09, h+.04)])
        return
    centre = (x, y, h-.019)
    for i in range(5):
        angle = math.tau*i/5
        c, s = math.cos(angle), math.sin(angle)
        x1, y1 = x + c*.05, y + s*.05
        mesh.face(colour, [centre, (x1+s*.024, y1-c*.024, h-.008), (x+c*.068, y+s*.068, h),
                           (x1-s*.024, y1+c*.024, h-.008)])


def cluster(kind, detailed):
    mesh = Mesh()
    raised = kind.startswith('trough')
    flowering = kind in ('coral', 'gold', 'trough')
    z = .228 if raised else .042
    if raised:
        mesh.box(PLANTER_STONE, (0., 0., .044), (.75, .415, .151))
        mesh.box(PLANTER_SOIL, (0., 0., .208), (.685, .355, .020))
        if detailed:
            for side in (-1, 1):
                mesh.box(PLANTER_STONE, (0., side*.383, .219), (.75, .032, .031))
                mesh.box(PLANTER_STONE, (side*.716, 0., .219), (.034, .351, .031))
    elif kind != 'sedge':
        # Chamfered mulch pad with a buried skirt for gently sloping sites.
        outline = [(-.72,-.25),(-.59,-.39),(.58,-.39),(.72,-.27),
                   (.72,.25),(.58,.39),(-.59,.39),(-.72,.26)]
        mesh.face(PLANTER_SOIL, [(*q, z) for q in outline])
        for a, b in zip(outline, outline[1:]+outline[:1]):
            mesh.face(PLANTER_SOIL, [(*a, -.14), (*b, -.14), (*b, z), (*a, z)])
    if kind == 'sedge':
        for i, (x, y) in enumerate(((-.51, .13), (-.36, -.18), (-.08, .075),
                                    (.20, -.16), (.35, .21), (.54, -.075))):
            tuft(mesh, x, y, -.10, 13 if detailed else 4, .18, .46+.04*(i % 3))
        return mesh
    if kind == 'box':
        for i in range(5 if detailed else 3):
            x = -.52+i*.26 if detailed else -.43+i*.43
            mound(mesh, x, .025*(-1)**i, z-.01, .22 if detailed else .31, .31, .38+.02*(i % 2),
                  9 if detailed else 5)
        return mesh
    for i in range(10 if detailed else 5):
        x = -.52 + .26*(i % 5)
        y = (-.14 if i < 5 else .14) + .026*math.sin(2*i) if detailed else 0.
        h = .18+.024*((i*7) % 4)
        mound(mesh, x, y, z, .17, .16 if detailed else .28, h, 5 if detailed else 3)
        if detailed:
            tuft(mesh, x, y, z, 5, .16, h+.07)
        if flowering:
            colour = PLANT_BLOOM[2 if i % 3 == 1 else int(kind == 'gold')]
            blossom(mesh, x-.04, y, z+h+.033, colour, detailed)
            if detailed:
                blossom(mesh, x+.058, y+.034, z+h+.009, colour, True)
    return mesh


def main():
    for kind in ('sedge', 'box', 'coral', 'gold', 'trough', 'trough_winter'):
        name = 'bne_fr_bed_' + kind
        # Use the same approved stone, leaf and bloom materials as the street planters.
        write_dae(OUT/(name+'.dae'), name, [(32, cluster(kind, True)), (3, cluster(kind, False))], Mesh())


if __name__ == '__main__':
    main()

"""Build the French motorway concrete modules with python tools/build_fr_median_props.py.

Visual approximations of Cerema, Dispositifs de retenue en section courante
(January 2022), tables 15–16 and §4.1.2. The 3 m axis is +Y as for the
existing Jersey props. GBA faces traffic on +X. The DBA end slopes to +Y.
"""
import os

from build_rail_crossing_props import Mesh, OUT, write_dae


CONCRETE = 'bne_fr_surface_m_gm_concrete_plain'
# Height, left and right boundaries in metres from the centre of the base.
# The knee is 25 cm above the 9 cm toe. Approximate the fillet by a single break.
DBA = ((0., -.30, .30), (.09, -.30, .30), (.34, -.12, .12), (.81, -.075, .075))
GBA = ((0., -.24, .24), (.09, -.23, .24), (.34, -.202, .06), (.81, -.15, 0.))


def module(profile, end, detailed):
    mesh = Mesh()
    levels = profile if detailed else (profile[0], profile[-1])
    rings = []
    for z, left, right in levels:
        # A plane cuts the same cross-section as the run, down to the toe.
        nose = 1.5 - max(0., z - .09) * 1.65 / .72 if end else 1.5
        front = (left, nose, z), (right, nose, z)
        if end and not detailed and z > 0.:
            # A single ramp plane on the distant wedge meets a short toe on the ground.
            front = (-.275, 1.5, .09), (.275, 1.5, .09)
        rings.append(((left, -1.5, z), (right, -1.5, z), front[1], front[0]))

    def face(points, u, v):
        # One concrete repeat along each module. Keep the projection steady at the knee.
        mesh.face(CONCRETE, points, [(p[u] / 3., p[v] / 3.) for p in points])

    face(rings[0][::-1], 0, 1)
    for low, high in zip(rings, rings[1:]):
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
            face([low[i], low[j], high[j], high[i]], i % 2, 2)
    face(rings[-1], 0, 1)
    return mesh


def main():
    for name, profile, end in (('bne_fr_dba', DBA, False), ('bne_fr_dba_end', DBA, True),
                               ('bne_fr_gba', GBA, False)):
        near = module(profile, end, True)
        far = module(profile, end, False)
        # One collision surface with exactly the same batter and tapered ends as the near mesh.
        write_dae(os.path.join(OUT, name + '.dae'), name, [(48, near), (2, far)], near)


if __name__ == '__main__':
    main()

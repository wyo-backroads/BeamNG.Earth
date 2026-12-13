"""Build the French reinforced-concrete water tower and its collision shape."""
import json
import math
from pathlib import Path
import uuid

from build_rail_crossing_props import Mesh, write_dae


VFS = '/levels/beamng_earth/art/shapes/beamngEarth'
OUT = Path(__file__).resolve().parents[1] / 'mod/beamng_earth' / VFS.lstrip('/') / 'fr_landmarks'
NAME = 'bne_fr_water_tower'
CONCRETE = NAME + '_concrete'
RIM = NAME + '_rim'
STEEL = NAME + '_steel'
JOINT = NAME + '_joint'
GRAIN = VFS + '/regional_poles/concrete_grain.dds'
SHAFT = [(2.73, -2.), (2.73, .18), (2.56, .28), (2.50, 24.82), (2.46, 25.42)]
TANK = [(2.44, 25.40), (2.60, 25.86), (4.85, 32.08), (5.44, 34.15),
        (5.63, 35.06), (5.63, 35.43), (5.46, 35.63), (2.25, 35.94), (.32, 36.)]


def body(mesh, profile, material, *, caps=True):
    angles = [2.*math.pi*i/mesh.segs for i in range(mesh.segs)]
    circle = [(math.cos(a), math.sin(a)) for a in angles]
    for (r0, z0), (r1, z1) in zip(profile, profile[1:]):
        dr, dz = r1-r0, z1-z0
        length = math.hypot(dr, dz)
        for i, (x0, y0) in enumerate(circle):
            x1, y1 = circle[(i+1) % mesh.segs]
            u0 = 9.*i/mesh.segs
            u1 = 9.*(i+1)/mesh.segs
            mesh.face(material, [(r0*x0, r0*y0, z0), (r0*x1, r0*y1, z0),
                                 (r1*x1, r1*y1, z1), (r1*x0, r1*y0, z1)],
                      [(u0, z0/4.), (u1, z0/4.), (u1, z1/4.), (u0, z1/4.)])
            normal0 = (x0*dz/length, y0*dz/length, -dr/length)
            normal1 = (x1*dz/length, y1*dz/length, -dr/length)
            mesh.n[-4:] = [normal0, normal1, normal1, normal0]
    if caps:
        for radius, z, points in ((*profile[0], circle[::-1]), (*profile[-1], circle)):
            mesh.face(material, [(radius*x, radius*y, z) for x, y in points],
                      [(radius*x/4., radius*y/4.) for x, y in points])


def _radius(profile, z):
    for (r0, z0), (r1, z1) in zip(profile, profile[1:]):
        if z0 <= z <= z1:
            return r0 + (r1-r0)*(z-z0)/(z1-z0)
    raise ValueError('The concrete joint must lie on the profile')


def _joints(mesh, profile, courses):
    """Fine bands left by the concrete formwork lifts and tank casting."""
    for z, width in courses:
        edges = (z-width/2., z+width/2.)
        body(mesh, [(_radius(profile, edge)+.012, edge) for edge in edges], JOINT, caps=False)


def _access(mesh):
    """Inset maintenance door, ventilation grille, and a flat roof service hatch."""
    mesh.box(RIM, (0., -2.49, 1.30), (.64, .095, 1.11))
    mesh.box(STEEL, (0., -2.60, 1.24), (.53, .042, 1.04))
    for x in (-.49, .49):
        mesh.box(RIM, (x, -2.647, 1.24), (.018, .013, 1.02))
    for z in (.23, 2.25):
        mesh.box(RIM, (0., -2.647, z), (.472, .013, .018))
    mesh.box(JOINT, (0., -2.645, 1.96), (.30, .008, .145))
    for z in (1.86, 1.91, 1.96, 2.01, 2.06):
        mesh.box(STEEL, (0., -2.654, z), (.275, .008, .009))
    mesh.box(RIM, (.39, -2.662, 1.27), (.085, .024, .025))
    mesh.box(RIM, (0., -1.52, 35.963), (.42, .36, .024))
    mesh.box(STEEL, (0., -1.52, 35.984), (.32, .28, .014))


def tower(segments, near):
    mesh = Mesh(segments)
    body(mesh, SHAFT, CONCRETE)
    body(mesh, TANK, CONCRETE)
    body(mesh, [(5.62, 35.23), (5.66, 35.27), (5.66, 35.47), (5.61, 35.52)], RIM)
    if near:
        _joints(mesh, SHAFT, ((4.2, .038), (9.3, .035), (14.4, .035), (19.5, .033), (24.6, .038)))
        _joints(mesh, TANK, ((28.5, .045), (32.08, .057), (34.56, .09)))
        _access(mesh)
    return mesh


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    collision = Mesh(10)
    body(collision, [(2.73, -2.), (2.73, .18), (2.53, .28), (2.53, 25.75)], CONCRETE)
    body(collision, [(2.53, 25.75), (4.85, 32.08), (5.59, 35.36), (.35, 36.)], CONCRETE)
    write_dae(OUT / f'{NAME}.dae', NAME, [(185, tower(36, True)), (42, tower(20, False)),
                                          (2, tower(12, False))], collision)
    materials = {}
    for name, colour, roughness, metallic in (
            (CONCRETE, (.62, .59, .52), .88, 0.), (RIM, (.72, .70, .65), .81, 0.),
            (STEEL, (.19, .21, .20), .54, .35), (JOINT, (.50, .49, .46), .87, 0.)):
        stage = dict(baseColorFactor=[*colour, 1.], roughnessFactor=roughness, metallicFactor=metallic)
        if name != STEEL:
            stage['baseColorMap'] = GRAIN
        materials[name] = {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5, 'Stages': [stage],
                           'persistentId': str(uuid.uuid5(uuid.NAMESPACE_DNS, 'beamng-earth:'+name))}
    (OUT / 'main.materials.json').write_text(json.dumps(materials, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

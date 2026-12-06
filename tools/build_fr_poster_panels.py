"""Build the French pavement poster panels with their own adverts."""

import json
from pathlib import Path
import uuid

from build_rail_crossing_props import Mesh, write_dae


FOLDER = 'levels/beamng_earth/art/shapes/beamngEarth/fr_posters'
OUT = Path(__file__).resolve().parents[1] / 'mod/beamng_earth' / FOLDER
POSTERS = ('bottes', 'football', 'marche', 'maquillage', 'chamonix', 'vivace')
FRAME = 'bne_fr_poster_frame'
SEAL = 'bne_fr_poster_seal'


def panel(face, detail):
    mesh = Mesh()
    mesh.box(FRAME, (0., 0., .39), (.085, .056, .39))
    mesh.box(FRAME, (0., 0., 1.53), (.61, .09, .83))
    for side in (-1, 1):
        y = .091 * side
        if detail:
            mesh.box(SEAL, (0., y, 1.525), (.566, .009, .791))
        print_y = .103 * side if detail else y
        surface = [(-.52, print_y, .745), (.52, print_y, .745),
                   (.52, print_y, 2.305), (-.52, print_y, 2.305)]
        uv = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
        if side == 1:
            surface = [surface[i] for i in (1, 0, 3, 2)]
        mesh.face(face, surface, uv)
    if detail:
        mesh.box(SEAL, (0., 0., -.005), (.13, .10, .026))
    return mesh


def material(name, stage):
    return {'name': name, 'mapTo': name, 'class': 'Material', 'version': 1.5, 'Stages': [stage],
            'persistentId': str(uuid.uuid5(uuid.NAMESPACE_OID, 'BeamNGEarth/' + name))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    materials = {
        FRAME: material(FRAME, {'baseColorFactor': [.69, .71, .71, 1.], 'metallicFactor': .35,
                               'roughnessFactor': .44}),
        SEAL: material(SEAL, {'baseColorFactor': [.068, .074, .081, 1.], 'roughnessFactor': .65}),
    }
    for poster in POSTERS:
        name = f'bne_fr_poster_{poster}'
        face = f'{name}_ink'
        collision = Mesh()
        collision.box(FRAME, (0., 0., .40), (.078, .056, .40))
        collision.box(FRAME, (0., 0., 1.53), (.60, .09, .82))
        write_dae(OUT / f'{name}.dae', name, [(22, panel(face, True)), (4, panel(face, False))], collision)
        materials[face] = material(face, {'baseColorMap': f'/{FOLDER}/{poster}.color.dds',
                                          'roughnessFactor': .71})
    (OUT / 'posters.materials.json').write_text(json.dumps(materials, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

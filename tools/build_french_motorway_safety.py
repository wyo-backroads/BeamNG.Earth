#!/usr/bin/env python3
"""Build the native French motorway safety models and their lossless DDS sources."""

import json
from pathlib import Path

from PIL import Image

import mod_textures_dds
from build_french_d301_sign_faces import render_face
from build_french_d301_sign_meshes import (
    BACK, GALVANIZED, SUPPORT_STAGES, build_mesh, collada_materials, face_stage, material, write_dae,
)


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path("levels/beamng_earth/art/shapes/beamngEarth/fr_motorway_safety")
PREFIX = "bne_fr_motorway_safety"
ASSEMBLIES = ("rain_speed_reminder", "corridor_slow", "corridor_move", "corridor_change_lane")
ARTWORK = ROOT / "addons/french-road-signs/sign_faces.json"
FONT = ROOT / "tools/fonts/town/Typoroute2002-L1_100.ttf"


def build():
    assemblies = {item["id"]: item for item in json.loads(ARTWORK.read_text(encoding="utf-8"))["assemblies"]}
    models = ROOT / "mod/beamng_earth" / ASSETS
    sources = ROOT / "mod/texture_sources" / ASSETS
    models.mkdir(parents=True, exist_ok=True)
    sources.mkdir(parents=True, exist_ok=True)

    support_names = {BACK: f"{PREFIX}_aluminium", GALVANIZED: f"{PREFIX}_galvanized_steel"}
    materials = {name: material(name, SUPPORT_STAGES[source]) for source, name in support_names.items()}
    entries = mod_textures_dds.modtextures.manifest()
    for assembly_id in ASSEMBLIES:
        assembly = assemblies[assembly_id]
        panel, = assembly["panels"]
        name = f"{PREFIX}_{assembly_id}"
        face = f"{name}_face"
        texture = f"{name}.color.dds"
        source = f"{name}.color.webp"
        relative_texture = (ASSETS / texture).as_posix()
        materials[face] = material(face, face_stage("/" + relative_texture))
        image = render_face(panel, FONT).resize((1024, 1024), Image.Resampling.LANCZOS)
        (sources / source).write_bytes(mod_textures_dds.webp_bytes(image))
        entries[relative_texture] = {
            "source": (ASSETS / source).as_posix(), "format": "BC7_SRGB", "role": "color",
        }

        mesh, collision = build_mesh(assembly, (face,))
        for part in (mesh, collision):
            part.tri = {support_names.get(key, key): triangles for key, triangles in part.tri.items()}
        path = models / f"{name}.dae"
        write_dae(path, name, [(2, mesh)], collision)
        collada_materials(path, materials, {face: texture})

    (models / "main.materials.json").write_text(
        json.dumps(materials, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    mod_textures_dds.write_manifest(entries)


if __name__ == "__main__":
    build()

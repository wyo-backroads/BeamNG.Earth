#!/usr/bin/env python3
"""Package and check the optional French road sign props."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image

from build_french_d301_sign_faces import build as build_faces
from build_french_d301_sign_meshes import COLLADA_NS, PREFIX, VFS, build as build_meshes

ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / "addons/french-road-signs"
BASE_MOD = ROOT / "mod/beamng_earth"
ASSET_PATH = Path(VFS.lstrip("/"))
COLLADA = {"c": COLLADA_NS}


def material_ids(records):
    ids = set()
    for key, record in records.items():
        ids.add(key.casefold())
        for field in ("name", "mapTo", "persistentId"):
            if record.get(field):
                ids.add(record[field].casefold())
    return ids


def validate_assets(staged, base_mod, manifest):
    """Check both file paths and names that BeamNG resolves across mounted mods."""
    asset_dir = staged / ASSET_PATH
    paths = {file.relative_to(staged).as_posix().casefold()
             for file in staged.rglob("*") if file.is_file()}
    base_paths = {file.relative_to(base_mod).as_posix().casefold()
                  for file in base_mod.rglob("*") if file.is_file()}
    if overlap := paths & base_paths:
        raise ValueError(f"Asset path already in base mod: {sorted(overlap)}")

    materials = json.loads((asset_dir / "main.materials.json").read_text(encoding="utf-8"))
    ids = material_ids(materials)
    for source in base_mod.rglob("*.materials.json"):
        records = json.loads(source.read_text(encoding="utf-8-sig"))
        if overlap := ids & material_ids(records):
            raise ValueError(f"Material identifier already in {source}: {sorted(overlap)}")
    model_names = {path.stem.casefold() for path in base_mod.rglob("*.dae")}
    expected = {f"{PREFIX}_{sign['id']}" for sign in manifest["assemblies"]}
    models = {path.stem: path for path in asset_dir.glob("*.dae")}
    if set(models) != expected or models.keys() & model_names:
        raise ValueError("Missing, unexpected or conflicting sign model names")

    used_materials = set()
    for model in models.values():
        dae = ET.parse(model)
        used_materials.update(mat.attrib["name"] for mat in dae.findall(
            "c:library_materials/c:material", COLLADA))
    if used_materials != materials.keys():
        raise ValueError("DAE material names and BeamNG material definitions differ")

    for name, material in materials.items():
        if not name.startswith(PREFIX + "_") or name != material.get("name") or name != material.get("mapTo"):
            raise ValueError(f"Invalid material name binding: {name}")
        for stage in material["Stages"]:
            if texture := stage.get("baseColorMap"):
                if not texture.startswith(f"/{ASSET_PATH.as_posix()}/") or not texture.endswith(".color.png"):
                    raise ValueError(f"Texture is outside the add-on or cannot be cooked: {texture}")
                with Image.open(staged / texture.lstrip("/")) as image:
                    image.load()
                    if image.mode != "RGB" or any(side & (side - 1) for side in image.size):
                        raise ValueError(f"Texture must be RGB and power-of-two: {texture}")
    return len(models), len(materials)


def package(staged, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for file in sorted(staged.rglob("*")):
            if file.is_file():
                entry = ZipInfo(file.relative_to(staged).as_posix(), (2026, 11, 28, 0, 0, 0))
                archive.writestr(entry, file.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Damaged add-on archive: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ADDON / "beamng-earth-french-road-signs.zip")
    parser.add_argument("--preview", type=Path, help="Optional PNG contact sheet of the sign faces")
    args = parser.parse_args()

    font = ROOT / "tools/fonts/town/Typoroute2002-L1_100.ttf"
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        manifest = work / "sign_faces.json"
        copyfile(ADDON / manifest.name, manifest)
        build_faces(manifest, font, work, args.preview)
        staged = work / "mod"
        build_meshes(manifest, staged / ASSET_PATH)
        models, materials = validate_assets(staged, BASE_MOD, json.loads(manifest.read_text(encoding="utf-8")))
        package(staged, args.output)
    print(f"{args.output} ({models} models, {materials} materials, no conflicts with the base mod)")


if __name__ == "__main__":
    main()

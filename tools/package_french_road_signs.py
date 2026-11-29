#!/usr/bin/env python3
"""Package and check the optional French road sign props."""
import argparse
import json
import math
from pathlib import Path
from shutil import copyfile
import struct
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image

from build_french_d301_sign_faces import build as build_faces
from build_french_d301_sign_meshes import (
    COLLADA_NS, PREFIX, VFS, WIDE_GANTRY_FRAMES, build as build_meshes,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from bc7 import DXGI_BC7_UNORM_SRGB, dds as encode_bc7_dds

ADDON = ROOT / "addons/french-road-signs"
BASE_MOD = ROOT / "mod/beamng_earth"
ASSET_PATH = Path(VFS.lstrip("/"))
CLIENT_FILES = (
    Path("scripts/bne_french_road_signs/modScript.lua"),
    Path("lua/ge/extensions/bneFrenchRoadSigns.lua"),
    ASSET_PATH / "reviewed_placements.json",
)
COLLADA = {"c": COLLADA_NS}
DDS_DX10_HEADER_BYTES = 148
BC7_BLOCK_BYTES = 16


def material_ids(records):
    ids = set()
    for key, record in records.items():
        ids.add(key.casefold())
        for field in ("name", "mapTo", "persistentId"):
            if record.get(field):
                ids.add(record[field].casefold())
    return ids


def validate_dds(data, size, source):
    if len(data) < DDS_DX10_HEADER_BYTES:
        raise ValueError(f"Incomplete cooked texture header: {source}")

    magic, header_size = struct.unpack_from("<4sI", data)
    height, width = struct.unpack_from("<2I", data, 12)
    mip_levels = struct.unpack_from("<I", data, 28)[0]
    pixel_format_size, pixel_format_flags, fourcc = struct.unpack_from("<II4s", data, 76)
    dxgi_format, resource_type, _, array_size = struct.unpack_from("<4I", data, 128)
    if (magic, header_size, pixel_format_size, pixel_format_flags, fourcc) != (b"DDS ", 124, 32, 4, b"DX10"):
        raise ValueError(f"Invalid DDS format header: {source}")
    if (dxgi_format, resource_type, array_size) != (DXGI_BC7_UNORM_SRGB, 3, 1) or (width, height) != size:
        raise ValueError(f"Cooked texture must be BC7 sRGB and match its source dimensions: {source}")

    expected_levels = max(width, height).bit_length()
    expected_bytes = DDS_DX10_HEADER_BYTES + sum(
        max(1, ((width >> level) + 3) // 4) * max(1, ((height >> level) + 3) // 4) * BC7_BLOCK_BYTES
        for level in range(expected_levels)
    )
    if mip_levels != expected_levels or len(data) != expected_bytes:
        raise ValueError(f"Cooked texture must include its full mip chain: {source}")


def cook_textures(staged):
    for source in sorted(staged.rglob("*.color.png")):
        with Image.open(source) as image:
            if image.mode != "RGB" or any(side < 16 or side & (side - 1) for side in image.size):
                raise ValueError(f"Texture must be RGB and power-of-two with sides of at least 16 px: {source}")
            data = encode_bc7_dds(np.asarray(image, dtype=np.uint8))
            validate_dds(data, image.size, source)
        source.with_suffix(".dds").write_bytes(data)
        source.unlink()


def validate_assets(staged, base_mod, shapes):
    """Check both file paths and names that BeamNG resolves across mounted mods."""
    asset_dir = staged / ASSET_PATH
    paths = {file.relative_to(staged).as_posix().casefold()
             for file in staged.rglob("*") if file.is_file()}
    # BeamNG resolves the cooked file through the matching virtual PNG path.
    paths |= {path.removesuffix(".dds") + ".png" for path in paths if path.endswith(".color.dds")}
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
    expected = {f"{PREFIX}_{shape}" for shape in shapes}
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
                cooked = (staged / texture.lstrip("/")).with_suffix(".dds")
                if not cooked.is_file():
                    raise ValueError(f"Missing cooked texture for {texture}")
    return len(models), len(materials)


def stage_client(staged, shapes):
    for path in CLIENT_FILES:
        target = staged / path
        if target.exists():
            raise ValueError(f"Drop-in client path overlaps an asset: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ADDON / "client" / path, target)

    data = json.loads((staged / CLIENT_FILES[-1]).read_text(encoding="utf-8"))
    placements = data["placements"]
    if data.get("format") != 1 or not isinstance(placements, list) or not placements:
        raise ValueError("Invalid or empty reviewed placement catalogue")
    ids = set()
    for site in placements:
        name, shape = site["id"], site["shape"]
        if not isinstance(name, str) or not name or name in ids or shape not in shapes:
            raise ValueError(f"Invalid or duplicate sign placement: {site}")
        scale = site.get("scale_x", 1.)
        if not (-90 <= site["lat"] <= 90 and -180 <= site["lon"] <= 180
                and 0 <= site["bearing"] < 360 and math.isfinite(scale) and scale > 0):
            raise ValueError(f"Invalid sign placement coordinates, bearing or scale: {name}")
        if any(not math.isfinite(offset) for offset in site.get("road_offsets_x_m", ())):
            raise ValueError(f"Invalid pavement sample offset: {name}")
        ids.add(name)
    return len(placements)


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
        build_meshes(manifest, staged / ASSET_PATH, include_streaming_variants=True)
        cook_textures(staged)
        manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
        shapes = {assembly["id"] for assembly in manifest_data["assemblies"]} | WIDE_GANTRY_FRAMES.keys()
        sites = stage_client(staged, shapes)
        models, materials = validate_assets(staged, BASE_MOD, shapes)
        package(staged, args.output)
    print(f"{args.output} ({models} models, {materials} materials, {sites} placements, no conflicts with the base mod)")


if __name__ == "__main__":
    main()

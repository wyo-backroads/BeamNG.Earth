"""Build the mounted French direction signs from their panel artwork manifest."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
import uuid
import xml.etree.ElementTree as ET

from build_rail_crossing_props import Mesh, write_dae


PREFIX = "bne_fr_d301_signs"
VFS = f"/art/shapes/{PREFIX}"
POST = f"{PREFIX}_painted_steel"
BACK = f"{PREFIX}_aluminium"
CONCRETE = f"{PREFIX}_concrete"
PANEL_FRONT_Y = -0.30
PANEL_BACK_Y = -0.23
COLLADA_NS = "http://www.collada.org/2005/11/COLLADASchema"


def panel_mesh(mesh, material, center_x, bottom, width, height):
    """A sheet with clipped corners and a full-face texture facing local -Y."""
    corner = min(0.018, height * 0.045)
    left = center_x - width / 2
    profile = [
        (corner, 0), (width - corner, 0), (width, corner), (width, height - corner),
        (width - corner, height), (corner, height), (0, height - corner), (0, corner),
    ]
    front = [(left + x, PANEL_FRONT_Y, bottom + z) for x, z in profile]
    back = [(left + x, PANEL_BACK_Y, bottom + z) for x, z in profile]
    mesh.face(material, front, [(x / width, z / height) for x, z in profile])
    mesh.face(BACK, back[::-1])
    for index in range(len(profile)):
        following = (index + 1) % len(profile)
        mesh.face(BACK, [front[index], back[index], back[following], front[following]])


def support(mesh, collision, assembly, center_x, bottom, top):
    """Put the ground pivot at the upright and keep collision on the post and foot."""
    if assembly["mount"] == "cantilever":
        arm_z = bottom + (top - bottom) * 0.30
        post_top = arm_z + 0.23
        post_half_width = 0.16
        mesh.box(POST, (center_x / 2, 0, arm_z), (-center_x / 2, 0.13, 0.13))
        mesh.box(POST, (center_x, -0.13, (top + bottom) / 2), (0.09, 0.11, (top - bottom) / 2))
    else:
        post_top = top + 0.10
        post_half_width = 0.14 if assembly["id"] == "d301_median" else 0.078

    foot_width = post_half_width + 0.13
    for target in (mesh, collision):
        target.box(POST, (0, 0, post_top / 2), (post_half_width, post_half_width, post_top / 2))
        target.box(CONCRETE, (0, 0, 0.07), (foot_width, foot_width, 0.07))


def build_mesh(assembly, face_materials):
    mesh = Mesh()
    collision = Mesh()
    panels = assembly["panels"]
    bottom = assembly["bottom_z_m"]
    top = bottom + sum(panel["height_m"] + panel["gap_after_m"] for panel in panels)
    center_x = 0
    if assembly["mount"] == "cantilever":
        center_x = -max(panel["width_m"] for panel in panels) / 2 - 2.25

    support(mesh, collision, assembly, center_x, bottom, top)
    cursor = top
    for panel, material in zip(panels, face_materials):
        width, height = panel["width_m"], panel["height_m"]
        cursor -= height
        panel_mesh(mesh, material, center_x, cursor, width, height)
        # A transverse rail carries each sign face on the upright or cantilever bracket.
        rail_z = cursor + height / 2
        mesh.box(BACK, (center_x, -0.185, rail_z), (width * 0.36, 0.055, 0.045))
        if assembly["id"] == "d301_roadside":
            mesh.box(POST, (center_x, -0.11, rail_z), (0.085, 0.045, 0.06))
        cursor -= panel["gap_after_m"]

    return mesh, collision


def material(name, stage):
    return {
        "name": name,
        "mapTo": name,
        "class": "Material",
        "version": 1.5,
        "persistentId": str(uuid.uuid5(uuid.NAMESPACE_URL, f"beamng-earth:{name}")),
        "Stages": [stage],
        "doubleSided": False,
    }


def collada_materials(path, materials, textures):
    """Bind portable relative textures in addition to BeamNG's VFS materials."""
    ET.register_namespace("", COLLADA_NS)

    def tag(name):
        return f"{{{COLLADA_NS}}}{name}"

    tree = ET.parse(path)
    root = tree.getroot()
    images = ET.Element(tag("library_images"))
    root.insert(1, images)
    for effect in root.findall(f"{tag('library_effects')}/{tag('effect')}"):
        name = effect.get("id").removesuffix("-fx")
        profile = effect.find(tag("profile_COMMON"))
        diffuse = profile.find(f".//{tag('diffuse')}")
        colour = diffuse.find(tag("color"))
        if name not in textures:
            colour.text = " ".join(map(str, materials[name]["Stages"][0]["baseColorFactor"]))
            continue

        image_id = f"{name}-image"
        image = ET.SubElement(images, tag("image"), {"id": image_id})
        ET.SubElement(image, tag("init_from")).text = textures[name]
        surface_param = ET.Element(tag("newparam"), {"sid": "surface"})
        surface = ET.SubElement(surface_param, tag("surface"), {"type": "2D"})
        ET.SubElement(surface, tag("init_from")).text = image_id
        sampler_param = ET.Element(tag("newparam"), {"sid": "sampler"})
        sampler = ET.SubElement(sampler_param, tag("sampler2D"))
        ET.SubElement(sampler, tag("source")).text = "surface"
        profile.insert(0, surface_param)
        profile.insert(1, sampler_param)
        diffuse.remove(colour)
        ET.SubElement(diffuse, tag("texture"), {"texture": "sampler", "texcoord": "TEX0"})

    for binding in root.iter(tag("instance_material")):
        name = binding.get("target").removeprefix("#").removesuffix("-mat")
        if name in textures:
            ET.SubElement(binding, tag("bind_vertex_input"), {
                "semantic": "TEX0", "input_semantic": "TEXCOORD", "input_set": "0",
            })
    root.find(f".//{tag('authoring_tool')}").text = f"BeamNG.Earth tools/{Path(__file__).name}"
    tree.write(path, encoding="utf-8", xml_declaration=True)


def build(manifest_path, output):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    (output / "faces").mkdir(parents=True, exist_ok=True)
    materials = {
        POST: material(POST, {"baseColorFactor": [0.064, 0.118, 0.091, 1], "metallicFactor": 0.18, "roughnessFactor": 0.53}),
        BACK: material(BACK, {"baseColorFactor": [0.36, 0.38, 0.38, 1], "metallicFactor": 0.65, "roughnessFactor": 0.58}),
        CONCRETE: material(CONCRETE, {"baseColorFactor": [0.38, 0.37, 0.33, 1], "metallicFactor": 0, "roughnessFactor": 0.90}),
    }
    for assembly in manifest["assemblies"]:
        name = f"{PREFIX}_{assembly['id']}"
        textures = {}
        for panel in assembly["panels"]:
            face = f"{name}_{panel['id']}"
            texture = f"faces/{face}.color.png"
            textures[face] = texture
            copyfile(manifest_path.parent / panel["texture"], output / texture)
            materials[face] = material(face, {
                "baseColorMap": f"{VFS}/{texture}",
                "metallicFactor": 0,
                "roughnessFactor": 0.45,
                "retroreflectivity": 0.70,
            })

        mesh, collision = build_mesh(assembly, textures)
        path = output / f"{name}.dae"
        write_dae(path, name, [(2, mesh)], collision)
        collada_materials(path, materials, textures)

    (output / "main.materials.json").write_text(
        json.dumps(materials, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help=f"Mesh directory installed at {VFS}")
    args = parser.parse_args()
    build(args.manifest, args.output)


if __name__ == "__main__":
    main()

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
GALVANIZED = f"{PREFIX}_galvanized_steel"
SUPPORT_STAGES = {
    POST: {"baseColorFactor": [0.064, 0.118, 0.091, 1], "metallicFactor": 0.18, "roughnessFactor": 0.53},
    BACK: {"baseColorFactor": [0.36, 0.38, 0.38, 1], "metallicFactor": 0.65, "roughnessFactor": 0.58},
    CONCRETE: {"baseColorFactor": [0.38, 0.37, 0.33, 1], "metallicFactor": 0, "roughnessFactor": 0.90},
    GALVANIZED: {"baseColorFactor": [0.42, 0.45, 0.47, 1], "metallicFactor": 0.58, "roughnessFactor": 0.55},
}
PANEL_FRONT_Y = -0.30
PANEL_BACK_Y = -0.23
COLLADA_NS = "http://www.collada.org/2005/11/COLLADASchema"
WIDE_GANTRY_FRAMES = {
    "calais_gantry_wide": {
        "feet": (-24.50, 14.75),
        # Through arrows in each source stack are ±0.33 of the 6.04 m panel.
        "left": (-4.42, -5.77, 3.50 / (0.66 * 6.04)),
        "right": (3.40, 5.77, 3.50 / (0.66 * 6.04)),
    },
    "bordeaux_gantry_wide": {
        "feet": (-25.75, 13.25),
        "left": (-3.10, -1.75, 3.50 / (0.415 * 10.18)),
        # Narrow the exit stack so its left edge clears the adjacent through stack.
        "right": (5.08, 5.25 - 0.016 * 5.74 * 0.87, 0.87),
    },
}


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


def gantry_mesh(assembly, face_materials):
    mesh = Mesh()
    collision = Mesh()
    nominal = assembly["support_span_m"] / 2
    left_foot, right_foot = assembly.get("feet_m", (-nominal, nominal))
    beam_center = (left_foot + right_foot) / 2
    half_span = (right_foot - left_foot) / 2
    bottom = assembly["bottom_z_m"]
    beam_heights = [bottom + offset for offset in assembly["beam_offsets_m"]]
    post_top = max(beam_heights) + 0.27

    for target in (mesh, collision):
        for x in (left_foot, right_foot):
            target.box(CONCRETE, (x, 0.10, 0.09), (0.39, 0.37, 0.09))
            target.box(GALVANIZED, (x, 0.10, post_top / 2), (0.205, 0.19, post_top / 2))
        for height in beam_heights:
            target.box(GALVANIZED, (beam_center, 0.10, height), (half_span, 0.23, 0.145))

    for x in (left_foot, right_foot):
        mesh.box(GALVANIZED, (x, 0.10, 0.195), (0.31, 0.30, 0.025))
        for dx in (-0.25, 0.25):
            for dy in (-0.23, 0.23):
                mesh.box(GALVANIZED, (x + dx, 0.10 + dy, 0.233), (0.025, 0.025, 0.02))
        for height in beam_heights:
            joint_x = x + (0.205 if x == left_foot else -0.205)
            mesh.box(GALVANIZED, (joint_x, 0.10, height), (0.06, 0.26, 0.18))

    # Vertical rails carry offset and stacked panels back to the closest crossbeam.
    brackets = {}
    for panel, material_key in zip(assembly["panels"], face_materials):
        width, height = panel["width_m"], panel["height_m"]
        x = panel["center_x_m"]
        z = bottom + panel["bottom_offset_m"]
        panel_mesh(mesh, material_key, x, z, width, height)
        rail_z = z + height / 2
        beam_z = min(beam_heights, key=lambda value: abs(value - rail_z))
        mesh.box(BACK, (x, -0.196, rail_z), (width * 0.42, 0.038, 0.05))
        for bracket_x in (x - width * 0.31, x + width * 0.31):
            brackets.setdefault(round(bracket_x, 5), []).extend((rail_z, beam_z))

    for x, heights in brackets.items():
        lower, upper = min(heights), max(heights)
        mesh.box(GALVANIZED, (x, -0.139, (lower + upper) / 2), (0.051, 0.060, (upper - lower) / 2 + 0.075))

    return mesh, collision


def twin_post_mesh(assembly, face_materials):
    mesh = Mesh()
    collision = Mesh()
    span = assembly["support_span_m"]
    bottom = assembly["bottom_z_m"]
    post_top = bottom
    top_rail = bottom
    top = bottom
    cap_rails = {}

    for panel, material_key in zip(assembly["panels"], face_materials):
        width, height = panel["width_m"], panel["height_m"]
        x = panel["center_x_m"]
        z = bottom + panel["bottom_offset_m"]
        panel_mesh(mesh, material_key, x, z, width, height)
        top = max(top, z + height)
        rail_z = z + height / 2
        rail_half_width = width * 0.44
        if rail_half_width >= span / 2 + abs(x):
            mesh.box(BACK, (x, -0.186, rail_z), (rail_half_width, 0.050, 0.034))
            post_top = max(post_top, z + height - 0.07)
            top_rail = max(top_rail, rail_z)
        else:
            # One rear rail joins the adjacent route cartouches to the central extension.
            cap_rails[rail_z] = max(cap_rails.get(rail_z, 0), abs(x) + rail_half_width)

    for target in (mesh, collision):
        for x in (-span / 2, span / 2):
            target.box(GALVANIZED, (x, -0.091, post_top / 2), (0.053, 0.048, post_top / 2))

    if cap_rails:
        for rail_z, rail_half_width in cap_rails.items():
            mesh.box(BACK, (0, -0.186, rail_z), (rail_half_width, 0.050, 0.034))
        mesh.box(GALVANIZED, (0, -0.132, (top_rail + top) / 2), (0.045, 0.04, (top - top_rail) / 2 - 0.02))
    return mesh, collision


def build_mesh(assembly, face_materials):
    if assembly["mount"] == "gantry":
        return gantry_mesh(assembly, face_materials)
    if assembly["mount"] == "twin_post":
        return twin_post_mesh(assembly, face_materials)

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


def face_stage(texture):
    return {"baseColorMap": texture, "metallicFactor": 0, "roughnessFactor": 0.45, "retroreflectivity": 0.70}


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


def wide_gantry(assembly, frame):
    """Adjust support positions and move the original sign stacks over mapped lane axes."""
    panels = []
    for panel in assembly["panels"]:
        x = panel["center_x_m"]
        original_center, target_center, stretch = frame["left" if x < 0 else "right"]
        panels.append(dict(panel, center_x_m=target_center + (x - original_center) * stretch,
                           width_m=panel["width_m"] * stretch))
    return dict(assembly, feet_m=frame["feet"], bottom_z_m=assembly["bottom_z_m"] + 0.45, panels=panels)


def write_assembly(assembly, name, output, materials, textures):
    mesh, collision = build_mesh(assembly, textures)
    path = output / f"{name}.dae"
    write_dae(path, name, [(2, mesh)], collision)
    collada_materials(path, materials, textures)


def build(manifest_path, output, *, include_streaming_variants=False):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    (output / "faces").mkdir(parents=True, exist_ok=True)
    materials = {name: material(name, SUPPORT_STAGES[name]) for name in (POST, BACK, CONCRETE)}
    if any(assembly["mount"] in ("gantry", "twin_post") for assembly in manifest["assemblies"]):
        materials[GALVANIZED] = material(GALVANIZED, SUPPORT_STAGES[GALVANIZED])
    for assembly in manifest["assemblies"]:
        name = f"{PREFIX}_{assembly['id']}"
        textures = {}
        for panel in assembly["panels"]:
            face = f"{name}_{panel['id']}"
            texture = f"faces/{face}.color.png"
            textures[face] = texture
            copyfile(manifest_path.parent / panel["texture"], output / texture)
            materials[face] = material(face, face_stage(f"{VFS}/{texture}"))

        write_assembly(assembly, name, output, materials, textures)
        if include_streaming_variants:
            variant = f"{assembly['id']}_wide"
            if variant in WIDE_GANTRY_FRAMES:
                wide = wide_gantry(assembly, WIDE_GANTRY_FRAMES[variant])
                write_assembly(wide, f"{PREFIX}_{variant}", output, materials, textures)

    (output / "main.materials.json").write_text(
        json.dumps(materials, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help=f"Mesh directory installed at {VFS}")
    parser.add_argument("--include-streaming-variants", action="store_true")
    args = parser.parse_args()
    build(args.manifest, args.output, include_streaming_variants=args.include_streaming_variants)


if __name__ == "__main__":
    main()

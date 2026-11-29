#!/usr/bin/env python3
"""Render French direction sign faces and a scale preview from sign_faces.json."""

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from build_french_motorway_safety_faces import draw_corridor_face, draw_speed_face

PALETTE = {
    "white": ("#f2f0e7", "#232923"),
    "green": ("#13674e", "#f6f5eb"),
    "blue": ("#075195", "#f6f5eb"),
    "yellow": ("#f6bc43", "#27271e"),
    "red": ("#b72d30", "#f6f5eb"),
}

# The abbreviated words keep the reduced lettering seen in the references.
SPECIAL_TEXT = {
    "BRUAY LA B.": [("BRUAY ", 1, 0), ("LA", 0.68, 0), (" B.", 1, 0)],
    "Z.I. DE RUITZ": [("Z.I. ", 1, 0), ("DE", 0.72, 0), (" RUITZ", 1, 0)],
    "ST POL S/ T.": [("S", 1, 0), ("T", 0.58, 0.4), (" POL ", 1, 0),
                     ("S/", 0.62, 0.20), (" T.", 1, 0)],
    "Sᵀ OMER": [("S", 1, 0), ("T", 0.58, 0.4), (" OMER", 1, 0)],
}

ARROW_ANGLES = {
    "down": 0,
    "down_left": 45,
    "left": 90,
    "up_left": 135,
    "up": 180,
    "up_right": 225,
    "right": 270,
    "down_right": 315,
}


@lru_cache(maxsize=256)
def load_font(path, cap_height):
    reference = ImageFont.truetype(str(path), 100)
    _, top, _, bottom = reference.getbbox("H", anchor="ls")
    return ImageFont.truetype(str(path), max(1, round(100 * cap_height / (bottom - top))))


def lettering(label, font_path, cap_height, tracking=0.12, italic=False):
    spans = SPECIAL_TEXT.get(label, [(label, 1, 0)])
    mask = Image.new("L", (math.ceil(cap_height * (len(label) * 1.3 + 3)),
                           math.ceil(cap_height * 2.1)))
    draw = ImageDraw.Draw(mask)
    x = cap_height * 0.35
    baseline = cap_height * 1.55
    for text, scale, raise_by in spans:
        font = load_font(font_path, round(cap_height * scale))
        for character in text:
            draw.text((round(x), round(baseline - cap_height * raise_by)), character,
                      font=font, fill=255, anchor="ls")
            x += font.getlength(character) + cap_height * tracking * scale
    mask = mask.crop(mask.getbbox())
    if italic:
        lean = 0.19
        mask = mask.transform((mask.width + math.ceil(mask.height * lean), mask.height),
                              Image.Transform.AFFINE, (1, lean, -mask.height * lean, 0, 1, 0),
                              resample=Image.Resampling.BICUBIC)
        mask = mask.crop(mask.getbbox())
    return mask


def paint_lettering(image, label, font_path, ink, cap_height, window, *,
                    centered=False, right_aligned=False, tracking=0.12, italic=False):
    left, top, right, bottom = window
    mask = lettering(label, font_path, cap_height, tracking, italic)
    shrink = min(1, (right - left) / mask.width, (bottom - top) / mask.height)
    if shrink < 1:
        mask = mask.resize((round(mask.width * shrink), round(mask.height * shrink)),
                           Image.Resampling.LANCZOS)
    x = left
    if centered:
        x += (right - left - mask.width) / 2
    elif right_aligned:
        x = right - mask.width
    y = top + (bottom - top - mask.height) / 2
    image.paste(ink, (round(x), round(y)), mask)


def listel(draw, box, color, *, offset, radius, weight):
    left, top, right, bottom = box
    draw.rounded_rectangle((left + offset, top + offset, right - offset, bottom - offset),
                           radius=radius, outline=color, width=weight)


def exit_arrow(draw, center_x, center_y, span, ink):
    # The stem is transformed onto a 45-degree downward axis.
    outline = [(-0.54, -0.14), (0.10, -0.14), (0.01, -0.36), (0.51, 0),
               (0.01, 0.36), (0.10, 0.14), (-0.54, 0.14)]
    x_axis = span / math.sqrt(2)
    draw.polygon([(center_x + (x - y) * x_axis, center_y + (x + y) * x_axis)
                  for x, y in outline], fill=ink)


def motorway_symbol(draw, x, y, size, same_background):
    blue, white = PALETTE["blue"]
    if not same_background:
        draw.rectangle((x, y, x + size, y + size), fill=blue)
    edge = round(size * 0.062)
    draw.rectangle((x + edge, y + edge, x + size - edge, y + size - edge),
                   outline=white, width=max(1, round(size * 0.024)))

    def polygon(points):
        draw.polygon([(x + px * size, y + py * size) for px, py in points], fill=white)

    polygon([(0.39, 0.16), (0.47, 0.16), (0.40, 0.84), (0.24, 0.84)])
    polygon([(0.53, 0.16), (0.61, 0.16), (0.76, 0.84), (0.60, 0.84)])
    polygon([(0.20, 0.40), (0.80, 0.40), (0.80, 0.49), (0.20, 0.49)])
    polygon([(0.24, 0.44), (0.30, 0.44), (0.30, 0.60), (0.24, 0.60)])
    polygon([(0.70, 0.44), (0.76, 0.44), (0.76, 0.60), (0.70, 0.60)])


def draw_direction_arrow(draw, box, ink, direction):
    left, top, right, bottom = box
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    angle = math.radians(ARROW_ANGLES[direction])
    sine, cosine = math.sin(angle), math.cos(angle)
    outline = [(-0.12, -0.47), (0.12, -0.47), (0.12, 0.04), (0.35, 0.04),
               (0, 0.47), (-0.35, 0.04), (-0.12, 0.04)]
    points = [(x * cosine - y * sine, x * sine + y * cosine) for x, y in outline]
    max_x = max(abs(x) for x, _ in points)
    max_y = max(abs(y) for _, y in points)
    scale = min((right - left) / (2 * max_x), (bottom - top) / (2 * max_y))
    draw.polygon([(center_x + x * scale, center_y + y * scale) for x, y in points], fill=ink)


def centered_square(box):
    left, top, right, bottom = box
    size = min(right - left, bottom - top)
    return (left + right - size) / 2, (top + bottom - size) / 2, size


def draw_ferry(draw, box, ink):
    left, top, right, bottom = box
    width, height = right - left, bottom - top

    def point(x, y):
        return left + x * width, top + y * height

    draw.polygon([point(x, y) for x, y in
                  [(0.02, 0.59), (0.98, 0.59), (0.84, 0.78), (0.16, 0.78)]], fill=ink)
    draw.polygon([point(x, y) for x, y in
                  [(0.26, 0.56), (0.29, 0.36), (0.36, 0.36), (0.43, 0.22),
                   (0.61, 0.22), (0.72, 0.36), (0.81, 0.40), (0.85, 0.56)]], fill=ink)
    wheel_radius = min(width, height) * 0.067
    for wheel_x in (0.40, 0.75):
        x, y = point(wheel_x, 0.54)
        draw.ellipse((x - wheel_radius, y - wheel_radius, x + wheel_radius,
                      y + wheel_radius), fill=ink)
    wave = [point(index / 12, 0.88 + math.sin(index * math.pi / 2) * 0.045)
            for index in range(1, 12)]
    draw.line(wave, fill=ink, width=max(1, round(height * 0.055)), joint="curve")


def draw_ring_road(draw, box, ink):
    x, y, size = centered_square(box)
    weight = max(1, round(size * 0.09))
    for inset in (0.11, 0.24):
        draw.arc((x + size * inset, y + size * inset, x + size * (1 - inset),
                  y + size * (1 - inset)), 50, 305, fill=ink, width=weight)
    draw.line((x + size * 0.64, y + size * 0.78, x + size * 0.87, y + size * 0.96),
              fill=ink, width=weight)
    draw.line((x + size * 0.73, y + size * 0.67, x + size * 0.96, y + size * 0.83),
              fill=ink, width=weight)


def layout_font(item, font):
    label = item["text"]
    needs_din = label not in SPECIAL_TEXT and any(c.islower() or c == "°" for c in label)
    if item.get("font", "din" if needs_din else "typoroute") == "typoroute":
        return font
    return Path(__file__).with_name("fonts") / "town" / "D-DIN.ttf"


def draw_layout_item(image, draw, item, font, ink):
    width, height = image.size
    left, top, right, bottom = item["box"]
    box = (left * width, top * height, right * width, bottom * height)
    left, top, right, bottom = box
    item_height = bottom - top
    item_type = item["type"]
    if item_type == "arrow":
        draw_direction_arrow(draw, box, ink, item.get("direction", "down"))
        return
    if item_type == "motorway":
        motorway_symbol(draw, *centered_square(box), item.get("same_background", False))
        return
    if item_type in ("ferry", "ring_road"):
        if "color" in item:
            background, ink = PALETTE[item["color"]]
            draw.rectangle(box, fill=background)
        pictogram = draw_ferry if item_type == "ferry" else draw_ring_road
        pictogram(draw, box, ink)
        return

    default_align, default_height = "left", 0.65
    if item_type in ("badge", "cartouche"):
        fill = None
        if item_type == "cartouche":
            fill, ink = PALETTE[item["color"]]
        radius = item_height * (0.5 if item.get("shape") == "pill" else 0.08)
        draw.rounded_rectangle(box, radius=round(radius), fill=fill, outline=ink,
                               width=max(1, round(item_height * 0.035)))
        padding = item_height * 0.14
        box = (left + padding, top, right - padding, bottom)
        default_align, default_height = "center", 0.56
    elif item_type != "text":
        raise ValueError(f"Unknown sign layout item {item_type!r}")

    align = item.get("align", default_align)
    paint_lettering(image, item["text"], layout_font(item, font), ink,
                    item_height * item.get("cap_height", default_height), box,
                    centered=align == "center", right_aligned=align == "right",
                    tracking=item.get("tracking", 0.12), italic=item.get("italic", False))


def render_face(panel, font_path):
    width = 1536
    height = round(width * panel["height_m"] / panel["width_m"])
    role = panel.get("role")
    if role == "speed_safety":
        return draw_speed_face(width, height, font_path)
    if role == "corridor_safety":
        return draw_corridor_face(width, height, panel["variant"])

    background, ink = PALETTE[panel["color"]]
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    listel(draw, (0, 0, width - 1, height - 1), ink, offset=round(height * 0.037),
           radius=round(height * 0.075), weight=max(3, round(height * 0.022)))

    if "layout" in panel:
        for item in panel["layout"]:
            draw_layout_item(image, draw, item, font_path, ink)
        return image

    if role == "exit_header":
        label_left = width * 0.060
        label_top = height * 0.14
        label_right = label_left + height * (1.14 if len(panel["label"]) == 4 else 1.26)
        label_bottom = height * 0.56
        yellow, dark = PALETTE["yellow"]
        draw.rounded_rectangle((label_left, label_top, label_right, label_bottom),
                               radius=round(height * 0.028), fill=yellow)
        listel(draw, (label_left, label_top, label_right, label_bottom), dark,
               offset=round(height * 0.015), radius=round(height * 0.021),
               weight=max(2, round(height * 0.013)))
        paint_lettering(image, panel["label"], font_path, dark, height * 0.245,
                        (label_left + height * 0.07, label_top,
                         label_right - height * 0.07, label_bottom), centered=True,
                        tracking=0.09)
        exit_arrow(draw, width * 0.825, height * 0.51, height * 0.82, ink)
        return image

    if role == "route_cap":
        paint_lettering(image, panel["label"], font_path, ink, height * 0.58,
                        (width * 0.09, height * 0.08, width * 0.91, height * 0.92),
                        centered=True, tracking=0.095)
        return image

    left = width * 0.065
    right = width * 0.94
    if panel.get("motorway"):
        size = height * 0.66
        motorway_symbol(draw, left, (height - size) / 2, size, panel["color"] == "blue")
        left += size + width * 0.06

    lines = panel.get("lines", [panel["label"]])
    if len(lines) == 2:
        cap_height = height * 0.285
        long_mask = max(lettering(line, font_path, cap_height).width for line in lines)
        cap_height *= min(1, (right - left) / long_mask)
        for row, line in enumerate(lines):
            paint_lettering(image, line, font_path, ink, cap_height,
                            (left, height * (0.085 + row * 0.43), right,
                             height * (0.485 + row * 0.43)))
    else:
        paint_lettering(image, lines[0], font_path, ink, height * 0.53,
                        (left, height * 0.09, right, height * 0.91),
                        italic=panel.get("italic", False))
    return image


def render_rocade_preview(assemblies, rendered, font_path):
    scale = 120
    card_width = 450
    top = 150
    bottom = 725
    preview = Image.new("RGB", (card_width * len(assemblies), 805), "#e1e7eb")
    draw = ImageDraw.Draw(preview)
    title_font = ImageFont.truetype(str(font_path), 38)
    label_font = ImageFont.truetype(str(font_path), 26)
    draw.text((32, 30), "FRENCH ROAD SIGNS  /  ROCADE MINIÈRE", fill="#20282b", font=title_font)
    for index, assembly in enumerate(assemblies):
        center = index * card_width + card_width // 2
        panel_top = top
        panel_stack_height = sum(panel["height_m"] + panel["gap_after_m"]
                                 for panel in assembly["panels"]) * scale
        draw.rounded_rectangle((center - 216, 115, center + 216, bottom), radius=15,
                               fill="#d6dee3")
        if assembly["mount"] == "cantilever":
            bracket_y = round(panel_top + panel_stack_height * 0.55)
            draw.rectangle((center, bracket_y, center + 212, bracket_y + 15), fill="#43534c")
            draw.rectangle((center - 9, panel_top + 20, center + 9,
                            panel_top + panel_stack_height - 16), fill="#43534c")
        else:
            draw.rectangle((center - 8, panel_top - 15, center + 8, bottom), fill="#43534c")
        for panel in assembly["panels"]:
            size = (round(panel["width_m"] * scale), round(panel["height_m"] * scale))
            image = rendered[panel["texture"]].resize(size, Image.Resampling.LANCZOS)
            preview.paste(image, (center - size[0] // 2, round(panel_top)))
            panel_top += (panel["height_m"] + panel["gap_after_m"]) * scale
        label = assembly["label"].split(" – ", 1)[0]
        if assembly["id"].startswith("d301"):
            label += " / " + assembly["id"].split("_", 1)[1]
        draw.text((center, 752), label.upper(), fill="#20282b", font=label_font, anchor="mt")
    return preview


def render_mounted_preview(assembly, rendered, font, width):
    panels = []
    stack_height = sum(panel["height_m"] + panel["gap_after_m"] for panel in assembly["panels"])
    left, right = 0, 0
    for panel in assembly["panels"]:
        stack_height -= panel["height_m"]
        x = panel.get("center_x_m", 0)
        z = assembly["bottom_z_m"] + panel.get("bottom_offset_m", stack_height)
        panels.append((panel, x, z))
        stack_height -= panel["gap_after_m"]
        left = min(left, x - panel["width_m"] / 2)
        right = max(right, x + panel["width_m"] / 2)

    span = assembly.get("support_span_m", (right - left) * 0.56)
    left = min(left, -span / 2 - 0.2)
    right = max(right, span / 2 + 0.2)
    roof = max(z + panel["height_m"] for panel, _, z in panels)
    beams = [assembly["bottom_z_m"] + offset for offset in assembly.get("beam_offsets_m", [])]
    scale = min(105, (width - 110) / (right - left), 610 / roof)
    ground_y = round(94 + roof * scale)
    image = Image.new("RGB", (width, ground_y + 26), "#d6dee3")
    draw = ImageDraw.Draw(image)
    x_center = (width - (left + right) * scale) / 2
    title = ImageFont.truetype(str(font), 34)
    draw.text((32, 22), assembly["label"], fill="#20282b", font=title)

    steel = "#53636b"
    posts = (round(x_center - span * scale / 2), round(x_center + span * scale / 2))
    post_width = max(3, round(scale * 0.25))
    if beams:
        beam_y = [round(ground_y - z * scale) for z in sorted(beams, reverse=True)]
        post_top = beam_y[0] - post_width // 2
        for y in beam_y:
            draw.line((posts[0], y, posts[1], y), fill=steel, width=post_width)
    else:
        post_top = round(ground_y - (roof - 0.12) * scale)
    for x in posts:
        draw.line((x, post_top, x, ground_y), fill=steel, width=post_width)
    draw.line((posts[0] - 20, ground_y, posts[1] + 20, ground_y), fill="#8a9ba3", width=2)

    for panel, x, z in panels:
        size = (round(panel["width_m"] * scale), round(panel["height_m"] * scale))
        image.paste(rendered[panel["texture"]].resize(size, Image.Resampling.LANCZOS),
                    (round(x_center + x * scale - size[0] / 2),
                     round(ground_y - (z + panel["height_m"]) * scale)))
    return image


def render_preview(assemblies, rendered, font, destination):
    rocade = [a for a in assemblies if a["mount"] in ("post", "cantilever")]
    mounted = [a for a in assemblies if a["mount"] in ("gantry", "twin_post")]
    galleries = []
    if rocade:
        galleries.append(render_rocade_preview(rocade, rendered, font))
    if mounted:
        caption_font = Path(__file__).with_name("fonts") / "town" / "D-DIN.ttf"
        galleries.extend(render_mounted_preview(a, rendered, caption_font, 1764) for a in mounted)
    width = max(gallery.width for gallery in galleries)
    height = sum(gallery.height for gallery in galleries) + 18 * (len(galleries) - 1)
    preview = Image.new("RGB", (width, height), "#e1e7eb")
    y = 0
    for gallery in galleries:
        preview.paste(gallery, ((width - gallery.width) // 2, y))
        y += gallery.height + 18
    preview.save(destination, optimize=True)


def build(manifest, font, output, preview=None):
    assemblies = json.loads(manifest.read_text(encoding="utf-8"))["assemblies"]
    rendered = {}
    for assembly in assemblies:
        for panel in assembly["panels"]:
            texture = panel["texture"]
            face = render_face(panel, font)
            rendered[texture] = face
            destination = output / texture
            destination.parent.mkdir(parents=True, exist_ok=True)
            face.resize((1024, 1024), Image.Resampling.LANCZOS).save(destination, optimize=True)
    if preview is not None:
        render_preview(assemblies, rendered, font, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True, help="Path to Typoroute2002-L1_100.ttf")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory that will contain the faces subdirectory")
    parser.add_argument("--preview", type=Path, help="Optional PNG of the assembled sign faces")
    args = parser.parse_args()
    build(args.manifest, args.font, args.output, args.preview)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render French direction sign faces and a scale preview from sign_faces.json."""

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PALETTE = {
    "white": ("#f2f0e7", "#232923"),
    "green": ("#13674e", "#f6f5eb"),
    "blue": ("#075195", "#f6f5eb"),
    "yellow": ("#f6bc43", "#27271e"),
}

# The abbreviated words keep the reduced lettering seen in the references.
SPECIAL_TEXT = {
    "BRUAY LA B.": [("BRUAY ", 1, 0), ("LA", 0.68, 0), (" B.", 1, 0)],
    "Z.I. DE RUITZ": [("Z.I. ", 1, 0), ("DE", 0.72, 0), (" RUITZ", 1, 0)],
    "ST POL S/ T.": [("S", 1, 0), ("T", 0.58, 0.4), (" POL ", 1, 0),
                     ("S/", 0.62, 0.20), (" T.", 1, 0)],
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
                    centered=False, tracking=0.12, italic=False):
    left, top, right, bottom = window
    mask = lettering(label, font_path, cap_height, tracking, italic)
    shrink = min(1, (right - left) / mask.width, (bottom - top) / mask.height)
    if shrink < 1:
        mask = mask.resize((round(mask.width * shrink), round(mask.height * shrink)),
                           Image.Resampling.LANCZOS)
    x = left + (right - left - mask.width) / 2 if centered else left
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


def render_face(panel, font_path):
    width = 1536
    height = round(width * panel["height_m"] / panel["width_m"])
    background, ink = PALETTE[panel["color"]]
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    role = panel.get("role")
    listel(draw, (0, 0, width - 1, height - 1), ink, offset=round(height * 0.037),
           radius=round(height * 0.075), weight=max(3, round(height * 0.022)))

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


def render_preview(assemblies, rendered, font_path, destination):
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

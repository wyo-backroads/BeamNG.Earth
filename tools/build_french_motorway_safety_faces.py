"""Draw the original illustrations for the French motorway safety signs."""

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DIN_FONT = Path(__file__).with_name("fonts") / "town" / "D-DIN.ttf"
WHITE = "#f8f7f0"
BLACK = "#25292a"
RED = "#cb3038"
BLUE = "#075195"


def fit_text(image, text, box, face=DIN_FONT, *, ink=WHITE, bold=False, italic=False):
    left, top, right, bottom = box
    font = ImageFont.truetype(str(face), max(1, round((bottom - top) * 1.6)))
    weight = max(1, round(font.size * 0.028)) if bold else 0
    x0, y0, x1, y1 = font.getbbox(text, stroke_width=weight)
    mask = Image.new("L", (x1 - x0, y1 - y0))
    ImageDraw.Draw(mask).text((-x0, -y0), text, font=font, fill=255, stroke_width=weight)
    if italic:
        slant = mask.height * 0.22
        mask = mask.transform((math.ceil(mask.width + slant), mask.height),
                              Image.Transform.AFFINE, (1, 0.22, -slant, 0, 1, 0),
                              resample=Image.Resampling.BICUBIC)
    scale = min((right - left) / mask.width, (bottom - top) / mask.height)
    mask = mask.resize((round(mask.width * scale), round(mask.height * scale)),
                       Image.Resampling.LANCZOS)
    image.paste(ink, (round((left + right - mask.width) / 2),
                      round((top + bottom - mask.height) / 2)), mask)


def draw_cloud(image, box):
    left, top, right, bottom = box
    width, height = round(right - left), round(bottom - top)
    cloud = Image.new("L", (width, height))
    draw = ImageDraw.Draw(cloud)
    for x0, y0, x1, y1 in [(0.10, 0.31, 0.40, 0.75), (0.24, 0.13, 0.58, 0.76),
                           (0.46, 0.22, 0.75, 0.75), (0.60, 0.35, 0.89, 0.75)]:
        draw.ellipse((x0 * width, y0 * height, x1 * width, y1 * height), fill=255)
    draw.rectangle((width * 0.25, height * 0.42, width * 0.76, height * 0.75), fill=255)
    stroke = max(1, round(width * 0.025))
    xy = (round(left), round(top))
    image.paste(BLACK, xy, cloud.filter(ImageFilter.MaxFilter(stroke * 2 + 1)))
    image.paste(WHITE, xy, cloud)
    draw = ImageDraw.Draw(image)
    for x in (0.34, 0.51, 0.68):
        draw.line((left + width * x, top + height * 0.83,
                   left + width * (x - 0.075), top + height * 0.99),
                  fill=BLACK, width=stroke * 2)


def draw_speed_face(width, height, sign_font):
    image = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(image)

    def box(left, top, right, bottom):
        return left * width, top * height, right * width, bottom * height

    draw.rounded_rectangle(box(0.026, 0.024, 0.974, 0.976), radius=round(width * 0.026),
                           outline=BLUE, width=round(width * 0.009))
    draw.rounded_rectangle(box(0.047, 0.039, 0.953, 0.200), radius=round(width * 0.022), fill=BLUE)
    fit_text(image, "Pour votre sécurité,", box(0.084, 0.064, 0.916, 0.111), bold=True)
    fit_text(image, "la vitesse est limitée", box(0.084, 0.125, 0.916, 0.174), bold=True)

    for label, x, y, radius in [("130", 0.785, 0.423, 0.333), ("110", 0.199, 0.628, 0.332)]:
        cx, cy, r = x * width, y * height, radius * width
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=RED)
        inside = r * 0.80
        draw.ellipse((cx - inside, cy - inside, cx + inside, cy + inside), fill=WHITE)
        label_left = max(width * 0.050, cx - r * 0.52)
        label_right = min(width * 0.952, cx + r * 0.52)
        fit_text(image, label, (label_left, cy - r * 0.38, label_right, cy + r * 0.38),
                 face=sign_font, ink=BLACK, bold=True)
    draw_cloud(image, box(0.055, 0.378, 0.405, 0.534))
    draw.rounded_rectangle(box(0.047, 0.844, 0.953, 0.961), radius=round(width * 0.022), fill=BLUE)
    fit_text(image, "contrôles fréquents", box(0.105, 0.867, 0.895, 0.930), bold=True)
    return image


def draw_service_van(image, center, length):
    width = round(length * 0.53)
    van = Image.new("RGBA", (width, length))
    draw = ImageDraw.Draw(van)
    draw.rounded_rectangle((width * 0.06, length * 0.04, width * 0.94, length * 0.96),
                           radius=round(width * 0.18), fill="#d2d7cf", outline=BLACK,
                           width=max(1, round(length * 0.04)))
    draw.rounded_rectangle((width * 0.17, length * 0.14, width * 0.83, length * 0.32),
                           radius=round(width * 0.12), fill="#526976")
    draw.rectangle((width * 0.23, length * 0.35, width * 0.77, length * 0.78), fill="#eaeee6")
    draw.rectangle((width * 0.15, length * 0.76, width * 0.85, length * 0.92), fill="#f3d65b")
    for y in (0.77, 0.84):
        points = [(width * 0.16, length * (y + 0.05)), (width * 0.5, length * y),
                  (width * 0.84, length * (y + 0.05))]
        draw.line(points, fill=RED, width=max(2, round(length * 0.027)))
    draw.rounded_rectangle((width * 0.29, length * 0.34, width * 0.71, length * 0.41),
                           radius=round(width * 0.09), fill="#ff9c3d")
    van = van.rotate(-39, expand=True, resample=Image.Resampling.BICUBIC)
    image.paste(van, (round(center[0] - van.width / 2), round(center[1] - van.height / 2)), van)


def curved_arrow(draw, points, thickness):
    start, curve_start, curve_end, end = points
    curve = []
    for index in range(25):
        t = index / 24
        s = 1 - t
        curve.append(tuple(s**3 * a + 3 * s**2 * t * b + 3 * s * t**2 * c + t**3 * d
                           for a, b, c, d in zip(start, curve_start, curve_end, end)))
    draw.line(curve, fill=WHITE, width=thickness, joint="curve")
    theta = math.atan2(end[1] - curve_end[1], end[0] - curve_end[0])
    back = (math.cos(theta) * thickness * 2, math.sin(theta) * thickness * 2)
    across = (-math.sin(theta) * thickness, math.cos(theta) * thickness)
    draw.polygon([end, (end[0] - back[0] + across[0], end[1] - back[1] + across[1]),
                  (end[0] - back[0] - across[0], end[1] - back[1] - across[1])], fill=WHITE)


def draw_corridor_face(width, height, variant):
    background = "#27332e"
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)

    def point(x, y):
        return x * width, y * height

    def scene_point(x, y):
        return point(x, 0.035 + y * 0.77)

    def polygon(outline, fill):
        draw.polygon([scene_point(x, y) for x, y in outline], fill=fill)

    polygon([(0.0, 0.39), (1.0, 0.34), (1.0, 1.0), (0.0, 1.0)], "#326c4f")
    polygon([(0.0, 0.71), (0.0, 1.0), (0.62, 1.0), (0.985, 0.375), (0.74, 0.332)], "#4a504e")
    polygon([(0.66, 0.942), (0.81, 0.548), (0.985, 0.375), (0.72, 0.942)], "#f5aa48")
    for start, end in [((0.10, 0.89), (0.24, 0.77)), ((0.33, 0.70), (0.46, 0.60)),
                       ((0.54, 0.55), (0.65, 0.46)), ((0.72, 0.41), (0.78, 0.36))]:
        draw.line((*scene_point(*start), *scene_point(*end)), fill="#c3c7be",
                  width=round(width * 0.018))
    draw_service_van(image, scene_point(0.843, 0.557), round(height * 0.235))

    if variant == "move":
        waypoints = [(0.61, 0.875), (0.69, 0.705), (0.66, 0.62), (0.53, 0.564)]
        curved_arrow(draw, [scene_point(*p) for p in waypoints], round(width * 0.045))
    elif variant == "change_lane":
        waypoints = [(0.59, 0.884), (0.69, 0.702), (0.40, 0.718), (0.29, 0.619)]
        curved_arrow(draw, [scene_point(*p) for p in waypoints], round(width * 0.045))

    draw.rectangle((*point(0, 0.765), *point(1, 1)), fill=background)
    draw.rounded_rectangle((*point(0.023, 0.024), *point(0.977, 0.976)),
                           radius=round(width * 0.037), outline="#eab856",
                           width=round(width * 0.022))
    fit_text(image, "corridor de sécurité", (*point(0.065, 0.092), *point(0.935, 0.189)),
             bold=True, italic=True)
    captions = {
        "slow": ("je ralentis",),
        "move": ("je m’éloigne",),
        "change_lane": ("je change de", "voie si possible"),
    }[variant]
    for index, caption in enumerate(captions):
        top = 0.809 if len(captions) == 1 else 0.778 + 0.087 * index
        fit_text(image, caption, (*point(0.08, top), *point(0.92, top + 0.084)),
                 bold=True, italic=True)
    return image

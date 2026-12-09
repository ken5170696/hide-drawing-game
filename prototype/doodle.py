"""Stroke data from the web canvas: style statistics, transforms and rendering.

A stroke is {"points": [[x, y], ...], "width": float, "color": "#rrggbb"}
in canvas pixels (the canvas is CANVAS x CANVAS).
"""
import math
import random

from PIL import Image, ImageDraw

CANVAS = 512
OUT = 768          # size of every generated puzzle image
SS = 2             # supersampling factor for anti-aliased lines
EDGE_MARGIN = 16   # pixels the hidden drawing keeps from the image border

DIFFICULTIES = ("easy", "medium", "hard")
# how big the hidden drawing is (fraction of the image side) and how far it may rotate
SIZE = {"easy": 0.40, "medium": 0.28, "hard": 0.20}
ROTATION = {"easy": 10, "medium": 35, "hard": 60}
QUESTION_LIMIT = {"easy": 10, "medium": 7, "hard": 5}


def bbox(strokes):
    xs = [p[0] for s in strokes for p in s["points"]]
    ys = [p[1] for s in strokes for p in s["points"]]
    return min(xs), min(ys), max(xs), max(ys)


def style_stats(strokes):
    """The parts of player A's style we imitate: line width, palette and jitter."""
    widths = [s["width"] for s in strokes]
    colors = list(dict.fromkeys(s["color"] for s in strokes))
    turns = []
    for s in strokes:
        pts = s["points"]
        for a, b, c in zip(pts, pts[1:], pts[2:]):
            a1 = math.atan2(b[1] - a[1], b[0] - a[0])
            a2 = math.atan2(c[1] - b[1], c[0] - b[0])
            turns.append(abs((a2 - a1 + math.pi) % (2 * math.pi) - math.pi))
    return {
        "width": sum(widths) / len(widths),
        "colors": colors,
        "jitter": (sum(turns) / len(turns)) if turns else 0.2,
    }


def place(strokes, difficulty, rng, size=None, rotation=None, center=None, angle=None):
    """Scale, rotate and position the drawing inside an OUT x OUT image.

    size / rotation override the per-difficulty defaults (fraction of the image side, max degrees).
    center (pixels) and angle (degrees) pin the placement, e.g. from the MLLM's hiding plan;
    without them the position and angle are random.
    Returns (transformed strokes, [x, y, w, h] box of the hidden drawing).
    """
    size = SIZE[difficulty] if size is None else size
    rotation = ROTATION[difficulty] if rotation is None else rotation
    x0, y0, x1, y1 = bbox(strokes)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0, 1)
    scale = size * OUT / side
    ang = math.radians(angle if angle is not None else rng.uniform(-rotation, rotation))
    cos, sin = math.cos(ang), math.sin(ang)
    # extent of the rotated drawing around its centre, so it can go anywhere it still fits (edges included)
    rel = [((p[0] - cx) * scale * cos - (p[1] - cy) * scale * sin,
            (p[0] - cx) * scale * sin + (p[1] - cy) * scale * cos) for s in strokes for p in s["points"]]
    m = EDGE_MARGIN
    lo_x, hi_x = m - min(x for x, _ in rel), OUT - m - max(x for x, _ in rel)
    lo_y, hi_y = m - min(y for _, y in rel), OUT - m - max(y for _, y in rel)
    if lo_x > hi_x:
        lo_x = hi_x = OUT / 2
    if lo_y > hi_y:
        lo_y = hi_y = OUT / 2
    if center is None:
        tx, ty = rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)
    else:
        tx = min(max(center[0], lo_x), hi_x)
        ty = min(max(center[1], lo_y), hi_y)

    def tf(p):
        x, y = (p[0] - cx) * scale, (p[1] - cy) * scale
        return [tx + x * cos - y * sin, ty + x * sin + y * cos]

    out = [{**s, "points": [tf(p) for p in s["points"]], "width": s["width"] * scale ** 0.5}
           for s in strokes]
    bx0, by0, bx1, by1 = bbox(out)
    pad = 8
    return out, [round(bx0 - pad), round(by0 - pad), round(bx1 - bx0 + 2 * pad), round(by1 - by0 + 2 * pad)]


def draw_strokes(draw, strokes, color=None, width_mul=1.0):
    for s in strokes:
        pts = [(x * SS, y * SS) for x, y in s["points"]]
        w = max(1, round(s["width"] * width_mul * SS))
        c = color or s["color"]
        if len(pts) > 1:
            draw.line(pts, fill=c, width=w, joint="curve")
        for x, y in (pts[0], pts[-1]):              # round caps
            draw.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=c)


def new_canvas(bg):
    img = Image.new("RGB", (OUT * SS, OUT * SS), bg)
    return img, ImageDraw.Draw(img)


def finish(img):
    return img.resize((OUT, OUT), Image.LANCZOS)


def reveal(image, placed):
    """The puzzle with A's original lines traced on top in red, shown once the round is over."""
    big = image.convert("RGB").resize((OUT * SS, OUT * SS))
    draw = ImageDraw.Draw(big)
    draw_strokes(draw, placed, color="#ffffff", width_mul=2.6)   # white halo keeps red readable on any scene
    draw_strokes(draw, placed, color="#e53935", width_mul=1.6)
    return finish(big)


def render_plain(strokes, bg="#ffffff"):
    """Player A's drawing as drawn, scaled to OUT (used as the style reference)."""
    img = Image.new("RGB", (CANVAS * SS, CANVAS * SS), bg)
    d = ImageDraw.Draw(img)
    for s in strokes:
        pts = [(x * SS, y * SS) for x, y in s["points"]]
        w = max(1, round(s["width"] * SS))
        if len(pts) > 1:
            d.line(pts, fill=s["color"], width=w, joint="curve")
        for x, y in (pts[0], pts[-1]):
            d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=s["color"])
    return img.resize((OUT, OUT), Image.LANCZOS)


def rng_for(seed):
    return random.Random(seed)

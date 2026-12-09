"""CPU hider: builds a cluttered scene out of player A's own strokes and hides the drawing in it.

No model download needed. Difficulty controls clutter density, how much clutter
crosses the drawing, and whether the drawing keeps its own colours.
"""
import math

import doodle

# clutter is spread evenly: piling it onto the drawing would mark the spot
CLUTTER = {"easy": 40, "medium": 110, "hard": 190}
PAPER = ["#fbf8f1", "#f6f7fb", "#f7f3ea", "#f2f6f2"]


def _fragment(src, rng, cx, cy, size):
    """A piece of one of A's strokes, moved, rotated and resized to look like a new mark."""
    pts = src["points"]
    if len(pts) > 4:
        a = rng.randrange(0, len(pts) - 3)
        b = rng.randrange(a + 3, len(pts) + 1)
        pts = pts[a:b]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1)
    k = size / span
    ang = rng.uniform(0, 2 * math.pi)
    c, s = math.cos(ang), math.sin(ang)
    return [[cx + ((x - mx) * c - (y - my) * s) * k, cy + ((x - mx) * s + (y - my) * c) * k] for x, y in pts]


def _scribble(rng, cx, cy, size, jitter):
    """A hand-drawn-looking curve whose wobble matches A's measured jitter."""
    n = rng.randint(8, 22)
    step = size / n * 1.8
    ang = rng.uniform(0, 2 * math.pi)
    x, y = cx, cy
    pts = [[x, y]]
    curl = rng.uniform(-0.35, 0.35)
    for _ in range(n):
        ang += curl + rng.gauss(0, max(jitter, 0.05))
        x += math.cos(ang) * step
        y += math.sin(ang) * step
        pts.append([x, y])
    return pts


def _place_sketch(sketch, rng, cx, cy, size):
    """A Sketch-RNN doodle (list of strokes) resized to `size`, slightly tilted, centred at (cx, cy)."""
    pts = [p for s in sketch for p in s]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    k = size / max(max(xs) - min(xs), max(ys) - min(ys), 1)
    ang = rng.uniform(-0.45, 0.45)
    c, s = math.cos(ang), math.sin(ang)
    return [[[cx + ((x - mx) * c - (y - my) * s) * k, cy + ((x - mx) * s + (y - my) * c) * k] for x, y in st]
            for st in sketch if len(st) > 1]


def build_scene(strokes, difficulty, seed, scenery=None, clutter_mul=1.0):
    """The scene alone (nothing hidden yet), so the MLLM can look at it and plan where to hide.

    scenery: optional Sketch-RNN doodles from the browser, each a list of strokes ([[x, y], ...]).
    clutter_mul: >1 busier (harder), <1 sparser (easier); set by the self-check loop.
    """
    rng = doodle.rng_for(seed)
    style = doodle.style_stats(strokes)
    unit = doodle.SIZE[difficulty] * doodle.OUT       # clutter marks are drawing-sized pieces

    marks = []      # each: {"points", "width", "color", "group"} — a Sketch-RNN doodle is one group
    # a Sketch-RNN doodle brings several strokes, so fewer marks keep the density comparable
    for g in range(int(CLUTTER[difficulty] * clutter_mul * (0.55 if scenery else 1.0))):
        cx, cy = rng.uniform(0, doodle.OUT), rng.uniform(0, doodle.OUT)
        size = unit * rng.uniform(0.25, 0.7)
        width = style["width"] * rng.uniform(0.7, 1.3) * (unit / 220) ** 0.5
        color = rng.choice(style["colors"])
        roll = rng.random()
        if scenery and roll < 0.55:          # a whole flower / bird / snail, redrawn in A's style
            for pts in _place_sketch(rng.choice(scenery), rng, cx, cy, size * 1.1):
                marks.append({"points": pts, "width": width, "color": color, "group": g})
            continue
        if roll < (0.8 if scenery else 0.6):
            pts = _fragment(rng.choice(strokes), rng, cx, cy, size)
        else:
            pts = _scribble(rng, cx, cy, size, style["jitter"])
        marks.append({"points": pts, "width": width, "color": color, "group": g})

    return {"marks": marks, "paper": rng.choice(PAPER), "seed": seed, "difficulty": difficulty,
            "colors": style["colors"],
            "scene_zh": "用你的筆觸重畫的 Sketch-RNN 花園" if scenery else "用你的筆觸畫成的塗鴉森林"}


def render_scene(scene):
    img, draw = doodle.new_canvas(scene["paper"])
    doodle.draw_strokes(draw, scene["marks"])
    return doodle.finish(img)


def size_range(difficulty):
    s = doodle.SIZE[difficulty]
    return round(s * 0.8, 2), round(s * 1.2, 2)


def compose(strokes, scene, plan=None, size_mul=1.0):
    """Hide the drawing in the scene. plan = MLLM hiding plan ({"x", "y", "size", "rotation"}) or None
    for a random spot. size_mul shrinks/grows the drawing (set by the self-check loop)."""
    difficulty = scene["difficulty"]
    rng = doodle.rng_for(scene["seed"] + 1)
    lo, hi = size_range(difficulty)
    if plan:
        size = min(max(float(plan["size"]), lo), hi) * size_mul
        angle = min(max(float(plan["rotation"]), -60), 60)
        center = (float(plan["x"]) * doodle.OUT, float(plan["y"]) * doodle.OUT)
        placed, box = doodle.place(strokes, difficulty, rng, size=size, center=center, angle=angle)
    else:
        placed, box = doodle.place(strokes, difficulty, rng, size=doodle.SIZE[difficulty] * size_mul)

    marks = scene["marks"]
    if difficulty == "easy":                         # easy: leave the drawing in the clear
        bx, by, bw, bh = box
        near = {m["group"] for m in marks
                if any(bx - 20 < x < bx + bw + 20 and by - 20 < y < by + bh + 20 for x, y in m["points"])}
        marks = [m for m in marks if m["group"] not in near]

    img, draw = doodle.new_canvas(scene["paper"])
    if difficulty == "easy":
        doodle.draw_strokes(draw, marks)
        doodle.draw_strokes(draw, placed, width_mul=1.15)
    else:
        # the hidden drawing goes underneath, so crossing clutter breaks its outline
        recolor = rng.choice(scene["colors"]) if difficulty == "hard" else None
        doodle.draw_strokes(draw, placed, color=recolor)
        doodle.draw_strokes(draw, marks)
    return doodle.finish(img), box, {"engine": "lite", "scene_zh": scene["scene_zh"], "placed": placed}


def generate(strokes, difficulty, seed, scene=None, scenery=None):
    """Random placement, no MLLM (kept for callers that don't plan)."""
    return compose(strokes, build_scene(strokes, difficulty, seed, scenery))

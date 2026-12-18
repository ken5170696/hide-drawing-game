"""GPU hider: the scene's own elements form the shape of player A's drawing.

Stable Diffusion 1.5 + QR Code Monster ControlNet, conditioned on a soft silhouette
of the drawing (dark outline + slightly darker interior on grey), so leaves, books, ...
arrange themselves into its shape instead of an object being pasted on top.

Whether the shape comes out is partly luck, so several candidates are generated and
scored (hide_score.py); each difficulty keeps its best candidate. The drawing is smaller on
harder puzzles, lands somewhere new each time, and shares the scene with a few decoy objects.
Needs requirements-diffusion.txt and ~6 GB of model downloads on first run.
"""
import re

import numpy as np
from PIL import Image, ImageDraw

import doodle
import hide_score

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONTROLNET = ("monster-labs/control_v1p_sd15_qrcode_monster", "v2")
IP_ADAPTER = ("h94/IP-Adapter", "models", "ip-adapter_sd15.safetensors")

NEGATIVE = ("blurry, low quality, text, letters, words, writing, numbers, signboard with words, logo, "
            "watermark, frame, border")   # any lettering comes out as gibberish
BUSY = (", intricate, densely packed, many different small objects scattered around, "
        "many small details, hidden object puzzle illustration")
# Each difficulty gets its own candidates: the drawing is smaller on harder puzzles and lands
# somewhere different every time, so the seeker has to search the whole picture.
SHAPE_SIZE = {"easy": 0.34, "medium": 0.27, "hard": 0.21}    # fraction of the image side
SHAPE_ROTATION = 15
# detailed drawings (many strokes) lose their thin parts when small: grow them a little, up to this much
DETAIL_BONUS, DETAIL_PER_STROKE = 0.06, 0.008
LINE_WIDTH = 2.8           # outline width on the control image (x the drawing's own width)
# (control scale, stop following the shape at this fraction of denoising), one candidate each;
# smaller shapes need a firmer hold or they drown in the scene's detail
SETTINGS = {"easy": [(1.3, 0.9), (1.2, 0.9)],
            "medium": [(1.15, 0.9), (1.05, 0.85)],
            "hard": [(1.0, 0.85), (0.92, 0.8)]}
# extra round for a difficulty none of whose candidates show the shape
EXTRA_SETTINGS = [(1.5, 0.95), (1.4, 0.95)]
# decoys: faint blobs elsewhere in the picture, so the scene has other "things" besides the hidden one
DECOYS = (3, 5)
# grey levels on the #808080 control image: darker = the scene is pushed harder to form that region
INSIDE_TONE, DECOY_TONE, DECOY_LINE = 104, 112, "#464646"
IP_SCALE = 0.12            # a hint of A's style; higher copies A's drawing in as a separate object
STEPS = 22

# selection: shape must be there but made of the scene
# decoys make the drawing one "object" among similar ones, which raises pasted a bit by design
MIN_PRESENCE, MAX_PASTED = 0.27, 0.7
TARGET_PRESENCE = {"easy": 0.44, "medium": 0.35, "hard": 0.29}

# ---- art style: the whole picture follows the style picked on the page (scene["art"], see local_bridge) ----
# "none" = looks like A drew the whole thing; the others are the page's own style descriptions
STYLE_NONE = ("simple hand-drawn doodle illustration, colored pencil and marker lines on white paper, "
              "flat light colors, cute, clean outlines")
# Stable Diffusion wording per page style. The page's own descriptions also name things to draw
# ("waves, clouds and mountains", "a smiling sun"), which would replace the scene, so only the look is kept.
STYLE_SD = {
    "none": STYLE_NONE,
    "impression": "impressionist painting in the manner of Monet, soft broken brushstrokes, pastel light",
    "vangogh": "Van Gogh post-impressionist painting, swirling expressive brushstrokes, bold blues and yellows",
    "cubism": "cubist painting in the manner of Picasso, fragmented angular planes, muted ochres and blues",
    "ukiyoe": "Japanese ukiyo-e woodblock print style, flat color areas, bold outlines, Prussian blue and vermilion",
    "ink": "Chinese ink wash painting, monochrome black and grey ink on rice paper",
    "crayon": "simple child's crayon drawing, hand-drawn with wax crayons, a few big clear shapes, bright colors, uncluttered",
    "pop": "pop art comic book style, bright flat colors, thick black outlines, halftone dots",
    "custom": None,                                  # the player's own words
}
STYLE_TAIL = ", full scene"
# answer, painted things and scene all colored in, or (ink) none of them: one uncolored thing stands out
MONO = {"ink"}
COLORED = ", everything colored in"
UNCOLORED = "uncolored, black and white, monochrome, line art only, colorless"
STYLE_DETAIL = {"crayon": "", "ink": ""}   # styles that turn messy when asked for detail; others get ", detailed"
# the MLLM sometimes writes camera words that drag the picture towards a photo: drop them
PHOTO_WORDS = re.compile(r"\b(photo\w*|realistic|photorealistic|macro|cinematic|8k|4k|hdr|dslr|bokeh|"
                         r"depth of field|lens|close-up shot|shot)\b", re.I)

# ---- object mode (scene has "object_en"), following the page's own difficulty design:            ----
# ----   easy    "object"     A's drawing as a real object where it belongs, among different things  ----
# ----   medium  "camouflage" same, but colours taken from its surroundings, look-alike neighbours,   ----
# ----                        and one neighbour covering a small part of it                         ----
# ----   hard    "camouflage" smaller still, more neighbours (look-alikes first), one covering it     ----
# ----   (letting the scene itself form the outline turned abstract / unreadable once a style is set) ----
# ---- The picture holds exactly one of the answer, and the three answers sit in different areas.  ----
MODES = {"easy": "object", "medium": "camouflage", "hard": "camouflage"}
OBJ_SIZE = {"easy": 0.2, "medium": 0.17, "hard": 0.15}    # fraction of the image side
OBJ_ROTATION = 12
OBJ_CANDIDATES = 3          # per difficulty, each at its own spot; the MLLM's check picks (else A's outline)
# the MLLM says how big the answer naturally is at each spot (perspective); harder pictures use a bit less,
# kept within OBJ_SIZE_RANGE
OBJ_SCALE = {"easy": 1.0, "medium": 0.85, "hard": 0.75}
OBJ_SIZE_RANGE = (0.1, 0.26)
CROP_ANSWER = 200           # the answer's crop keeps more scene than other things: less zoom, blends in better
# (control scale, stop following the outline at this fraction): firm enough that A's shape survives
OBJ_CONTROL = {"easy": (1.1, 0.8), "medium": (1.05, 0.8), "hard": (1.05, 0.8)}
OBJ_RETRY = (1.3, 0.9)      # extra round when no candidate shows the object
OBJ_EXTRA = 3               # with the MLLM: draw up to this many more until one passes its check
CAMO = ", colored like the things around it"   # muted / low contrast made it the one uncolored thing
# other things in the scene: more of them = harder to tell which one is A's drawing
# things named in the scene prompt: the same few for every difficulty. Longer lists (7, 10) turned the
# medium / hard backdrops into chaos; difficulty now comes from PAINTED, size and the cover instead.
COMPANIONS = {"easy": 4, "medium": 4, "hard": 4}
# (they are named in the picture's prompt, so they are drawn together with the scene)
COVER_CONTROL = (0.4, 0.35)  # the covering neighbour: loose hold, just enough that a thing appears there
COVER = 0.45                # medium / hard: a neighbour this big (x answer box) sits over one corner of it
MASK_GROW = 0.15            # repaint this much (x object size) around the outline so it sits in its spot
# (a wide ring around it is re-generated slightly differently and showed as a glow; keep it thin)
# small things drown at 768 px: crop the area around each one, paint it at full resolution, paste it back
CROP_PAD = 150              # pixels of scene around it in that crop: smaller = sharper thing but looks pasted
# besides the things named in the prompt, this many are painted in one by one (look-alikes first on harder
# pictures), at about the answer's size, so the picture really has other "things" the answer hides among
PAINTED = {"easy": 2, "medium": 4, "hard": 6}
PAINTED_SIZE = (0.15, 0.22)  # fraction of the image side
# a painted thing that didn't form leaves a pale smudge: its middle has far fewer lines than the scene
# around it. Below this ratio it is painted again once, then dropped (the original spot is kept).
FORMED_MIN = 0.6
OBJ_MIN_PRESENCE = 0.3

_pipe = None
_inpaint = None


def available():
    try:
        import diffusers  # noqa: F401
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _load():
    global _pipe
    if _pipe is None:
        import torch
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

        controlnet = ControlNetModel.from_pretrained(CONTROLNET[0], subfolder=CONTROLNET[1],
                                                     torch_dtype=torch.float16)
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            BASE, controlnet=controlnet, torch_dtype=torch.float16, safety_checker=None)
        pipe.load_ip_adapter(IP_ADAPTER[0], subfolder=IP_ADAPTER[1], weight_name=IP_ADAPTER[2])
        pipe.set_ip_adapter_scale(IP_SCALE)
        pipe.to("cuda")
        _pipe = pipe
    return _pipe


def _load_inpaint():
    """Same weights as _load(), as an inpainting pipeline (no extra memory or downloads)."""
    global _inpaint
    if _inpaint is None:
        from diffusers import StableDiffusionControlNetInpaintPipeline
        _inpaint = StableDiffusionControlNetInpaintPipeline(**_load().components)
    return _inpaint


def decoys(rng, box, n):
    """Closed wobbly blobs away from the hidden drawing, as stroke lists like doodle.place returns."""
    out, taken = [], [box]
    for _ in range(n * 20):
        if len(out) == n:
            break
        r = rng.uniform(0.07, 0.13) * doodle.OUT
        cx, cy = rng.uniform(r, doodle.OUT - r), rng.uniform(r, doodle.OUT - r)
        b = [cx - r, cy - r, 2 * r, 2 * r]
        if any(b[0] < t[0] + t[2] + 20 and t[0] < b[0] + b[2] + 20 and
               b[1] < t[1] + t[3] + 20 and t[1] < b[1] + b[3] + 20 for t in taken):
            continue
        k = rng.randint(5, 9)
        radii = [r * rng.uniform(0.7, 1.15) for _ in range(k)]
        pts = []
        for i in range(k * 6 + 1):               # smooth closed curve through the random radii
            t = i / (k * 6) * 2 * np.pi
            j = t / (2 * np.pi) * k
            a, f = int(j) % k, j - int(j)
            rr = radii[a] * (1 - f) + radii[(a + 1) % k] * f
            pts.append([cx + rr * np.cos(t), cy + rr * np.sin(t)])
        out.append([{"points": pts, "width": 5.0, "color": "#000000"}])
        taken.append(b)
    return out


def control_image(placed, extra=()):
    """Dark outline plus a slightly darker interior on mid-grey: gives the scene both edges and a region.
    extra: decoy shapes, drawn fainter so they become ordinary scene objects, not rival answers."""
    base = np.array(Image.new("RGB", (doodle.OUT, doodle.OUT), "#808080"))
    for d in extra:
        base[hide_score._inside(d)] = (DECOY_TONE,) * 3
    base[hide_score._inside(placed)] = (INSIDE_TONE,) * 3
    big = Image.fromarray(base).resize((doodle.OUT * doodle.SS,) * 2)
    draw = ImageDraw.Draw(big)
    for d in extra:
        doodle.draw_strokes(draw, d, color=DECOY_LINE, width_mul=1.4)
    doodle.draw_strokes(draw, placed, color="#000000", width_mul=LINE_WIDTH)
    return doodle.finish(big)


def _cost(c, diff):
    s = c["score"]
    bad = max(0, MIN_PRESENCE - s["presence"]) * 10 + max(0, s["pasted"] - MAX_PASTED) * 2
    return abs(s["presence"] - TARGET_PRESENCE[diff]) + bad


def _good(c):
    return c["score"]["presence"] >= MIN_PRESENCE and c["score"]["pasted"] <= MAX_PASTED


def generate_all(strokes, seed, scene, on_ready=None):
    """All three difficulties at once. Every candidate gets its own size (by difficulty),
    position, angle and decoys; each difficulty keeps its best-scoring candidate.
    on_ready(difficulty, (image, box, meta)) is called as soon as a difficulty is final, so the page
    can show it before the others are done.

    Returns ({difficulty: (image, box, meta)}, [spare (image, box, meta), ...])."""
    if scene.get("object_en"):
        return generate_objects(strokes, seed, scene, on_ready)
    import torch
    import ai

    rng = doodle.rng_for(seed)
    style_ref = doodle.render_plain(strokes)
    pipe = _load()
    bonus = min(DETAIL_BONUS, DETAIL_PER_STROKE * max(0, len(strokes) - 3))

    def one(diff, scale, end, k):
        placed, box = doodle.place(strokes, diff, rng, size=SHAPE_SIZE[diff] + bonus, rotation=SHAPE_ROTATION)
        control = control_image(placed, decoys(rng, box, rng.randint(*DECOYS)))
        img = pipe(prompt=scene_prompt(scene) + BUSY, negative_prompt=NEGATIVE, image=control,
                   ip_adapter_image=style_ref, controlnet_conditioning_scale=scale,
                   control_guidance_end=end, num_inference_steps=STEPS, guidance_scale=7.0,
                   width=doodle.OUT, height=doodle.OUT,
                   generator=torch.Generator("cuda").manual_seed(seed + k)).images[0]
        return {"image": img, "placed": placed, "box": box, "diff": diff,
                "score": hide_score.score(img, placed, box, control)}

    def result(c):
        return (c["image"], c["box"], {"engine": "diffusion", "mode": "shape", "scene_zh": scene["scene_zh"],
                                       "score": c["score"], "weak": not _good(c), "placed": c["placed"]})

    # with the MLLM review on, a spare candidate may still replace a pick afterwards: only report early
    # when that can't happen
    early = on_ready if not (ai.enabled() and ai.review_on()) else None
    pools, k = {}, 0
    for diff in doodle.DIFFICULTIES:
        pools[diff] = []
        for scale, end in SETTINGS[diff]:
            pools[diff].append(one(diff, scale, end, k))
            k += 1
        if not any(_good(c) for c in pools[diff]):   # shape didn't come out: hold it more firmly
            for scale, end in EXTRA_SETTINGS:
                pools[diff].append(one(diff, scale, end, k))
                k += 1
        if early:
            early(diff, result(min(pools[diff], key=lambda c: _cost(c, diff))))

    chosen = {d: min(pools[d], key=lambda c: _cost(c, d)) for d in doodle.DIFFICULTIES}
    out = {d: result(c) for d, c in chosen.items()}
    # the rest of the pool, best-looking first: the MLLM self-check may swap one of these in
    used = {id(c) for c in chosen.values()}
    spare = sorted((c for p in pools.values() for c in p if id(c) not in used and _good(c)),
                   key=lambda c: -c["score"]["presence"])
    return out, [result(c) for c in spare]


def object_mask(placed, grow):
    """The drawing's silhouette, grown by `grow` pixels and feathered: the area that gets repainted."""
    from PIL import ImageFilter
    m = Image.fromarray((hide_score._inside(placed) * 255).astype(np.uint8))
    m = Image.composite(Image.new("L", m.size, 255), m, _outline_mask(placed))
    k = max(3, int(grow) | 1)
    return m.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.GaussianBlur(k / 6))


def match_ring(out, img, mask):
    """Pull the repainted area's colors toward the original where the two meet, so no glow ring shows.

    The feathered edge of the mask is plain scene in both pictures: match the new picture's per-channel
    mean / spread there to the original's, fully at the edge and half-way inside the repainted thing."""
    m = np.asarray(mask, np.float32) / 255
    ring = (m > 0.03) & (m < 0.97)
    if ring.sum() < 50:
        return out
    a, b = np.asarray(out, np.float32), np.asarray(img, np.float32)
    mo, so = a[ring].mean(0), a[ring].std(0) + 1
    mi, si = b[ring].mean(0), b[ring].std(0) + 1
    fixed = np.clip((a - mo) * np.clip(si / so, 0.7, 1.4) + mi, 0, 255)
    w = (1 - 0.5 * (m >= 0.97))[..., None]
    return Image.fromarray((a + (fixed - a) * w).astype(np.uint8))


def formed(img, box):
    """Line detail in the middle of box, relative to the scene ring around it (about 1 = as busy)."""
    import cv2
    g = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]
    r = np.hypot((xx - cx) / (w / 2), (yy - cy) / (h / 2))
    inner, ring = mag[r < 0.6], mag[(r > 1.1) & (r < 1.6)]
    if not len(inner) or not len(ring):
        return 1.0
    return float(inner.mean() / (ring.mean() + 1e-3))


def _outline_mask(placed):
    big = Image.new("L", (doodle.OUT * doodle.SS,) * 2, 0)
    doodle.draw_strokes(ImageDraw.Draw(big), placed, color=255, width_mul=LINE_WIDTH)
    return big.resize((doodle.OUT, doodle.OUT))


def calibrate_png(img):
    import io
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _overlaps(b, boxes, gap=12):
    return any(b[0] < t[0] + t[2] + gap and t[0] < b[0] + b[2] + gap and
               b[1] < t[1] + t[3] + gap and t[1] < b[1] + b[3] + gap for t in boxes)


def _blob_mask(box):
    """Feathered ellipse filling box: where a companion gets painted."""
    from PIL import ImageFilter
    m = Image.new("L", (doodle.OUT, doodle.OUT), 0)
    x, y, w, h = box
    ImageDraw.Draw(m).ellipse([x, y, x + w, y + h], fill=255)
    return m.filter(ImageFilter.GaussianBlur(max(2, w / 12)))


def style_text(scene):
    art = scene.get("art") or {}
    sd = STYLE_SD.get(art.get("id") or "none")
    if sd is None:                                   # custom style: the player's own words
        sd = art.get("prompt") or STYLE_NONE
    return ", " + sd


def scene_prompt(scene, things=()):
    """The scene's content (from the MLLM / KNOWN table) with the given things in it, in the chosen
    art style, never photographic and never mentioning the answer's own kind."""
    text = PHOTO_WORDS.sub("", scene["prompt_en"])
    kind = scene.get("object_en", "").split(" ", 1)[-1]
    if kind:
        text = re.sub(rf"[\w-]*\b{re.escape(kind)}\w*\b[\w-]*", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", re.sub(r"(,\s*)+", ", ", text)).strip(" ,")
    if things:
        text += ", with " + ", ".join(re.sub(r"^(a|an|the) ", "", t) for t in things)   # short: every token counts
    # style first: the text encoder only reads ~77 tokens, and a long list of things would cut it off
    detail = STYLE_DETAIL.get((scene.get("art") or {}).get("id"), ", detailed")
    color = "" if _mono(scene) else COLORED
    return style_text(scene)[2:] + ", " + text + detail + color + STYLE_TAIL


def _mono(scene):
    return (scene.get("art") or {}).get("id") in MONO


def _cells(rng, n):
    """n different cells of a 3x3 grid, the centre only rarely (like the page's pickHideSpots)."""
    cells = [(i, j) for j in range(3) for i in range(3)]
    keys = {c: rng.random() ** (4 if c == (1, 1) else 1) for c in cells}
    return sorted(cells, key=lambda c: -keys[c])[:n]


def _cell_of(x, y):
    return min(2, int(x * 3)), min(2, int(y * 3))


def _square(cx, cy, side):
    m = 8
    return [min(max(cx - side / 2, m), doodle.OUT - side - m), min(max(cy - side / 2, m), doodle.OUT - side - m),
            side, side]


def _blob(b):
    return [{"points": [[b[0] + b[2] / 2 * (1 + 0.8 * np.cos(t)), b[1] + b[3] / 2 * (1 + 0.8 * np.sin(t))]
                        for t in np.linspace(0, 2 * np.pi, 40)], "width": 4.0, "color": "#000000"}]


def generate_objects(strokes, seed, scene, on_ready=None):
    """Object mode: one picture per difficulty, hidden the way MODES says, in the chosen art style.
    The other things are named in each picture's prompt so they are drawn with the scene; the MLLM
    (when available) looks at the picture and says where the answer would naturally be.
    Same return format as generate_all (no spares: each picture is built around its own answer)."""
    import torch
    import ai

    rng = doodle.rng_for(seed)
    style_ref = doodle.render_plain(strokes)
    pipe, inpaint = _load(), _load_inpaint()
    gen = lambda k: torch.Generator("cuda").manual_seed(seed + k)   # noqa: E731
    grey = Image.new("RGB", (doodle.OUT, doodle.OUT), "#808080")
    kind = scene["object_en"].split(" ", 1)[-1]                      # "a fish" -> "fish": keep it out of the scene
    uncolored = "" if _mono(scene) else ", " + UNCOLORED
    no_answer = f"{NEGATIVE}, {kind}, {kind}s, photo, photorealistic{uncolored}"
    where = scene.get("place_en", "")
    bonus = min(DETAIL_BONUS, DETAIL_PER_STROKE * max(0, len(strokes) - 3))
    names = list(scene.get("companions_en") or [])
    look = list(scene.get("lookalikes_en") or [])
    rng.shuffle(names)
    rng.shuffle(look)
    counter = [100]

    def next_k():
        counter[0] += 1
        return counter[0]

    def things_for(diff):
        """Which other things this picture names: plain neighbours, harder ones lean on look-alikes."""
        n = COMPANIONS[diff]
        if diff == "easy":
            pool = names or look
        else:
            pool = look[:n // 2] + names
        return [pool[i % len(pool)] for i in range(n)] if pool else []

    def paint(img, text, mask, control, scale, end, negative, crop=CROP_PAD):
        out = inpaint(prompt=text, negative_prompt=negative, image=img, mask_image=mask, padding_mask_crop=crop,
                      control_image=control, ip_adapter_image=style_ref, strength=1.0,
                      controlnet_conditioning_scale=scale, control_guidance_end=end,
                      num_inference_steps=STEPS + 6, guidance_scale=7.5,
                      width=doodle.OUT, height=doodle.OUT, generator=gen(next_k())).images[0]
        # keep only the repainted area: otherwise every pass through the VAE degrades the whole picture
        return Image.composite(match_ring(out, img, mask), img, mask)

    def cover(img, box, name):
        """One neighbour over a corner of the answer, as the page's medium / hard pictures do."""
        side = COVER * max(box[2], box[3])
        cx = box[0] + (box[2] if rng.random() < 0.5 else 0)
        cy = box[1] + (box[3] if rng.random() < 0.5 else 0)
        b = _square(cx, cy, side)
        return paint_thing(img, f"{style_text(scene)[2:]}, {name}, one {name.split(' ', 1)[-1]}", b,
                           control_image(_blob(b)), *COVER_CONTROL, name)

    def paint_thing(img, text, b, control, scale, end, name):
        """Paint a thing in box b; if only a smudge came out, try once more, then leave the spot as it was."""
        for attempt in range(2):
            out = paint(img, text, _blob_mask(b), control, scale, end, no_answer)
            f = formed(out, b)
            if f >= FORMED_MIN:
                return out
            print(f"[hider] smudge ({f:.2f}) for {name!r}, "
                  + ("retrying" if attempt == 0 else "dropped"))
        return img

    def backdrop(diff):
        return pipe(prompt=scene_prompt(scene, things_for(diff)), negative_prompt=no_answer, image=grey,
                    ip_adapter_image=style_ref, controlnet_conditioning_scale=0.0, num_inference_steps=STEPS,
                    guidance_scale=7.0, width=doodle.OUT, height=doodle.OUT, generator=gen(next_k())).images[0]

    def painted_for(diff):
        n = PAINTED[diff]
        pool = (names + look) if diff == "easy" else (look + names)
        return [pool[i % len(pool)] for i in range(n)] if pool else []

    def spots(img, things):
        sp = ai.locate_spots(calibrate_png(img), scene["object_en"], things, OBJ_CANDIDATES * 3) or {}
        return ([(s["x"], s["y"], s.get("size")) for s in sp.get("answer_spots", [])],
                [(s["x"], s["y"]) for s in sp.get("companion_spots", [])])

    def add_things(img, things, at):
        """Paint each thing at the MLLM's spot for it (else a free random one), at full resolution."""
        x0, y0, x1, y1 = scene.get("region") or (0, 0, 1, 1)
        boxes = []
        for i, name in enumerate(things):
            for tries in range(40):
                fx, fy = at[i] if tries == 0 and i < len(at) else (rng.uniform(x0, x1), rng.uniform(y0, y1))
                b = _square(fx * doodle.OUT, fy * doodle.OUT, rng.uniform(*PAINTED_SIZE) * doodle.OUT)
                if not _overlaps(b, boxes):
                    break
            else:
                continue
            new = paint_thing(img, f"{style_text(scene)[2:]}, {name}, one whole clearly drawn "
                                   f"{re.sub(r'^(a|an|the) ', '', name)}, "
                                   f"{scene_prompt(scene)}", b, grey, 0.0, 1.0, name)
            if new is not img:
                img = new
                boxes.append(b)
        return img, boxes

    # 1. easy and medium scenes (their own neighbours named in the prompt); the MLLM says where the answer fits
    # 1+2. one difficulty at a time (so each picture can be shown as soon as it is done): its own scene,
    # extra things, then a cell for its answer that the other pictures don't use; MLLM spots decide which
    base, found, things_at, by_cell, cell = {}, {}, {}, {}, {}

    def prepare(d):
        base[d] = backdrop(d)
        extra = painted_for(d)
        found[d], at = spots(base[d], extra)
        base[d], things_at[d] = add_things(base[d], extra, at)
        for x, y, size in found[d]:
            by_cell.setdefault(_cell_of(x, y), {}).setdefault(d, []).append((x, y, size))
        own = sorted((c for c in by_cell if d in by_cell[c] and c not in cell.values()),
                     key=lambda c: (c == (1, 1), -len(by_cell[c][d]), rng.random()))
        cell[d] = own[0] if own else next(c for c in _cells(rng, 9) if c not in cell.values())
        print(f"[hider] {d}: MLLM answer spots {len(found[d])}; cell {cell[d]}")

    def answer_center(diff, first):
        """Centre (pixels) and size (fraction) for the answer: an MLLM spot in its cell if any is left."""
        own = by_cell.get(cell[diff], {}).get(diff) if first else None
        size = None
        if own:
            x, y, size = own.pop(0)
        else:
            i, j = cell[diff]
            x, y = (i + rng.uniform(0.15, 0.85)) / 3, (j + rng.uniform(0.15, 0.85)) / 3
        size = (min(max(size * OBJ_SCALE[diff], OBJ_SIZE_RANGE[0]), OBJ_SIZE_RANGE[1])
                if size else OBJ_SIZE[diff])
        return (x * doodle.OUT, y * doodle.OUT), size

    def obj_candidate(diff, n, hold=None):
        for tries in range(20):                      # its spot, but not on top of a painted thing
            center, size = answer_center(diff, tries == 0)
            placed, box = doodle.place(strokes, diff, rng, size=size + bonus, rotation=OBJ_ROTATION,
                                       center=center)
            if not _overlaps(box, things_at[diff], gap=0):
                break
        control = control_image(placed)
        scale, end = hold or OBJ_CONTROL[diff]
        text = (f"{style_text(scene)[2:]}, {scene['object_en']} {where}"
                f"{CAMO if MODES[diff] == 'camouflage' else ''}, drawn with the same lines and coloring as "
                f"everything else, {scene_prompt(scene)}")
        out = paint(base[diff], text, object_mask(placed, MASK_GROW * max(box[2], box[3])),
                    control, scale, end, NEGATIVE + ", photo, photorealistic, glow, halo, shadow patch" + uncolored,
                    crop=CROP_ANSWER)
        c = {"image": out, "placed": placed, "box": box, "score": hide_score.score(out, placed, box, control)}
        c["check"] = check(out, box)
        return c

    def check(img, box):
        x, y, w, h = box
        side = int(max(w, h) * 1.8)
        cx, cy = x + w // 2, y + h // 2
        l, t = max(0, min(doodle.OUT - side, cx - side // 2)), max(0, min(doodle.OUT - side, cy - side // 2))
        crop = img.crop((l, t, l + side, t + side)).resize((384, 384))
        r = ai.check_answer(calibrate_png(img), calibrate_png(crop), scene["object_en"])
        if r:
            print(f"[hider] check: seen={r['recognizable']} size={r['size_fits']} blends={r['blends']} {r['note']}")
        return r

    def passed(c):                                   # the MLLM looked: seen whole, sensible size
        return bool(c.get("check")) and c["check"]["recognizable"] and c["check"]["size_fits"]

    def obj_ok(c):
        if c.get("check"):
            return passed(c)
        return c["score"]["presence"] >= OBJ_MIN_PRESENCE          # no MLLM answer: A's outline score

    def rank(c):                                     # a candidate the MLLM passed beats one it never saw
        blends = c["check"]["blends"] if c.get("check") else 0
        return passed(c), obj_ok(c), blends, c["score"]["presence"]

    def result(d, c):
        return (c["image"], c["box"], {"engine": "diffusion", "mode": MODES[d], "scene_zh": scene["scene_zh"],
                                       "object_en": scene["object_en"], "score": c["score"],
                                       "weak": c["weak"], "verified": c["verified"], "placed": c["placed"]})

    checking = ai.enabled() and ai.review_on()       # review off: skip the MLLM look at each candidate
    chosen = {}
    for diff in doodle.DIFFICULTIES:
        prepare(diff)
        pool = [obj_candidate(diff, n) for n in range(OBJ_CANDIDATES)]
        if checking and not any(passed(c) for c in pool):
            for c in pool:                           # the MLLM was busy (503) for some: ask once more
                if not c.get("check"):
                    c["check"] = check(c["image"], c["box"])
            extra = 0
            while checking and ai.enabled() and not any(passed(c) for c in pool) and extra < OBJ_EXTRA:
                pool.append(obj_candidate(diff, len(pool), OBJ_RETRY if extra % 2 else None))
                extra += 1
        elif not any(obj_ok(c) for c in pool):                       # object didn't come out: hold harder
            pool.append(obj_candidate(diff, len(pool), OBJ_RETRY))
        c = max(pool, key=rank)
        c["weak"] = not obj_ok(c)
        c["verified"] = passed(c)
        if diff in ("medium", "hard"):               # a neighbour over one corner, like the page's pictures
            c["image"] = cover(c["image"], c["box"], (look or names or ["a leaf"])[0 if diff == "medium" else -1])
        chosen[diff] = c
        if on_ready:
            on_ready(diff, result(diff, c))

    return {d: result(d, chosen[d]) for d in doodle.DIFFICULTIES}, []

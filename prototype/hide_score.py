"""How well is the drawing hidden in a generated image?

presence:  correlation, inside the drawing's box, between the image's local light/dark
           pattern and the control image (≈0 = shape absent; higher = shape is there)
pasted:    tonal/colour difference between the inside of the shape and the ring
           around it, relative to the scene's own variation (high = separate object
           sitting on the scene; low = made of the scene)
"""
import cv2
import numpy as np

import doodle


def _mask(placed, width_mul):
    img, draw = doodle.new_canvas("#000000")
    doodle.draw_strokes(draw, placed, color="#ffffff", width_mul=width_mul)
    return np.array(doodle.finish(img).convert("L")) > 127


def _inside(placed):
    """Pixels enclosed by the drawing (flood-fill the outside, the rest is inside)."""
    lines = (_mask(placed, 2.0) * 255).astype(np.uint8)
    flood = lines.copy()
    h, w = flood.shape
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 128)
    return flood != 128


def _band(gray):
    """Mid-frequency light/dark structure: ignores fine texture and overall shading."""
    return cv2.GaussianBlur(gray, (0, 0), 4) - cv2.GaussianBlur(gray, (0, 0), 24)


def score(image, placed, box, control):
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)
    ctrl = cv2.cvtColor(np.array(control.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)

    x, y, w, h = box
    sl = (slice(max(0, y), y + h), slice(max(0, x), x + w))
    a, b = _band(gray)[sl].ravel(), _band(ctrl)[sl].ravel()
    presence = float(np.corrcoef(a, b)[0, 1])

    rgb = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    inside = _inside(placed)
    ring = cv2.dilate(inside.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool) & ~inside
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    diff = np.linalg.norm(lab[inside].mean(0) - lab[ring].mean(0))
    spread = lab[inside | ring].std(0).mean() + 1e-6
    return {"presence": round(presence, 3), "pasted": round(float(diff / spread), 3)}

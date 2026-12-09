"""Self-check: the MLLM plays the puzzle without the answer, and we compare with the target difficulty.

  easy    the seeker's first guess is right (right thing, right place)
  medium  it finds it, but not at first glance (2nd/3rd candidate, or 1st with low confidence)
  hard    its first guess is wrong

verdict is "ok", "too_easy", "too_hard", or "unchecked" (no MLLM available).
"""
import io

import ai

SURE = 0.7          # a first-candidate hit at or above this confidence counts as "found at first glance"


def png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def _hits_box(c, box, size):
    """The candidate's box centre lies in the true box (grown by 15% each side), or they overlap enough."""
    x, y, w, h = box
    cx, cy = (c["x"] + c["w"] / 2) * size, (c["y"] + c["h"] / 2) * size
    gx, gy = 0.15 * w, 0.15 * h
    if x - gx <= cx <= x + w + gx and y - gy <= cy <= y + h + gy:
        return True
    ax0, ay0, ax1, ay1 = c["x"] * size, c["y"] * size, (c["x"] + c["w"]) * size, (c["y"] + c["h"]) * size
    ix = max(0, min(ax1, x + w) - max(ax0, x))
    iy = max(0, min(ay1, y + h) - max(ay0, y))
    inter = ix * iy
    union = (ax1 - ax0) * (ay1 - ay0) + w * h - inter
    return union > 0 and inter / union > 0.1


def verdict_for(difficulty, rank, confidence):
    if difficulty == "easy":
        return "ok" if rank == 1 else "too_hard"
    if difficulty == "hard":
        return "too_easy" if rank == 1 else "ok"
    if rank is None:
        return "too_hard"
    if rank == 1 and confidence >= SURE:
        return "too_easy"
    return "ok"


def check(image, label, box, difficulty, size=768):
    """Run the blind seeker on `image`. Returns a summary dict (always; verdict 'unchecked' offline)."""
    found = ai.seek(png_bytes(image))
    if not found or not found.get("candidates"):
        return {"verdict": "unchecked", "rank": None, "confidence": 0, "first_guess": None}
    cands = found["candidates"]
    same = ai.match_many(label, [c["what"] for c in cands])
    rank = next((i + 1 for i, c in enumerate(cands) if same[i] and _hits_box(c, box, size)), None)
    conf = float(cands[rank - 1]["confidence"]) if rank else 0.0
    return {"verdict": verdict_for(difficulty, rank, conf), "rank": rank, "confidence": round(conf, 2),
            "first_guess": cands[0]["what"],
            "candidates": [{**c, "match": bool(s)} for c, s in zip(cands, same)]}


def describe(result):
    """One line for the UI and for feeding back into the planner."""
    if result["verdict"] == "unchecked":
        return "未試找（離線模式）"
    if result["rank"] == 1:
        seen = f"MLLM 第一眼就找到（把握 {result['confidence']:.0%}）"
    elif result["rank"]:
        seen = f"MLLM 第 {result['rank']} 個猜測才找到"
    else:
        seen = f"MLLM 沒找到（它猜是「{result['first_guess']}」）"
    tail = {"ok": "符合目標難度", "too_easy": "太簡單", "too_hard": "太難"}[result["verdict"]]
    return f"{seen}，{tail}"

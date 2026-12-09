"""藏畫猜謎 prototype server.

  python app.py            then open http://127.0.0.1:5000

Env:
  ANTHROPIC_API_KEY   enables the MLLM: recognition, hiding plan, blind self-check and the turtle-soup host
  HIDER=lite|diffusion|auto   (default auto: diffusion when torch+CUDA+diffusers exist)
"""
import io
import json
import os
import random
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
# keep downloaded models inside the project, so deleting the folder removes them too
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf-cache"))

from flask import Flask, abort, jsonify, request, send_from_directory
from PIL import Image

import ai
import calibrate
import doodle
import hider_diffusion
import hider_lite

DATA =os.path.join(ROOT, "data")
IMAGES = os.path.join(DATA, "images")
DB_FILE = os.path.join(DATA, "puzzles.json")
os.makedirs(IMAGES, exist_ok=True)

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0     # prototype: always serve the latest static files
lock = threading.Lock()
drafts = {}          # draft_id -> {"strokes", "label", "candidates": {difficulty: {"image", "box", "meta"}}}
plays = {}           # (puzzle_id, player) -> {"questions": [...], "solved": bool}


def load_db():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


puzzles = load_db()   # puzzle_id -> {"label", "box", "difficulty", "limit", "image", "scene_zh"}


def save_db():
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(puzzles, f, ensure_ascii=False, indent=1)


def engine(requested=None):
    choice = requested or os.environ.get("HIDER", "auto")
    if choice == "lite":
        return hider_lite
    if choice == "diffusion" or (choice == "auto" and hider_diffusion.available()):
        return hider_diffusion
    return hider_lite


def valid_scenery(body):
    """Sketch-RNN doodles from the browser: up to 40 sketches of up to 30 strokes each."""
    out = []
    for sketch in (body.get("scenery") or [])[:40]:
        strokes = [[[float(p[0]), float(p[1])] for p in st[:400]]
                   for st in (sketch or [])[:30] if isinstance(st, list) and len(st) > 1]
        if strokes:
            out.append(strokes)
    return out


def valid_strokes(body):
    strokes = body.get("strokes") or []
    strokes = [s for s in strokes if isinstance(s, dict) and len(s.get("points", [])) >= 2]
    if not strokes:
        abort(400, "畫布是空的")
    return strokes


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/images/<name>")
def image(name):
    return send_from_directory(IMAGES, name)


@app.get("/api/status")
def status():
    return jsonify(ai=ai.enabled(), engine=engine().__name__.replace("hider_", ""),
                   diffusion=hider_diffusion.available())


@app.post("/api/recognize")
def recognize():
    strokes = valid_strokes(request.get_json())
    buf = io.BytesIO()
    doodle.render_plain(strokes).save(buf, "PNG")
    result = ai.recognize(buf.getvalue())
    if not result:
        return jsonify(ai=False, label="", alternatives=[])
    return jsonify(ai=True, **result)


MAX_ROUNDS = 3          # plan → generate → MLLM seeks → re-plan, at most this many times per difficulty
SPARE_CHECKS = 5        # diffusion: how many spare candidates the seeker may try when a pick misses


def hide_lite(strokes, diff, seed, scenery, label, shape, doodle_png):
    """CPU engine with the MLLM loop: build scene → MLLM plans the spot → hide → MLLM seeks blind.
    If the seeker says it's too easy / too hard, make the scene busier / sparser and re-plan."""
    clutter_mul = size_mul = 1.0
    feedback = None
    rounds = []
    for r in range(MAX_ROUNDS):
        scene = hider_lite.build_scene(strokes, diff, seed + 7919 * r, scenery, clutter_mul)
        plan = ai.plan_hiding(doodle_png, calibrate.png_bytes(hider_lite.render_scene(scene)),
                              label, shape, diff, hider_lite.size_range(diff), feedback)
        img, box, meta = hider_lite.compose(strokes, scene, plan, size_mul)
        check = calibrate.check(img, label, box, diff)
        print(f"[calibrate] {diff} round {r + 1}: {calibrate.describe(check)}")
        rounds.append((img, box, meta, plan, check))
        if check["verdict"] in ("ok", "unchecked"):
            break
        harder = check["verdict"] == "too_easy"
        clutter_mul *= 1.3 if harder else 0.75
        size_mul *= 0.85 if harder else 1.15
        feedback = calibrate.describe(check) + (
            "。請藏到線條更密集、更不顯眼的地方，可以轉更多角度。" if harder
            else "。請藏到比較空、比較顯眼的地方，角度轉少一點。")
    img, box, meta, plan, check = next((x for x in rounds if x[4]["verdict"] == "ok"), rounds[-1])
    meta.update(plan=plan, check=check, rounds=len(rounds))
    return img, box, meta


def calibrate_pool(results, spare, label):
    """Diffusion engine: seek in the three picks; swap in a spare candidate where the verdict misses."""
    with ThreadPoolExecutor(3) as ex:
        futures = {d: ex.submit(calibrate.check, results[d][0], label, results[d][1], d) for d in results}
        for d, f in futures.items():
            results[d][2].update(check=f.result(), rounds=1)
    budget = SPARE_CHECKS
    for d in doodle.DIFFICULTIES:
        if results[d][2]["check"]["verdict"] in ("ok", "unchecked"):
            continue
        for i, cand in enumerate(spare):
            if budget == 0:
                return
            budget -= 1
            check = calibrate.check(cand[0], label, cand[1], d)
            if check["verdict"] == "ok":
                cand[2].update(check=check, rounds=1)
                results[d] = spare.pop(i)
                break


@app.post("/api/generate")
def generate():
    body = request.get_json()
    strokes = valid_strokes(body)
    label = (body.get("label") or "").strip()
    if not label:
        abort(400, "請先確認謎底")
    shape = (body.get("shape") or "").strip()[:100]
    hider = engine(body.get("engine"))
    scenery = valid_scenery(body)
    draft_id = body.get("draft_id") or secrets.token_hex(6)
    base_seed = random.randrange(1 << 30)
    doodle_png = calibrate.png_bytes(doodle.render_plain(strokes))
    scene_reason = ""
    if hider is hider_diffusion:       # picks the three difficulties from one scored candidate pool
        scene = ai.suggest_scene(label, shape, doodle_png)
        scene_reason = scene.get("reason", "")
        results, spare = hider.generate_all(strokes, base_seed, scene)
        calibrate_pool(results, spare, label)
    else:                              # the three difficulties are independent: run them side by side
        with ThreadPoolExecutor(3) as ex:
            futures = {d: ex.submit(hide_lite, strokes, d, base_seed + i, scenery, label, shape, doodle_png)
                       for i, d in enumerate(doodle.DIFFICULTIES)}
            results = {d: f.result() for d, f in futures.items()}
    candidates = {}
    for diff in doodle.DIFFICULTIES:
        img, box, meta = results[diff]
        name = f"{draft_id}-{diff}-{base_seed}.png"
        img.save(os.path.join(IMAGES, name))
        candidates[diff] = {"image": name, "box": box, "meta": meta}
    with lock:
        drafts[draft_id] = {"strokes": strokes, "label": label, "candidates": candidates}

    def card(d, c):
        m = c["meta"]
        check = m.get("check") or {"verdict": "unchecked"}
        plan = m.get("plan") or {}
        return {"difficulty": d, "url": f"/images/{c['image']}", "limit": doodle.QUESTION_LIMIT[d],
                "weak": m.get("weak", False), "verdict": check["verdict"],
                "check": calibrate.describe(check), "rounds": m.get("rounds", 1),
                "plan_reason": plan.get("reason", "")}

    return jsonify(draft_id=draft_id, scene_zh=next(iter(candidates.values()))["meta"]["scene_zh"],
                   scene_reason=scene_reason, ai=ai.enabled(),
                   candidates=[card(d, c) for d, c in candidates.items()])


@app.post("/api/publish")
def publish():
    body = request.get_json()
    draft = drafts.get(body.get("draft_id"))
    diff = body.get("difficulty")
    if not draft or diff not in draft["candidates"]:
        abort(404, "找不到這張候選畫")
    c = draft["candidates"][diff]
    pid = secrets.token_hex(4)
    reveal_name = f"{pid}-reveal.png"
    doodle.reveal(Image.open(os.path.join(IMAGES, c["image"])), c["meta"]["placed"]) \
        .save(os.path.join(IMAGES, reveal_name))
    with lock:
        puzzles[pid] = {"label": draft["label"], "box": c["box"], "difficulty": diff,
                        "limit": doodle.QUESTION_LIMIT[diff], "image": c["image"],
                        "reveal_image": reveal_name, "scene_zh": c["meta"]["scene_zh"],
                        # kept for the evaluation: does the MLLM's verdict match how people do?
                        "mllm_check": c["meta"].get("check")}
        save_db()
    return jsonify(puzzle_id=pid)


def get_play(pid):
    p = puzzles.get(pid)
    if not p:
        abort(404, "找不到這個謎題")
    player = (request.get_json(silent=True) or {}).get("player") or request.args.get("player") or ""
    if not player:
        abort(400, "缺少玩家 ID")
    state = plays.setdefault((pid, player), {"questions": [], "solved": False})
    return p, state


def remaining(p, state):
    return p["limit"] - len(state["questions"])


def view(p, state):
    over = state["solved"] or remaining(p, state) <= 0
    out = {"image": f"/images/{p['image']}", "difficulty": p["difficulty"], "limit": p["limit"],
           "remaining": max(0, remaining(p, state)), "questions": state["questions"],
           "solved": state["solved"], "over": over}
    if over:                                  # the answer only leaves the server once the round ends
        out["reveal"] = {"label": p["label"], "box": p["box"], "scene_zh": p["scene_zh"],
                         "image": f"/images/{p['reveal_image']}" if p.get("reveal_image") else None}
    return out


@app.get("/api/puzzle/<pid>")
def puzzle(pid):
    p, state = get_play(pid)
    return jsonify(view(p, state))


@app.post("/api/puzzle/<pid>/ask")
def ask(pid):
    p, state = get_play(pid)
    q = (request.get_json().get("question") or "").strip()[:200]
    if not q:
        abort(400, "請輸入問題")
    if state["solved"] or remaining(p, state) <= 0:
        abort(409, "這局已經結束了")
    with open(os.path.join(IMAGES, p["image"]), "rb") as f:      # the host looks at the puzzle
        png = f.read()
    answer = ai.host_answer(p["label"], q, png, p["box"], doodle.OUT)
    state["questions"].append({"kind": "ask", "text": q, "answer": answer})
    return jsonify(view(p, state))


@app.post("/api/puzzle/<pid>/guess")
def guess(pid):
    p, state = get_play(pid)
    g = (request.get_json().get("guess") or "").strip()[:50]
    if not g:
        abort(400, "請輸入答案")
    if state["solved"] or remaining(p, state) <= 0:
        abort(409, "這局已經結束了")
    correct = ai.judge_guess(p["label"], g)
    # a wrong guess costs one question, so guessing can't be spammed
    state["questions"].append({"kind": "guess", "text": g, "answer": "答對了！" if correct else "不對"})
    state["solved"] = correct
    return jsonify(view(p, state))


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(409)
def error(e):
    return jsonify(error=e.description), e.code


if __name__ == "__main__":
    print(f"AI: {'on' if ai.enabled() else 'off (set ANTHROPIC_API_KEY)'}  |  hider: {engine().__name__}")
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)

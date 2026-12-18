"""藏畫猜謎：本地生圖橋接器

把組員的原型（Google Drive 上的 prototype 資料夾：app.py、hider_diffusion.py、hider_lite.py …）
接到 game/index.html 這個網頁遊戲。網頁畫好圖後，會把筆畫送到這裡，由本機的
Stable Diffusion 1.5 + QR Code Monster ControlNet（有 NVIDIA 顯示卡時）或筆觸拼貼（CPU）
一次生成「容易／普通／困難」三張藏畫，再回傳圖片與答案位置。

用法（Windows）：
  1. 把這個檔案和 index.html 複製到 prototype 資料夾（和 app.py 放在一起），
     index.html 放在 prototype\\game\\index.html
  2. .venv\\Scripts\\python.exe local_bridge.py
  3. 打開 http://127.0.0.1:5000/game

兩台裝置同時對戰（AB 一起出題、一起猜）：
  .venv\\Scripts\\python.exe local_bridge.py --lan
  兩台裝置（手機、平板、電腦）連同一個 Wi-Fi，打開畫面上印出的 http://<這台電腦的 IP>:5000/game，
  一台按「建立房間」，另一台輸入房號加入。

原型原本的網頁 http://127.0.0.1:5000/ 照常可以用；這個檔案只加了新的 API，沒有改原型的程式。

環境變數（可不設）：
  HIDER=lite|diffusion|auto   和原型相同，預設 auto（有 CUDA 就用擴散模型）
  ANTHROPIC_API_KEY           有設時，原型會用 Claude 辨識、規劃與自我檢查
  REVIEW=0                    網頁沒指定時，預設跳過 MLLM 審查（每張圖的檢查與盲找），出圖比較快
  PORT                        預設 5000
  GAME_DIR                    index.html 所在資料夾，預設 ./game
"""
import argparse
import base64
import io
import json
import os
import random
import secrets
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "prototype"))

import app as proto  # noqa: E402  原型的 Flask 伺服器（會設定 HF_HOME、載入各模組）
import ai  # noqa: E402
import calibrate  # noqa: E402
import doodle  # noqa: E402
import hider_diffusion  # noqa: E402
from flask import abort, jsonify, request, send_from_directory  # noqa: E402

GAME_DIR = os.environ.get("GAME_DIR", HERE)
app = proto.app
gpu_lock = proto.threading.Lock()  # 一次只跑一個擴散模型工作，避免顯示記憶體不夠


@app.after_request
def allow_browser(resp):
    """讓不同來源開啟的網頁（例如直接雙擊 index.html）也能呼叫這個 API。"""
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


@app.get("/game")
@app.get("/game/")
def game():
    if not os.path.exists(os.path.join(GAME_DIR, "index.html")):
        abort(404, f"找不到 {GAME_DIR}\\index.html，請把遊戲的 index.html 放進去")
    return send_from_directory(GAME_DIR, "index.html")


@app.get("/api/bridge")
def bridge_status():
    eng = proto.engine().__name__.replace("hider_", "")
    return jsonify(ok=True, engine=eng, diffusion=hider_diffusion.available(), ai=ai.enabled(), version=2,
                   gallery=len(gallery_ids()), jobs=True, review=REVIEW_DEFAULT)


def png_data_url(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def clean_strokes(raw):
    """網頁送來的筆畫：{"points": [[x, y], ...], "width": 寬, "color": "#rrggbb"}，座標在 512×512 畫布上。"""
    out = []
    for s in (raw or [])[:400]:
        if not isinstance(s, dict):
            continue
        pts = [[float(p[0]), float(p[1])] for p in (s.get("points") or [])[:2000]]
        if len(pts) < 2:
            continue
        color = str(s.get("color") or "#1d1f24")
        if not (len(color) == 7 and color.startswith("#")):
            color = "#1d1f24"
        out.append({"points": pts, "width": max(1.0, min(40.0, float(s.get("width") or 4))), "color": color})
    if not out:
        abort(400, "畫布是空的")
    return out


@app.post("/api/hide")
def hide():
    """一次生成三種難度。回傳圖片（data URL）、答案框與 A 的畫被放到哪裡（用來判斷 B 有沒有圈對）。"""
    body = request.get_json(force=True, silent=True) or {}
    out, req = make_puzzle(body)
    if out["engine"] == "diffusion" and GALLERY_SAVE:      # 擴散模型的成品自動收進圖庫
        try:
            out["gallery_id"] = gallery_save(req, out, checked=not (out["ai"] and not out["review"]))
        except OSError as e:
            print(f"[gallery] 存檔失敗：{e}")
    return jsonify(out)


REVIEW_DEFAULT = os.environ.get("REVIEW", "1") != "0"   # MLLM 審查（看每張圖、盲找）的預設值


def make_card(d, img, box, meta):
    check = meta.get("check") or {"verdict": "unchecked"}
    return {
        "difficulty": d,
        "image": png_data_url(img),
        "size": img.size[0],
        "box": [int(v) for v in box],
        "placed": [{"points": [[round(p[0], 1), round(p[1], 1)] for p in s["points"]],
                    "width": round(float(s.get("width", 4)), 2)} for s in meta.get("placed", [])],
        "weak": bool(meta.get("weak", False)),
        "verified": bool(meta.get("verified", False)),
        "verdict": check.get("verdict", "unchecked"),
        "scene_zh": meta.get("scene_zh", ""),
        "mode": meta.get("mode", "shape"),
    }


def make_puzzle(body, on_card=None, on_start=None):
    """網頁 /api/hide、/api/hide/start 和預先生成圖庫（make_gallery.py）共用。回傳 (回應, 整理過的請求)。

    on_card(card)：某個難度一做好就呼叫（不用等三張都好）。on_start(info)：知道謎底和引擎後呼叫。
    body["review"] = false 時跳過 MLLM 審查（每張圖的檢查與盲找），出圖比較快。"""
    t0 = time.time()
    strokes = clean_strokes(body.get("strokes"))
    review = body.get("review")
    review = REVIEW_DEFAULT if review is None else bool(review)
    ai.set_review(review)
    doodle_png = calibrate.png_bytes(doodle.render_plain(strokes))
    label = (body.get("label") or "").strip()[:30]
    if not label and ai.enabled():
        label = ((ai.recognize(doodle_png) or {}).get("label") or "").strip()
    label = label or "塗鴉"
    shape = (body.get("shape") or "").strip()[:100]
    art = body.get("art") if isinstance(body.get("art"), dict) else {}
    art = {"id": str(art.get("id") or "none")[:20], "name": str(art.get("name") or "")[:40],
           "prompt": str(art.get("prompt") or "")[:300]}
    requested = body.get("engine") if body.get("engine") in ("lite", "diffusion") else None
    hider = proto.engine(requested)
    seed = random.randrange(1 << 30)
    info = dict(engine=hider.__name__.replace("hider_", ""), label=label, ai=ai.enabled(), review=review,
                art_name=art["name"] if art["id"] != "none" and hider is hider_diffusion else "")
    if on_start:
        on_start(info)
    sent = set()

    def ready(d, res):
        if on_card and d not in sent:
            sent.add(d)
            on_card(make_card(d, *res))

    if hider is hider_diffusion:
        with gpu_lock:
            ai.set_review(review)
            scene = dict(ai.suggest_scene(label, shape, doodle_png), art=art)
            results, spare = hider.generate_all(strokes, seed, scene, on_ready=ready)
            if review:
                proto.calibrate_pool(results, spare, label)
    else:
        def lite(d, i):
            ai.set_review(review)                    # 每個執行緒各自設定
            return proto.hide_lite(strokes, d, seed + i, [], label, shape, doodle_png)
        with ThreadPoolExecutor(3) as ex:
            futures = {ex.submit(lite, d, i): d for i, d in enumerate(doodle.DIFFICULTIES)}
            results = {}
            for f in as_completed(futures):
                d = futures[f]
                results[d] = f.result()
                ready(d, results[d])

    cards = [make_card(d, *results[d]) for d in doodle.DIFFICULTIES]
    for c in cards:                                   # 審查後的最終結果（換過圖的難度也補送）
        if on_card and c["difficulty"] not in sent:
            ready(c["difficulty"], results[c["difficulty"]])
    out = dict(info, seconds=round(time.time() - t0, 1), candidates=cards)
    return out, {"strokes": strokes, "label": label, "art": art}


# ---------------------------------------------------------------- 邊做邊給：背景工作
# POST /api/hide/start 立刻回傳 job id；網頁每隔一兩秒 GET /api/hide/job/<id>，哪個難度先好就先拿到。
JOBS = {}
jobs_lock = threading.Lock()
JOB_TTL = 30 * 60


def _run_job(job, body):
    def on_start(info):
        with jobs_lock:
            job.update(info)

    def on_card(card):
        with jobs_lock:
            job["cards"].append(card)

    try:
        out, req = make_puzzle(body, on_card, on_start)
        if out["engine"] == "diffusion" and GALLERY_SAVE:
            try:
                gid = gallery_save(req, out, checked=not (out["ai"] and not out["review"]))
                with jobs_lock:
                    job["gallery_id"] = gid
            except OSError as e:
                print(f"[gallery] 存檔失敗：{e}")
        with jobs_lock:
            job.update(seconds=out["seconds"], done=True)
    except Exception as e:  # noqa: BLE001  任何錯誤都回報給網頁，讓它改用備案
        msg = getattr(e, "description", None) or str(e) or e.__class__.__name__
        print(f"[job] {job['id']} 失敗：{msg}")
        with jobs_lock:
            job.update(error=str(msg)[:200], done=True)


@app.post("/api/hide/start")
def hide_start():
    body = request.get_json(force=True, silent=True) or {}
    clean_strokes(body.get("strokes"))               # 空白畫布直接回 400
    now = time.time()
    with jobs_lock:
        for k in [k for k, j in JOBS.items() if now - j["t"] > JOB_TTL]:
            del JOBS[k]
        jid = secrets.token_hex(8)
        job = JOBS[jid] = {"id": jid, "t": now, "cards": [], "done": False, "error": ""}
    threading.Thread(target=_run_job, args=(job, body), daemon=True).start()
    return jsonify(id=jid)


@app.get("/api/hide/job/<jid>")
def hide_job(jid):
    since = request.args.get("since", default=0, type=int)
    with jobs_lock:
        job = JOBS.get(jid)
        if not job:
            abort(404, "找不到這個生圖工作（伺服器可能重開過）")
        out = {k: v for k, v in job.items() if k not in ("cards", "t")}
        out["cards"] = job["cards"][max(0, since):]
        out["total"] = len(job["cards"])
        out["elapsed"] = round(time.time() - job["t"], 1)
    return jsonify(out)


# ---------------------------------------------------------------- 預先生成的圖庫
# 每題一個資料夾：gallery/<id>/meta.json（A 的筆畫、謎底、畫風、答案位置）＋ easy/medium/hard.jpg ＋ thumb.jpg
# ＋ drawing.png（A 的原畫）。
# 擴散模型出的題目會自動存進來；make_gallery.py 可以一次預先生成很多題。
# 資料夾會進 git，組員的電腦跑不動模型也能直接玩圖庫裡的題目（只要開這個伺服器，不需要顯示卡）。
GALLERY_DIR = os.environ.get("GALLERY_DIR", os.path.join(HERE, "gallery"))
GALLERY_SAVE = os.environ.get("GALLERY_SAVE", "1") != "0"
gallery_lock = threading.Lock()


def _jpg_bytes(img, side=None, quality=90):
    if side:
        img = img.resize((side, side))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def gallery_save(req, out, root=None, checked=True):
    """把一題存進圖庫（或 root 指定的資料夾），回傳它的 id。沒經過 MLLM 檢查的題目，資料夾名稱後面加「_未檢查」。"""
    from PIL import Image
    gid = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3) + ("" if checked else "_未檢查")
    folder = os.path.join(root or GALLERY_DIR, gid)
    os.makedirs(folder, exist_ok=True)
    cards = []
    for c in out["candidates"]:
        img = Image.open(io.BytesIO(base64.b64decode(c["image"].split(",", 1)[1])))
        with open(os.path.join(folder, c["difficulty"] + ".jpg"), "wb") as f:
            f.write(_jpg_bytes(img))
        if c["difficulty"] == "easy":
            with open(os.path.join(folder, "thumb.jpg"), "wb") as f:
                f.write(_jpg_bytes(img, 240, 80))
        cards.append({k: v for k, v in c.items() if k != "image"})
    doodle.render_plain(req["strokes"]).convert("RGB").resize((256, 256)).save(os.path.join(folder, "drawing.png"))
    meta = {"id": gid, "created": int(time.time()), "label": out["label"], "art": req["art"],
            "art_name": out["art_name"], "engine": out["engine"], "seconds": out["seconds"], "checked": checked,
            "strokes": req["strokes"], "candidates": cards}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"[gallery] 存進圖庫：{gid}（{out['label']}）")
    return gid


def _gallery_meta(gid):
    if not gid or "/" in gid or "\\" in gid or ".." in gid:
        return None
    try:
        with open(os.path.join(GALLERY_DIR, gid, "meta.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def gallery_ids():
    try:
        return sorted((d for d in os.listdir(GALLERY_DIR) if os.path.isfile(os.path.join(GALLERY_DIR, d, "meta.json"))),
                      reverse=True)
    except OSError:
        return []


def _data_url(path, mime="image/jpeg"):
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


LEVEL_ORDER = ["easy", "medium", "hard"]
_thumbs = {}                                   # (路徑, 修改時間) -> 縮圖 data URL


def _thumb(path, side=240):
    """圖庫的小圖（第一次要的時候才縮，之後記在記憶體）。"""
    from PIL import Image
    key = (path, os.path.getmtime(path))
    if key not in _thumbs:
        _thumbs[key] = "data:image/jpeg;base64," + base64.b64encode(
            _jpg_bytes(Image.open(path), side, 80)).decode()
    return _thumbs[key]


def _gallery_all():
    """圖庫所有題目的 meta（新的在前），每張圖片都要還在。"""
    out = []
    for gid in gallery_ids():
        m = _gallery_meta(gid)
        if not m:
            continue
        m["candidates"] = [c for c in m.get("candidates", [])
                           if os.path.exists(os.path.join(GALLERY_DIR, gid, c["difficulty"] + ".jpg"))]
        if m["candidates"]:
            out.append(m)
    return out


@app.get("/api/gallery")
def gallery_list():
    """圖庫的題目（同一個謎底放在一起）：題目的畫、每個難度有幾張圖。"""
    subjects = {}
    for m in _gallery_all():
        s = subjects.setdefault(m["label"], {"label": m["label"], "count": 0, "levels": dict.fromkeys(LEVEL_ORDER, 0),
                                             "drawing": "", "newest": 0})
        for c in m["candidates"]:
            s["count"] += 1
            s["levels"][c["difficulty"]] = s["levels"].get(c["difficulty"], 0) + 1
        draw = os.path.join(GALLERY_DIR, m["id"], "drawing.png")
        if not s["drawing"] and os.path.exists(draw):
            s["drawing"] = _data_url(draw, "image/png")
        s["newest"] = max(s["newest"], m.get("created", 0))
    return jsonify(items=sorted(subjects.values(), key=lambda s: -s["newest"]))


@app.get("/api/gallery/subject")
def gallery_subject():
    """一個謎底的所有圖：每張圖的難度、畫風、縮圖、答案位置（百分比，給出題的人偷看）。"""
    label = request.args.get("label", "")
    pics = []
    for m in _gallery_all():
        if m["label"] != label:
            continue
        for c in m["candidates"]:
            n = c.get("size") or 768
            x, y, w, h = c.get("box") or (0, 0, 0, 0)
            pics.append({"id": m["id"], "level": c["difficulty"], "art_name": m.get("art_name", ""),
                         "checked": m.get("checked", True),
                         "thumb": _thumb(os.path.join(GALLERY_DIR, m["id"], c["difficulty"] + ".jpg")),
                         "box": [round(100 * v / n, 1) for v in (x, y, w, h)]})
    pics.sort(key=lambda p: (LEVEL_ORDER.index(p["level"]) if p["level"] in LEVEL_ORDER else 9, not p["checked"]))
    return jsonify(label=label, pictures=pics)


@app.get("/api/gallery/<gid>")
def gallery_get(gid):
    """一題的內容：A 的筆畫，以及和 /api/hide 一樣格式的圖。
    ?level=easy：選的是這一張；其他難度從同一個謎底、同一幅畫的題目補上（遊戲每個難度都要有一張）。"""
    m = _gallery_meta(gid)
    if not m:
        abort(404, "圖庫裡沒有這一題")
    level = request.args.get("level")
    mine = {c["difficulty"]: (gid, c) for c in m["candidates"]
            if os.path.exists(os.path.join(GALLERY_DIR, gid, c["difficulty"] + ".jpg"))}
    if level and level not in mine:
        abort(404, "這一題沒有這個難度的圖")
    picked = {level: mine[level]} if level else dict(mine)
    if level:
        for lv in LEVEL_ORDER:                     # 先用同一題的，再找同一幅畫的其他題
            if lv in picked:
                continue
            if lv in mine:
                picked[lv] = mine[lv]
                continue
            for o in _gallery_all():
                if o["label"] == m["label"] and o["strokes"] == m["strokes"]:
                    c = next((c for c in o["candidates"] if c["difficulty"] == lv), None)
                    if c:
                        picked[lv] = (o["id"], c)
                        break
    cards = [dict(c, image=_data_url(os.path.join(GALLERY_DIR, g, c["difficulty"] + ".jpg")))
             for lv, (g, c) in sorted(picked.items(), key=lambda kv: LEVEL_ORDER.index(kv[0]))]
    return jsonify(strokes=m["strokes"], label=m["label"], art=m.get("art") or {"id": "none"}, level=level,
                   puzzle={"engine": m.get("engine", "diffusion"), "label": m["label"], "ai": False,
                           "art_name": m.get("art_name", ""), "seconds": 0, "from_gallery": gid,
                           "candidates": cards})


# ---------------------------------------------------------------- 共用排行榜
BOARD_FILE = os.path.join(proto.DATA, "leaderboard.json")
board_lock = threading.Lock()
MULT = {"easy": 1, "medium": 1.5, "hard": 2}


def load_board():
    try:
        with open(BOARD_FILE, encoding="utf-8") as f:
            b = json.load(f)
        if isinstance(b, dict) and isinstance(b.get("players"), dict):
            return b
    except (OSError, ValueError):
        pass
    return {"players": {}, "games": []}


board = load_board()


def save_board():
    with open(BOARD_FILE, "w", encoding="utf-8") as f:
        json.dump(board, f, ensure_ascii=False, indent=1)


def score_round(level, win, used, wrong):
    """和網頁同一套：找畫的人越少次找到越高分；出題的人對方越難找越高分。"""
    m = MULT.get(level, 1)
    guesser = max(100, round(m * (1000 - used * 100 - wrong * 200))) if win else 0
    effort = used + wrong * 2 + (0 if win else 3)
    return guesser, round(m * 80 * effort)


def clean_round(r):
    r = r if isinstance(r, dict) else {}
    level = r.get("level") if r.get("level") in MULT else "easy"
    win = bool(r.get("win"))
    used = max(0, min(5, int(r.get("used") or 0)))
    wrong = max(0, min(3, int(r.get("wrong") or 0)))
    g, s = score_round(level, win, used, wrong)
    return {"setter": str(r.get("setter") or "玩家")[:12], "guesser": str(r.get("guesser") or "玩家")[:12],
            "level": level, "win": win, "used": used, "wrong": wrong, "setterScore": s, "guesserScore": g,
            "setterIdx": 1 if r.get("setterIdx") == 1 else 0, "guesserIdx": 1 if r.get("guesserIdx") == 1 else 0,
            "t": int(time.time() * 1000)}


def record(r):
    with board_lock:
        for name, key, extra in ((r["setter"], "set", "made"), (r["guesser"], "guess", "played")):
            p = board["players"].setdefault(name, {"set": 0, "guess": 0, "made": 0, "played": 0, "found": 0})
            p[key] += r["setterScore"] if key == "set" else r["guesserScore"]
            p[extra] += 1
        if r["win"]:
            board["players"][r["guesser"]]["found"] += 1
        board["games"] = ([r] + board["games"])[:30]
        save_board()


@app.get("/api/board")
def board_get():
    with board_lock:
        return jsonify(board)


@app.post("/api/board/record")
def board_record():
    r = clean_round(request.get_json(force=True, silent=True))
    record(r)
    return jsonify(ok=True, round=r)


@app.post("/api/board/clear")
def board_clear():
    global board
    with board_lock:
        board = {"players": {}, "games": []}
        save_board()
    return jsonify(ok=True)


# ---------------------------------------------------------------- 兩台裝置的對戰房間
rooms = {}
rooms_lock = threading.Lock()
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def new_ttt(first="O", tally=None):
    return {"b": [""] * 9, "turn": first, "first": first, "over": False, "win": None,
            "tally": tally or {"O": 0, "X": 0, "D": 0}}


def ttt_winner(b):
    for line in LINES:
        if b[line[0]] and b[line[0]] == b[line[1]] == b[line[2]]:
            return {"who": b[line[0]], "line": list(line)}
    return {"who": "D", "line": []} if all(b) else None


def get_room(code, pid=None):
    room = rooms.get(str(code))
    if not room:
        abort(404, "找不到這個房間")
    if pid is not None:
        me = next((p for p in room["players"] if p["pid"] == pid), None)
        if not me:
            abort(404, "你不在這個房間")
        me["seen"] = time.time()
        return room, me
    return room, None


def room_view(room):
    now = time.time()
    return {"code": room["code"], "round": room["round"],
            "players": [{"slot": p["slot"], "name": p["name"], "status": p["status"],
                         "online": now - p["seen"] < 6} for p in room["players"]],
            "ready": {str(s): s in room["puzzles"] for s in (0, 1)},
            "results": {str(s): room["results"].get(s) for s in (0, 1)},
            "ttt": room["ttt"]}


def body():
    return request.get_json(force=True, silent=True) or {}


@app.post("/api/room/create")
def room_create():
    name = (body().get("name") or "").strip()[:12] or "玩家 A"
    with rooms_lock:
        for code in list(rooms):  # 清掉半天沒人用的房間
            if time.time() - rooms[code]["touched"] > 12 * 3600:
                del rooms[code]
        code = next(c for c in (str(random.randint(1000, 9999)) for _ in range(200)) if c not in rooms)
        pid = secrets.token_hex(8)
        rooms[code] = {"code": code, "round": 1, "touched": time.time(), "puzzles": {}, "results": {},
                       "ttt": new_ttt(), "players": [{"pid": pid, "name": name, "slot": 0, "status": "等對手加入", "seen": time.time()}]}
        return jsonify(code=code, pid=pid, slot=0, state=room_view(rooms[code]))


@app.post("/api/room/join")
def room_join():
    b = body()
    name = (b.get("name") or "").strip()[:12] or "玩家 B"
    with rooms_lock:
        room, _ = get_room(str(b.get("code") or "").strip())
        if len(room["players"]) >= 2:
            abort(409, "這個房間已經有兩個人了")
        pid = secrets.token_hex(8)
        room["players"].append({"pid": pid, "name": name, "slot": 1, "status": "作畫中", "seen": time.time()})
        room["touched"] = time.time()
        return jsonify(code=room["code"], pid=pid, slot=1, state=room_view(room))


@app.post("/api/room/<code>/sync")
def room_sync(code):
    b = body()
    with rooms_lock:
        room, me = get_room(code, b.get("pid"))
        me["status"] = str(b.get("status") or "")[:20]
        room["touched"] = time.time()
        return jsonify(room_view(room))


@app.post("/api/room/<code>/puzzle")
def room_puzzle_put(code):
    b = body()
    puzzle = b.get("puzzle")
    if not isinstance(puzzle, dict) or not str(puzzle.get("image", "")).startswith("data:image/"):
        abort(400, "題目格式不對")
    with rooms_lock:
        room, me = get_room(code, b.get("pid"))
        room["puzzles"][me["slot"]] = puzzle
        return jsonify(room_view(room))


@app.get("/api/room/<code>/puzzle/<int:slot>")
def room_puzzle_get(code, slot):
    with rooms_lock:
        room, _ = get_room(code, request.args.get("pid"))
        if slot not in room["puzzles"]:
            abort(404, "對手還沒出題")
        return jsonify(room["puzzles"][slot])


@app.post("/api/room/<code>/result")
def room_result(code):
    b = body()
    with rooms_lock:
        room, me = get_room(code, b.get("pid"))
        if me["slot"] in room["results"]:
            return jsonify(room_view(room))
        r = clean_round(b.get("result"))
        r["guesserIdx"], r["setterIdx"] = me["slot"], 1 - me["slot"]
        room["results"][me["slot"]] = r
    record(r)
    with rooms_lock:
        return jsonify(room_view(room))


@app.post("/api/room/<code>/ttt")
def room_ttt(code):
    b = body()
    with rooms_lock:
        room, me = get_room(code, b.get("pid"))
        t = room["ttt"]
        if b.get("reset"):
            first = "X" if t["first"] == "O" else "O"
            room["ttt"] = new_ttt(first, t["tally"])
        else:
            cell = b.get("cell")
            mine = "O" if me["slot"] == 0 else "X"
            if isinstance(cell, int) and 0 <= cell < 9 and not t["over"] and t["turn"] == mine and not t["b"][cell]:
                t["b"][cell] = mine
                w = ttt_winner(t["b"])
                if w:
                    t["over"], t["win"] = True, w
                    t["tally"][w["who"]] += 1
                else:
                    t["turn"] = "X" if mine == "O" else "O"
        return jsonify(room_view(room))


@app.post("/api/room/<code>/rematch")
def room_rematch(code):
    b = body()
    with rooms_lock:
        room, _ = get_room(code, b.get("pid"))
        if int(b.get("round") or 0) == room["round"]:  # 兩邊同時按也只開一局
            room["round"] += 1
            room["puzzles"], room["results"] = {}, {}
        return jsonify(room_view(room))


def lan_addresses():
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="藏畫猜謎本地伺服器")
    ap.add_argument("--lan", action="store_true", help="讓同一個 Wi-Fi 的其他裝置也能連進來（兩台裝置對戰用）")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5000)))
    args = ap.parse_args()
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    print(f"AI: {'on' if ai.enabled() else 'off'} | hider: {proto.engine().__name__}")
    print(f"這台電腦：http://127.0.0.1:{args.port}/game")
    if args.lan:
        for ip in lan_addresses():
            print(f"其他裝置（同一個 Wi-Fi）：http://{ip}:{args.port}/game")
        print("Windows 第一次會跳出防火牆詢問，請按「允許」。")
    app.run(host=host, port=args.port, debug=False, threaded=True)

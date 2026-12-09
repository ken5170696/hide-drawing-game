const $ = (id) => document.getElementById(id);
const DIFF_ZH = { easy: "簡單", medium: "中等", hard: "困難" };

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function toast(msg) {
  const t = document.createElement("div");
  t.className = "toast"; t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 2600);
}

async function busy(button, fn) {
  button.disabled = true; button.classList.add("loading");
  try { return await fn(); } catch (e) { toast(e.message); } finally {
    button.disabled = false; button.classList.remove("loading");
  }
}

function show(view) {
  for (const v of document.querySelectorAll(".view")) v.hidden = v.id !== `view-${view}`;
}

// ---------- drawing pad ----------
const pad = $("pad"), ctx = pad.getContext("2d");
let strokes = [], current = null;

function padPoint(e) {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height];
}

function redraw() {
  ctx.clearRect(0, 0, pad.width, pad.height);
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  for (const s of strokes.concat(current ? [current] : [])) {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width;
    ctx.beginPath();
    s.points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (s.points.length === 1) ctx.lineTo(s.points[0][0] + 0.1, s.points[0][1]);
    ctx.stroke();
  }
}

pad.addEventListener("pointerdown", (e) => {
  pad.setPointerCapture(e.pointerId);
  current = { points: [padPoint(e)], width: +$("pen-width").value, color: $("pen-color").value };
  redraw();
});
pad.addEventListener("pointermove", (e) => {
  if (!current) return;
  const p = padPoint(e), last = current.points[current.points.length - 1];
  if (Math.hypot(p[0] - last[0], p[1] - last[1]) > 2) { current.points.push(p); redraw(); }
});
const endStroke = () => {
  if (current && current.points.length > 1) strokes.push(current);
  current = null; redraw();
};
pad.addEventListener("pointerup", endStroke);
pad.addEventListener("pointercancel", endStroke);

for (const c of ["#333333", "#e07a2f", "#3f5bd8", "#2e9b5d", "#c0392b", "#8e44ad"]) {
  const b = document.createElement("button");
  b.style.background = c; b.title = c; b.setAttribute("aria-label", `顏色 ${c}`);
  b.onclick = () => ($("pen-color").value = c);
  $("swatches").appendChild(b);
}
$("undo").onclick = () => { strokes.pop(); redraw(); };
$("clear").onclick = () => { strokes = []; redraw(); $("confirm").hidden = true; };

// ---------- ① recognise → ② confirm ----------
$("recognize").onclick = () => busy($("recognize"), async () => {
  if (!strokes.length) throw new Error("先畫點東西吧");
  const r = await api("/api/recognize", { strokes });
  $("confirm").hidden = false;
  $("alts").innerHTML = "";
  shape = r.shape || "";
  if (r.ai) {
    $("recog-note").textContent = "AI 覺得你畫的是下面這個。不對的話，點其他選項或自己改。"
      + (shape ? `（外形：${shape}）` : "");
    $("label").value = r.label;
    for (const a of [r.label, ...r.alternatives]) {
      const b = document.createElement("button");
      b.textContent = a; b.onclick = () => ($("label").value = a);
      $("alts").appendChild(b);
    }
  } else {
    $("recog-note").textContent = "AI 辨識未啟用（沒有設定 ANTHROPIC_API_KEY），請自己輸入謎底。";
    $("label").value = "";
  }
  $("label").focus();
});

// ---------- Sketch-RNN scenery (Ha & Eck 2018, pretrained Quick, Draw! models) ----------
const SCENERY = ["flower", "garden", "bird", "butterfly", "snail", "palm_tree",
                 "sun", "owl", "beeflower", "strawberry"];
const sketchModels = {};

async function sketchModel(category) {
  if (!sketchModels[category]) {
    const m = new ms.SketchRNN(
      `https://storage.googleapis.com/quickdraw-models/sketchRNN/models/${category}.gen.json`);
    await m.initialize();
    m.setPixelFactor(3.0);
    sketchModels[category] = m;
  }
  return sketchModels[category];
}

// Reject samples that came out as a tangled ball or a spray of dots.
function looksClean(sketch) {
  const pts = sketch.flat();
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const diag = Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) || 1;
  let length = 0;
  for (const s of sketch) for (let i = 1; i < s.length; i++)
    length += Math.hypot(s[i][0] - s[i - 1][0], s[i][1] - s[i - 1][1]);
  return sketch.length <= 12 && length / diag < 9;
}

function sampleSketch(model, temperature = 0.25, maxSteps = 250) {
  let [dx, dy, penDown, penUp, penEnd] = model.zeroInput();
  let state = model.zeroState(), prev = [1, 0, 0], x = 0, y = 0;
  const out = [];
  let stroke = [[0, 0]];
  for (let i = 0; i < maxSteps && prev[2] !== 1; i++) {
    state = model.update([dx, dy, penDown, penUp, penEnd], state);
    [dx, dy, penDown, penUp, penEnd] = model.sample(model.getPDF(state, temperature));
    x += dx; y += dy;
    if (prev[0] === 1) stroke.push([x, y]);          // pen was down: this move drew a line
    else { if (stroke.length > 1) out.push(stroke); stroke = [[x, y]]; }
    prev = [penDown, penUp, penEnd];
  }
  if (stroke.length > 1) out.push(stroke);
  return out;
}

async function sampleScenery(count = 24) {
  if (typeof ms === "undefined") return [];
  const picks = [...SCENERY].sort(() => Math.random() - 0.5).slice(0, 4);
  const sketches = [];
  try {
    for (const c of picks) {
      const m = await sketchModel(c);
      let kept = 0;
      for (let tries = 0; tries < 3 * count / picks.length && kept < count / picks.length; tries++) {
        const s = sampleSketch(m);
        if (s.length && looksClean(s)) { sketches.push(s); kept++; }
      }
    }
  } catch (e) {
    console.warn("Sketch-RNN unavailable, falling back to scribbles", e);
  }
  return sketches;
}

// ---------- ③ generate & pick ----------
let draft = null;
let shape = "";          // the MLLM's description of the doodle's outline, used when planning
const VERDICT_CLASS = { ok: "ok", too_easy: "off", too_hard: "off", unchecked: "" };

async function generate(button) {
  const label = $("label").value.trim();
  if (!label) throw new Error("請先輸入謎底");
  const engine = $("engine").value;
  const note = $("gen-note");
  note.hidden = false;
  let scenery = [];
  if (engine === "lite") {
    note.textContent = "正在用 Sketch-RNN 畫背景（第一次要下載模型，約幾秒）…";
    scenery = await sampleScenery();
  }
  const aiOn = $("status").dataset.ai === "1";
  note.textContent = (engine === "diffusion"
    ? "擴散模型生成 6 張候選並自動挑出三種難度，約 1 分鐘…" : "正在藏畫…")
    + (aiOn ? "（MLLM 會規劃藏的位置，再自己試找一次，不符難度就重來）" : "");
  const r = await api("/api/generate",
                      { strokes, label, shape, engine, scenery, draft_id: draft && draft.draft_id });
  note.hidden = true;
  draft = r;
  $("pick-label").textContent = label;
  $("pick-scene").textContent = r.scene_zh + (r.scene_reason ? `（${r.scene_reason}）` : "");
  $("candidates").innerHTML = "";
  for (const c of r.candidates) {
    const card = document.createElement("div");
    card.className = "cand";
    card.innerHTML = `<img alt="${DIFF_ZH[c.difficulty]}難度候選" src="${c.url}">
      <div class="body"><span><span class="tag ${c.difficulty}">${DIFF_ZH[c.difficulty]}</span>
      　可問 ${c.limit} 次</span><button class="primary">用這題</button></div>
      <p class="hint check ${VERDICT_CLASS[c.verdict] || ""}"></p>
      ${c.weak ? '<p class="hint weak">形狀可能藏得太深或太突兀，可以按「全部重新生成」</p>' : ""}`;
    // model-written text goes in with textContent, never innerHTML
    const lines = [];
    if (c.plan_reason) lines.push(`MLLM 規劃：${c.plan_reason}`);
    lines.push(`試找：${c.check}` + (c.rounds > 1 ? `（調整了 ${c.rounds} 次）` : ""));
    card.querySelector(".check").textContent = lines.join("\n");
    card.querySelector("button").onclick = (e) => busy(e.target, () => publish(c.difficulty));
    $("candidates").appendChild(card);
  }
  show("pick");
}

$("generate").onclick = () => busy($("generate"), () => generate());
$("regen").onclick = () => busy($("regen"), () => generate());
$("back-draw").onclick = () => show("draw");

async function publish(difficulty) {
  const r = await api("/api/publish", { draft_id: draft.draft_id, difficulty });
  const link = `${location.origin}/#/play/${r.puzzle_id}`;
  $("share-link").value = link;
  $("share-open").href = `#/play/${r.puzzle_id}`;
  show("share");
}
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("share-link").value); toast("已複製"); }
  catch { $("share-link").select(); toast("請手動複製"); }
};

// ---------- play ----------
function playerId() {
  try {
    let id = localStorage.getItem("player");
    if (!id) { id = Math.random().toString(36).slice(2); localStorage.setItem("player", id); }
    return id;
  } catch { return (window._pid ||= Math.random().toString(36).slice(2)); }
}

let puzzleId = null;

function renderPlay(p) {
  $("puzzle-img").src = p.image;
  $("diff-tag").className = `tag ${p.difficulty}`;
  $("diff-tag").textContent = DIFF_ZH[p.difficulty];
  $("left").textContent = p.remaining;
  $("log").innerHTML = "";
  for (const q of p.questions) {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><span class="ans"></span>`;
    li.firstChild.textContent = (q.kind === "guess" ? "猜：" : "") + q.text;
    li.lastChild.textContent = q.answer;
    li.lastChild.classList.add(q.answer);
    $("log").appendChild(li);
  }
  $("log").scrollTop = $("log").scrollHeight;
  $("play-controls").hidden = p.over;
  $("result").hidden = !p.over;
  $("reveal-box").hidden = !p.over || Boolean(p.reveal && p.reveal.image);
  if (p.over) {
    const { label, box, image } = p.reveal;
    const where = image ? "紅線就是藏在畫裡的原畫" : "藏在紅框裡";
    $("result").className = `card result ${p.solved ? "win" : ""}`;
    $("result").textContent = p.solved ? `答對了！謎底就是「${label}」，${where}。`
                                        : `次數用完了。謎底是「${label}」，${where}。`;
    if (image) $("puzzle-img").src = image;
    const [x, y, w, h] = box, s = 100 / 768;
    Object.assign($("reveal-box").style, {
      left: `${x * s}%`, top: `${y * s}%`, width: `${w * s}%`, height: `${h * s}%` });
  }
}

async function openPuzzle(id) {
  puzzleId = id;
  show("play");
  try { renderPlay(await api(`/api/puzzle/${id}?player=${playerId()}`)); }
  catch (e) { toast(e.message); }
}

$("ask-form").onsubmit = (e) => {
  e.preventDefault();
  const q = $("question").value.trim();
  if (!q) return;
  busy(e.submitter, async () => {
    renderPlay(await api(`/api/puzzle/${puzzleId}/ask`, { player: playerId(), question: q }));
    $("question").value = "";
  });
};
$("guess-form").onsubmit = (e) => {
  e.preventDefault();
  const g = $("guess").value.trim();
  if (!g) return;
  busy(e.submitter, async () => {
    renderPlay(await api(`/api/puzzle/${puzzleId}/guess`, { player: playerId(), guess: g }));
    $("guess").value = "";
  });
};

// ---------- routing & status ----------
function route() {
  const m = location.hash.match(/^#\/play\/(\w+)/);
  if (m) openPuzzle(m[1]);
  else { show("draw"); draft = null; }
}
window.addEventListener("hashchange", route);
route();

api("/api/status").then((s) => {
  $("engine").querySelector('[value="diffusion"]').disabled = !s.diffusion;
  $("status").dataset.ai = s.ai ? "1" : "0";
  $("status").textContent = `AI：${s.ai ? "已啟用" : "未啟用（離線模式）"}　擴散模型：${s.diffusion ? "可用" : "未安裝"}`;
}).catch(() => {});

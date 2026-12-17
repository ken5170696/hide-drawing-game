"""藏畫猜謎：預先生成圖庫

擴散模型一題要好幾分鐘，所以先把題目做好放進 gallery\\，玩家在網頁上按「從圖庫挑」就能直接玩。
（伺服器開著時，玩家自己畫的題目也會自動存進圖庫。）

用法（請先關掉 local_bridge.py，兩個一起跑顯示卡記憶體會不夠）：
  prototype\\.venv\\Scripts\\python.exe make_gallery.py                 # 全部內建的畫 × 輪流換畫風
  prototype\\.venv\\Scripts\\python.exe make_gallery.py --only 魚,貓    # 只做這幾樣
  prototype\\.venv\\Scripts\\python.exe make_gallery.py --styles crayon,ukiyoe --rounds 2
  prototype\\.venv\\Scripts\\python.exe make_gallery.py --list           # 看有哪些內建的畫和畫風

閒置時一直做、隔天再挑（做好的放 gallery_inbox\\，不會直接進圖庫）：
  prototype\\.venv\\Scripts\\python.exe make_gallery.py --overnight --until 08:00
  隔天打開 gallery_inbox\\review.html 看每題（紅框是答案），想留的把那題的資料夾搬進 gallery\\。
  --max-calls / --max-tokens 限制這次最多用多少 Gemini；到了上限、或 Gemini 回報額度用完（429），
  就改用內建規則繼續做、不檢查，那幾題的資料夾名稱後面會加「_未檢查」。

一題大約 5–10 分鐘，可以睡前開著跑。中途按 Ctrl+C 停掉，已經做好的題目都會留著。
"""
import html
import itertools
import json
import argparse
import math
import os
import sys
import time

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import local_bridge as lb  # noqa: E402  共用伺服器的出題和存圖庫程式（不會啟動伺服器）

C = "#333333"


def _circle(cx, cy, r, n=48, a0=0.0, a1=2 * math.pi):
    return [[cx + r * math.cos(a0 + (a1 - a0) * i / n), cy + r * math.sin(a0 + (a1 - a0) * i / n)] for i in range(n + 1)]


def _s(pts, w=6):
    return {"points": pts, "width": w, "color": C}


def _ellipse(cx, cy, rx, ry, n=48, a0=0.0, a1=2 * math.pi):
    return [[cx + rx * math.cos(a0 + (a1 - a0) * i / n), cy + ry * math.sin(a0 + (a1 - a0) * i / n)] for i in range(n + 1)]


def _star(cx, cy, r1, r2, k=5):
    pts = [[cx + (r1 if i % 2 == 0 else r2) * math.sin(math.pi * i / k),
            cy - (r1 if i % 2 == 0 else r2) * math.cos(math.pi * i / k)] for i in range(2 * k)]
    return pts + [pts[0]]


def _heart(cx, cy, k):
    return [[cx + k * 16 * math.sin(t) ** 3,
             cy - k * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))]
            for t in (2 * math.pi * i / 64 for i in range(65))]


# 內建的畫（512×512 畫布上的折線，像玩家隨手畫的樣子）
DRAWINGS = {
    "魚": [_s([[100, 256], [180, 176], [300, 176], [380, 256], [300, 336], [180, 336], [100, 256]]),
          _s([[380, 256], [460, 186], [460, 326], [380, 256]]), _s(_circle(160, 240, 10))],
    "貓": [_s(_circle(256, 230, 95)), _s([[185, 165], [180, 75], [240, 140]]), _s([[272, 140], [332, 75], [327, 165]]),
          _s(_circle(222, 220, 11)), _s(_circle(290, 220, 11)), _s([[248, 255], [256, 265], [264, 255]]),
          _s([[165, 250], [225, 260]]), _s([[165, 275], [225, 270]]), _s([[287, 260], [347, 250]]),
          _s([[287, 270], [347, 275]])],
    "腳踏車": [_s(_circle(130, 340, 80)), _s(_circle(382, 340, 80)),
             _s([[130, 340], [222, 240], [322, 240], [382, 340]]), _s([[222, 240], [252, 340], [322, 240]]),
             _s([[252, 340], [130, 340]]), _s([[207, 215], [242, 215]]), _s([[222, 240], [217, 215]]),
             _s([[322, 240], [337, 200], [367, 195]])],
    "房子": [_s([[120, 250], [256, 120], [392, 250]]), _s([[150, 225], [150, 410], [362, 410], [362, 225]]),
            _s([[226, 410], [226, 320], [286, 320], [286, 410]]), _s([[175, 260], [215, 260], [215, 300], [175, 300], [175, 260]]),
            _s([[300, 260], [340, 260], [340, 300], [300, 300], [300, 260]])],
    "樹": [_s([[236, 420], [236, 300]]), _s([[276, 420], [276, 300]]), _s(_circle(256, 220, 105)),
          _s([[236, 330], [200, 290]]), _s([[276, 320], [310, 285]])],
    "雨傘": [_s(_circle(256, 250, 150, a0=math.pi, a1=2 * math.pi)), _s([[106, 250], [156, 230], [206, 250], [256, 230],
                                                                   [306, 250], [356, 230], [406, 250]]),
            _s([[256, 100], [256, 400]]), _s(_circle(231, 400, 25, n=16, a0=0, a1=math.pi))],
    "杯子": [_s([[170, 160], [190, 400], [322, 400], [342, 160], [170, 160]]),
            _s(_circle(352, 270, 55, n=24, a0=-math.pi / 2, a1=math.pi / 2)),
            _s([[220, 120], [230, 90], [220, 60]]), _s([[285, 120], [295, 90], [285, 60]])],
    "汽車": [_s([[80, 330], [80, 270], [160, 260], [200, 200], [330, 200], [380, 260], [440, 275], [440, 330], [80, 330]]),
            _s(_circle(160, 340, 40)), _s(_circle(360, 340, 40)), _s([[215, 215], [215, 260], [320, 260], [300, 215], [215, 215]])],
    "蘋果": [_s(_circle(256, 290, 130)), _s([[256, 160], [266, 100]]), _s([[266, 125], [320, 95], [300, 140], [266, 125]])],
    "鳥": [_s(_circle(250, 270, 90, a0=0.3, a1=2 * math.pi - 0.3)), _s([[336, 245], [390, 265], [336, 290]]),
          _s(_circle(290, 240, 9)), _s([[190, 265], [240, 230], [280, 280]]), _s([[230, 355], [225, 400]]),
          _s([[270, 355], [275, 400]])],
    # 簡單、完整、一眼認得的東西
    "星星": [_s(_star(256, 266, 170, 70))],
    "月亮": [_s(_circle(256, 256, 160, a0=math.pi * 0.35, a1=math.pi * 1.65)),
            _s(_circle(320, 256, 125, a0=math.pi * 0.62, a1=math.pi * 1.38))],
    "太陽": [_s(_circle(256, 256, 90))] + [_s([[256 + 120 * math.cos(a), 256 + 120 * math.sin(a)],
                                              [256 + 180 * math.cos(a), 256 + 180 * math.sin(a)]])
                                          for a in (math.pi * i / 4 for i in range(8))],
    "花": [_s(_circle(256, 200, 35))] + [_s(_circle(256 + 70 * math.cos(a), 200 + 70 * math.sin(a), 40))
                                         for a in (2 * math.pi * i / 6 for i in range(6))]
         + [_s([[256, 275], [256, 460]]), _s(_ellipse(300, 390, 45, 18))],
    "愛心": [_s(_heart(256, 250, 11))],
    "香蕉": [_s(_circle(256, 40, 330, a0=math.pi * 0.22, a1=math.pi * 0.78)
              + _circle(256, -60, 360, a0=math.pi * 0.75, a1=math.pi * 0.25)[1:] + [[256 + 330 * math.cos(math.pi * 0.22),
                                                                                    40 + 330 * math.sin(math.pi * 0.22)]]),
            _s([[60, 232], [40, 215], [50, 200]])],
    "冰淇淋": [_s([[170, 250], [256, 470], [342, 250], [170, 250]]), _s(_circle(256, 230, 90, a0=math.pi, a1=2 * math.pi)),
             _s([[200, 265], [300, 330]]), _s([[312, 265], [212, 330]]), _s(_circle(256, 115, 50, a0=math.pi, a1=2 * math.pi))],
    "氣球": [_s(_ellipse(256, 200, 120, 150)), _s([[240, 365], [256, 350], [272, 365], [240, 365]]),
            _s([[256, 365], [236, 410], [276, 450], [250, 490]])],
    "帽子": [_s([[90, 380], [422, 380]]), _s([[90, 380], [110, 400], [402, 400], [422, 380]]),
            _s([[170, 380], [180, 160], [332, 160], [342, 380]]), _s([[176, 320], [336, 320]])],
    "鑰匙": [_s(_circle(150, 256, 70)), _s(_circle(150, 256, 25)), _s([[220, 256], [450, 256]]),
            _s([[400, 256], [400, 300]]), _s([[440, 256], [440, 310]])],
    "雪人": [_s(_circle(256, 360, 110)), _s(_circle(256, 165, 75)), _s(_circle(230, 150, 8)), _s(_circle(282, 150, 8)),
            _s([[256, 170], [310, 185], [256, 190]]), _s(_circle(256, 320, 8)), _s(_circle(256, 370, 8))],
    "蝴蝶": [_s(_ellipse(256, 270, 18, 110)), _s(_ellipse(175, 200, 75, 70)), _s(_ellipse(337, 200, 75, 70)),
            _s(_ellipse(190, 330, 55, 50)), _s(_ellipse(322, 330, 55, 50)),
            _s([[250, 165], [220, 100]]), _s([[262, 165], [292, 100]])],
    "烏龜": [_s(_ellipse(240, 290, 150, 110, a0=math.pi, a1=2 * math.pi)), _s([[90, 290], [390, 290]]),
            _s(_circle(425, 265, 40)), _s([[130, 290], [120, 340], [160, 340], [165, 290]]),
            _s([[300, 290], [305, 340], [345, 340], [340, 290]]), _s(_circle(435, 255, 6))],
    "船": [_s([[90, 330], [140, 410], [372, 410], [422, 330], [90, 330]]), _s([[256, 330], [256, 90]]),
          _s([[256, 100], [390, 300], [256, 300]])],
    "飛機": [_s(_ellipse(256, 256, 200, 40)), _s([[230, 230], [300, 90], [340, 90], [300, 230]]),
            _s([[230, 282], [300, 422], [340, 422], [300, 282]]), _s([[80, 240], [60, 170], [100, 170], [120, 230]])],
    "燈泡": [_s(_circle(256, 210, 120, a0=math.pi * 0.7, a1=math.pi * 2.3)),
            _s([[210, 320], [210, 390], [302, 390], [302, 320]]), _s([[210, 345], [302, 345]]),
            _s([[210, 368], [302, 368]]), _s([[235, 390], [256, 420], [277, 390]])],
    "時鐘": [_s(_circle(256, 256, 170)), _s([[256, 256], [256, 140]]), _s([[256, 256], [340, 300]])]
          + [_s([[256 + 150 * math.cos(a), 256 + 150 * math.sin(a)], [256 + 170 * math.cos(a), 256 + 170 * math.sin(a)]])
             for a in (math.pi * i / 6 for i in range(12))],
    "眼鏡": [_s(_circle(160, 280, 75)), _s(_circle(352, 280, 75)),
            _s(_circle(256, 290, 30, n=16, a0=math.pi * 1.15, a1=math.pi * 1.85)),
            _s([[85, 270], [40, 220]]), _s([[427, 270], [472, 220]])],
    "西瓜": [_s(_circle(256, 200, 190, a0=0, a1=math.pi) + [[446, 200]]), _s([[66, 200], [446, 200]]),
            _s(_circle(256, 200, 160, a0=0.05, a1=math.pi - 0.05))]
          + [_s(_ellipse(x, y, 6, 10, n=12)) for x, y in ((200, 250), (256, 290), (312, 250), (230, 320), (290, 320))],
    "兔子": [_s(_circle(256, 300, 110)), _s(_ellipse(205, 120, 30, 90)), _s(_ellipse(307, 120, 30, 90)),
            _s(_circle(220, 290, 10)), _s(_circle(292, 290, 10)), _s([[245, 330], [256, 340], [267, 330]])],
    # 第三批
    "雲": [_s(_circle(180, 290, 70, a0=math.pi * 0.5, a1=math.pi * 1.5) + _circle(250, 220, 85, a0=math.pi, a1=math.pi * 2)
             + _circle(345, 280, 75, a0=math.pi * 1.45, a1=math.pi * 2.5) + [[180, 360]])],
    "葉子": [_s(_ellipse(256, 256, 170, 90, n=48, a0=0, a1=2 * math.pi)), _s([[86, 256], [440, 256]]),
            _s([[180, 256], [150, 200]]), _s([[260, 256], [230, 185]]), _s([[340, 256], [310, 195]]),
            _s([[180, 256], [150, 310]]), _s([[260, 256], [230, 325]]), _s([[340, 256], [310, 315]])],
    "蘑菇": [_s(_circle(256, 250, 150, a0=math.pi, a1=2 * math.pi) + [[106, 250]]),
            _s([[210, 250], [200, 410], [312, 410], [302, 250]]),
            _s(_circle(200, 200, 22)), _s(_circle(290, 170, 26)), _s(_circle(340, 220, 18))],
    "草莓": [_s([[256, 430], [150, 300], [140, 220], [175, 175], [256, 165], [337, 175], [372, 220], [362, 300], [256, 430]]),
            _s([[256, 165], [215, 120], [250, 140], [256, 95], [262, 140], [297, 120], [256, 165]]),
            _s(_circle(210, 240, 5)), _s(_circle(300, 240, 5)), _s(_circle(256, 290, 5)),
            _s(_circle(215, 320, 5)), _s(_circle(295, 320, 5)), _s(_circle(256, 370, 5))],
    "風箏": [_s([[256, 70], [370, 200], [256, 350], [142, 200], [256, 70]]), _s([[256, 70], [256, 350]]),
            _s([[142, 200], [370, 200]]), _s([[256, 350], [230, 400], [280, 430], [250, 470]]),
            _s([[235, 395], [220, 380], [225, 410], [235, 395]]), _s([[270, 430], [285, 415], [290, 440], [270, 430]])],
    "鉛筆": [_s([[90, 300], [360, 120], [400, 180], [130, 360], [90, 300]]), _s([[90, 300], [60, 400], [130, 360]]),
            _s([[360, 120], [395, 95], [435, 155], [400, 180]]), _s([[75, 350], [92, 372]])],
    "蝸牛": [_s([[290 + 9 * t * math.cos(t), 270 + 9 * t * math.sin(t)] for t in (i * 0.25 for i in range(53))]),
            _s([[90, 380], [420, 380]]), _s([[150, 380], [120, 320], [110, 260]]), _s([[110, 260], [95, 210]]),
            _s([[120, 262], [140, 215]]), _s(_circle(95, 205, 7)), _s(_circle(142, 210, 7))],
    "紅蘿蔔": [_s([[256, 450], [200, 200], [312, 200], [256, 450]]),
             _s([[256, 200], [220, 110]]), _s([[256, 200], [256, 90]]), _s([[256, 200], [295, 110]]),
             _s([[225, 260], [250, 255]]), _s([[265, 320], [290, 312]]), _s([[240, 380], [258, 376]])],
    "襪子": [_s([[200, 80], [320, 80], [320, 300], [400, 360], [400, 420], [330, 440], [200, 360], [200, 80]]),
            _s([[200, 130], [320, 130]])],
    "杯子蛋糕": [_s([[160, 280], [190, 440], [322, 440], [352, 280], [160, 280]]),
               _s([[150, 280], [160, 220], [210, 190], [256, 150], [302, 190], [352, 220], [362, 280]]),
               _s([[210, 280], [220, 440]]), _s([[256, 280], [256, 440]]), _s([[302, 280], [292, 440]]),
               _s(_circle(256, 130, 18))],
    "火箭": [_s([[256, 60], [320, 160], [320, 360], [192, 360], [192, 160], [256, 60]]), _s(_circle(256, 210, 30)),
            _s([[192, 280], [140, 380], [192, 360]]), _s([[320, 280], [372, 380], [320, 360]]),
            _s([[225, 360], [240, 430], [256, 400], [272, 430], [287, 360]])],
    "鈴鐺": [_s([[140, 380], [170, 340], [180, 220], [210, 150], [256, 130], [302, 150], [332, 220], [342, 340], [372, 380],
                 [140, 380]]), _s(_circle(256, 405, 25)), _s(_circle(256, 115, 15))],
    "鴨子": [_s(_ellipse(240, 330, 150, 80, a0=-math.pi * 0.42, a1=math.pi * 1.5) + [[310, 260]]),
            _s(_circle(325, 200, 60, a0=math.pi * 0.62, a1=math.pi * 2.38)), _s([[383, 190], [445, 205], [383, 222]]),
            _s(_circle(340, 185, 8)), _s(_ellipse(220, 320, 70, 35, a0=0, a1=math.pi))],
    "梨子": [_s(_circle(256, 340, 110, a0=-math.pi * 0.2, a1=math.pi * 1.2) + [[200, 220], [230, 140], [282, 140], [312, 220],
                                                                       [345, 275]]),
            _s([[256, 140], [262, 90]]), _s([[262, 110], [310, 85], [295, 125], [262, 110]])],
    "衣服": [_s([[200, 90], [120, 140], [80, 230], [150, 260], [170, 220], [170, 430], [342, 430], [342, 220], [362, 260],
                 [432, 230], [392, 140], [312, 90], [256, 130], [200, 90]])],
}

# 畫風：和網頁的 ART 一樣的 id 與名稱（只用 id 決定提示詞，名稱顯示在挑畫頁）
STYLES = {"none": "不指定", "impression": "印象派", "vangogh": "梵谷", "cubism": "立體派（畢卡索）",
          "ukiyoe": "浮世繪", "ink": "水墨", "crayon": "蠟筆童畫", "pop": "普普"}


def main():
    ap = argparse.ArgumentParser(description="預先生成藏畫圖庫")
    ap.add_argument("--only", default="", help="只做這些謎底，用逗號分開，例如 魚,貓")
    ap.add_argument("--styles", default="none,crayon,ukiyoe,impression,pop",
                    help="輪流使用的畫風 id，用逗號分開（--list 可以看全部）")
    ap.add_argument("--rounds", type=int, default=1, help="每樣東西做幾題（每題換一種畫風）")
    ap.add_argument("--tries", type=int, default=3,
                    help="有 MLLM 時，三張裡有沒通過檢查的就整題重做，最多做幾次（留最好的那次）")
    ap.add_argument("--overnight", action="store_true",
                    help="一直輪流做下去（直到 --until、額度上限或 Ctrl+C），存到 gallery_inbox\\ 等隔天挑")
    ap.add_argument("--until", default="", help="做到幾點停，例如 08:00（跨過午夜也可以）")
    ap.add_argument("--max-calls", type=int, default=150,
                    help="這次最多呼叫 Gemini 幾次，之後改用內建規則（預設 150；免費方案每天約 500 次，看 AI Studio 的 RPD）")
    ap.add_argument("--max-tokens", type=int, default=2_000_000, help="這次最多用多少 Gemini token，到了就停")
    ap.add_argument("--out", default="", help="存到哪個資料夾（預設：一般是 gallery，--overnight 是 gallery_inbox）")
    ap.add_argument("--list", action="store_true", help="列出內建的畫和畫風")
    args = ap.parse_args()
    if args.list:
        print("內建的畫：", "、".join(DRAWINGS))
        print("畫風：", "、".join(f"{k}（{v}）" for k, v in STYLES.items()))
        return
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(DRAWINGS)
    bad = [n for n in names if n not in DRAWINGS]
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    bad += [s for s in styles if s not in STYLES]
    if bad:
        sys.exit(f"不認得：{'、'.join(bad)}（用 --list 看有哪些）")
    if not lb.hider_diffusion.available():
        sys.exit("這台電腦沒有可用的 NVIDIA 顯示卡，沒辦法跑擴散模型。")

    out_dir = args.out or os.path.join(lb.HERE, "gallery_inbox" if args.overnight else "gallery")
    os.makedirs(out_dir, exist_ok=True)
    rounds = itertools.count() if args.overnight else range(args.rounds)
    jobs = ((n, styles[(i + r * len(names)) % len(styles)]) for r in rounds for i, n in enumerate(names))
    total = "一直做" if args.overnight else f"{args.rounds * len(names)} 題"
    deadline = _deadline(args.until)
    print(f"要做：{total}，一題大約 5–10 分鐘。存到：{out_dir}")
    if deadline:
        print(f"做到 {time.strftime('%m/%d %H:%M', time.localtime(deadline))} 為止")
    print(f"MLLM：{'有（' + lb.ai.provider() + '）' if lb.ai.enabled() else '沒有，用內建規則'}；"
          f"Gemini 上限 {args.max_calls} 次、{args.max_tokens:,} token")
    t_all = time.time()
    done = 0
    for k, (name, style) in enumerate(jobs, 1):
        if deadline and time.time() > deadline:
            print("\n時間到了，停止。")
            break
        if lb.ai.enabled() and (lb.ai.USAGE["calls"] >= args.max_calls or lb.ai.USAGE["tokens"] >= args.max_tokens):
            lb.ai.OFF[0] = True                       # 不再用 Gemini，改用內建規則繼續做
            print("\nGemini 用量到這次的上限，之後改用內建規則、不檢查，資料夾會標「_未檢查」。")
        had_ai = lb.ai.enabled()
        print(f"\n[{k}{'' if args.overnight else '/' + str(args.rounds * len(names))}] {name}・{STYLES[style]}"
              f"（Gemini 已用 {lb.ai.USAGE['calls']} 次、{lb.ai.USAGE['tokens']:,} token）", flush=True)
        t = time.time()
        try:
            best = None
            for attempt in range(max(1, args.tries)):
                with lb.app.test_request_context():   # make_puzzle 出錯時會用 Flask 的 abort
                    out, req = lb.make_puzzle({"strokes": DRAWINGS[name], "label": name, "engine": "diffusion",
                                               "art": {"id": style, "name": STYLES[style], "prompt": ""}})
                bad = [c["difficulty"] for c in out["candidates"]
                       if c["weak"] or (lb.ai.enabled() and not c["verified"])]
                if best is None or len(bad) < len(best[2]):
                    best = (out, req, bad)
                if not bad:
                    break
                print(f"  {'、'.join(bad)} 沒通過檢查" + ("，整題重做" if attempt + 1 < args.tries else ""), flush=True)
            out, req, bad = best
            checked = had_ai and lb.ai.enabled()       # 整題都有 Gemini 檢查
            gid = lb.gallery_save(req, out, out_dir, checked)
            if bad:                                  # 隔天挑的時候看得到哪張沒過
                _mark(out_dir, gid, bad)
            write_review(out_dir)
            done += 1
            print(f"  完成 {gid}，{time.time() - t:.0f} 秒" + (f"（{'、'.join(bad)} 可能不太明顯）" if bad else ""))
        except KeyboardInterrupt:
            print("\n停止。")
            break
        except Exception as e:  # noqa: BLE001  一題失敗就跳過，繼續下一題
            print(f"  失敗：{e}")
    print(f"\n做好 {done} 題，共 {(time.time() - t_all) / 60:.0f} 分鐘；"
          f"Gemini 用了 {lb.ai.USAGE['calls']} 次、{lb.ai.USAGE['tokens']:,} token。")
    if done:
        print(f"看成果：{os.path.join(out_dir, 'review.html')}")


def _deadline(until):
    """'08:00' → 下一次的 08:00（現在已經過了就是明天）。"""
    if not until:
        return None
    h, m = (int(x) for x in until.split(":"))
    now = time.localtime()
    t = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, h, m, 0, 0, 0, -1))
    return t + 86400 if t <= time.time() else t


def _mark(root, gid, bad):
    path = os.path.join(root, gid, "meta.json")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    meta["unverified"] = bad
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def write_review(root):
    """root\\review.html：每題三張圖、紅框標答案，方便隔天挑。"""
    zh = {"easy": "簡單", "medium": "普通", "hard": "困難"}
    rows = []                                          # (題目, 沒檢查, id, html)
    for gid in sorted(os.listdir(root)):
        try:
            with open(os.path.join(root, gid, "meta.json"), encoding="utf-8") as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        bad = set(m.get("unverified") or [])
        cells = []
        for c in m["candidates"]:
            n = c.get("size") or 768
            x, y, w, h = (100 * v / n for v in c["box"])
            cells.append(f'<figure><div class="pic"><img src="{gid}/{c["difficulty"]}.jpg" loading="lazy">'
                         f'<i style="left:{x:.1f}%;top:{y:.1f}%;width:{w:.1f}%;height:{h:.1f}%"></i></div>'
                         f'<figcaption>{zh.get(c["difficulty"], c["difficulty"])}'
                         f'{" <b>⚠ 沒通過檢查</b>" if c["difficulty"] in bad else ""}</figcaption></figure>')
        cells.insert(0, f'<figure><div class="pic draw"><img src="{gid}/drawing.png" loading="lazy"></div>'
                        f'<figcaption>題目的畫</figcaption></figure>')
        tag = "" if m.get("checked", True) else ' <b>（沒經過 Gemini 檢查）</b>'
        rows.append((m.get("label", ""), not m.get("checked", True), gid,
                     f'<section><h2>{html.escape(m.get("label", ""))}・{html.escape(m.get("art_name") or "不指定")}{tag}'
                    f'<small>{gid}</small></h2><div class="row">{"".join(cells)}</div></section>'))
    # 同樣的題目放在一起（照 DRAWINGS 的順序），每組裡有檢查過的排前面
    order = {k: i for i, k in enumerate(DRAWINGS)}
    rows.sort(key=lambda r: (order.get(r[0], len(order)), r[0], r[1], r[2]))
    groups = {}
    for label, _, _, sec in rows:
        groups.setdefault(label, []).append(sec)
    nav = "　".join(f'<a href="#g{i}">{html.escape(k)}（{len(v)}）</a>' for i, (k, v) in enumerate(groups.items()))
    body = "".join(f'<h1 class="grp" id="g{i}">{html.escape(k)}（{len(v)} 題）</h1>' + "".join(v)
                   for i, (k, v) in enumerate(groups.items()))
    page = ("<!doctype html><meta charset=utf-8><title>圖庫候選</title><style>"
            "body{font-family:sans-serif;margin:20px;background:#f6f3ec}h1{margin:0 0 4px}"
            "h1.grp{margin:28px 0 0;padding-top:8px;border-top:3px solid #c9b98f}nav{line-height:1.9}"
            "section{background:#fff;border-radius:10px;padding:10px 14px;margin:12px 0}"
            "h2{font-size:18px;margin:4px 0 8px}h2 small{font-weight:normal;color:#888;margin-left:10px;user-select:all}"
            ".row{display:flex;gap:10px;flex-wrap:wrap}figure{margin:0}.pic{position:relative;width:300px}"
            ".pic img{width:100%;display:block;border-radius:6px}.pic.draw{width:150px;border:1px solid #ddd;border-radius:6px}"
            ".pic i{position:absolute;border:2px solid red;border-radius:4px;opacity:0;transition:.15s}"
            "body.show .pic i,.pic:hover i{opacity:1}figcaption{font-size:14px;margin-top:4px}b{color:#c0392b}"
            "</style><h1>圖庫候選</h1><p>滑鼠移到圖上會顯示答案（紅框）。"
            "<label><input type=checkbox onchange=\"document.body.classList.toggle('show',this.checked)\"> 全部顯示答案</label><br>"
            "想留下的：把那題的資料夾（標題旁的灰字）從這個資料夾搬進 <code>gallery</code> 資料夾。不要的直接刪掉。</p>"
            f"<nav>跳到：{nav}</nav>" + body)
    with open(os.path.join(root, "review.html"), "w", encoding="utf-8") as f:
        f.write(page)


if __name__ == "__main__":
    main()

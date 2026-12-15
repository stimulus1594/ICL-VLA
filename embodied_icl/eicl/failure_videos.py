"""Side-by-side videos of the RoboTwin DPT-probe attempts, to see why the Zero-WAM policy fails.

One video per scene (task, seed):
  * the 4 attempts' head camera, with the acting arm's wrist camera inset, and gripper close/open events;
  * the scripted expert's demonstration of the same seed (its frames are sampled at a different rate, so it is
    a reference for what should happen, not a time-aligned replay);
  * a panel with the acting arm's end-effector height and gripper opening for every attempt and the expert.
An index (index.html, index.md) lists the videos with simple per-attempt diagnostics computed from the
recorded end-effector states (grasp position vs the expert's, number of grasps, lift after the last grasp).

Scenes: for every task, the always-failing scene whose 4 failures repeat most (smallest mean pairwise path
distance, the probe summary's metric), and the mixed scene closest to 2 successes and 2 failures.

Usage:
  source embodied_icl/env.sh
  $PY -m eicl.failure_videos --out $EICL_ROOT/outputs/failure_videos
"""

from __future__ import annotations

import argparse
import collections
import glob
import importlib.util
import itertools
import json
import os
import pathlib

import numpy as np

ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
PROBE = ZW / "outputs/dpt_probe/run1"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
LATIN_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TILE_W, TILE_H, HEADER = 320, 240, 84
COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40)]
GRIP_CLOSED = 0.5  # RoboTwin gripper: 1 open, 0 closed
FPS = 8
ARMS = {"left": (0, 7), "right": (8, 15)}  # state layout: left pose 7 + gripper, right pose 7 + gripper


# ------------------------------------------------------------------------------------------------ text
_fonts = {}


def _font(size, cjk):
    from PIL import ImageFont

    key = (size, cjk)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(CJK_FONT if cjk else LATIN_FONT, size)
    return _fonts[key]


def draw_text(draw, xy, text, size, fill, bg=None):
    """PIL has no font fallback: CJK runs with Droid Sans Fallback, everything else with DejaVu Sans."""
    runs = []
    for ch in text:
        cjk = ord(ch) >= 0x2E80
        if runs and runs[-1][0] == cjk:
            runs[-1][1] += ch
        else:
            runs.append([cjk, ch])
    width = sum(draw.textlength(s, font=_font(size, c)) for c, s in runs)
    x, y = xy
    if bg is not None:
        draw.rectangle([x - 2, y - 1, x + width + 2, y + size + 3], fill=bg)
    for cjk, s in runs:
        draw.text((x, y), s, font=_font(size, cjk), fill=fill)
        x += draw.textlength(s, font=_font(size, cjk))
    return width


# ------------------------------------------------------------------------------------------------ data
def read_mp4(path):
    import cv2

    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    return frames


def decode_jpegs(arr):
    """RoboTwin encodes RGB arrays with cv2.imencode, so cv2.imdecode already returns RGB (checked against the
    attempt's first_frame.png of the same seed)."""
    import cv2

    return [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in arr]


def load_scene(task, seed):
    import h5py

    d = PROBE / task / seed
    attempts = []
    for a in range(4):
        ad = d / f"attempt_{a}"
        meta = json.load(open(ad / "meta.json"))
        attempts.append({
            "success": bool(meta["success"]), "instruction": meta["instruction"], "steps": meta["env_steps"],
            "states": np.load(ad / "trajectory.npz")["states"].astype(np.float64),
            "head": read_mp4(ad / "cam_high.mp4"), "left": read_mp4(ad / "cam_left_wrist.mp4"),
            "right": read_mp4(ad / "cam_right_wrist.mp4"),
        })
    h = h5py.File(sorted(glob.glob(str(d / "expert/data/*.hdf5")))[0], "r")
    ep = h["endpose"]
    states = np.concatenate([ep["left_endpose"][()], ep["left_gripper"][()][:, None],
                             ep["right_endpose"][()], ep["right_gripper"][()][:, None]], axis=1)
    expert = {"states": states, "head": decode_jpegs(h["observation/head_camera/rgb"][()]),
              "left": decode_jpegs(h["observation/left_camera/rgb"][()]),
              "right": decode_jpegs(h["observation/right_camera/rgb"][()])}
    return attempts, expert


def acting_arms(expert_states):
    arms = [a for a, (_, g) in ARMS.items() if expert_states[:, g].min() < GRIP_CLOSED]
    if not arms:  # no grasp: the arm that moves more
        arms = [max(ARMS, key=lambda a: np.ptp(expert_states[:, ARMS[a][0]:ARMS[a][0] + 3], 0).sum())]
    return arms


def grip_events(states, arm):
    g = states[:, ARMS[arm][1]]
    closed = g < GRIP_CLOSED
    ev = []
    for t in range(1, len(g)):
        if closed[t] and not closed[t - 1]:
            ev.append((t, "close"))
        elif not closed[t] and closed[t - 1]:
            ev.append((t, "open"))
    return ev


def diagnose(att, expert, arms):
    """Per-attempt hints from end-effector states. Distances in cm."""
    out = {}
    for arm in arms:
        p0 = ARMS[arm][0]
        ev = grip_events(att["states"], arm)
        closes = [t for t, k in ev if k == "close"]
        ex_closes = [t for t, k in grip_events(expert["states"], arm) if k == "close"]
        r = {"grasps": len(closes)}
        if closes and ex_closes:
            r["grasp_offset_cm"] = float(np.linalg.norm(att["states"][closes[0], p0:p0 + 3] - expert["states"][ex_closes[0], p0:p0 + 3]) * 100)
        if closes:
            t = closes[-1]
            r["lift_after_last_grasp_cm"] = float((att["states"][t:, p0 + 2].max() - att["states"][t, p0 + 2]) * 100)
        r["final_offset_cm"] = float(np.linalg.norm(att["states"][-1, p0:p0 + 3] - expert["states"][-1, p0:p0 + 3]) * 100)
        r["closed_at_end"] = bool(att["states"][-1, ARMS[arm][1]] < GRIP_CLOSED)
        out[arm] = r
    return out


def task_reference(task):
    """Grasp statistics of every attempt of a task, split by outcome: closes per acting arm and first-grasp
    offset from the expert (cm). Used to judge whether a failed attempt's numbers are unusual."""
    import h5py

    ref = {"succ_closes": [], "fail_closes": [], "succ_off": [], "fail_off": []}
    for sd in sorted((PROBE / task).glob("seed_*")):
        if not (sd / "attempt_0").exists():
            continue
        h = h5py.File(sorted(sd.glob("expert/data/*.hdf5"))[0], "r")
        ep = h["endpose"]
        ex = np.concatenate([ep["left_endpose"][()], ep["left_gripper"][()][:, None],
                             ep["right_endpose"][()], ep["right_gripper"][()][:, None]], axis=1)
        for a in range(4):
            ad = sd / f"attempt_{a}"
            st = np.load(ad / "trajectory.npz")["states"]
            ok = json.load(open(ad / "meta.json"))["success"]
            for arm in acting_arms(ex):
                p0 = ARMS[arm][0]
                closes = [t for t, k in grip_events(st, arm) if k == "close"]
                exc = [t for t, k in grip_events(ex, arm) if k == "close"]
                ref["succ_closes" if ok else "fail_closes"].append(len(closes))
                if closes and exc:
                    ref["succ_off" if ok else "fail_off"].append(float(np.linalg.norm(st[closes[0], p0:p0 + 3] - ex[exc[0], p0:p0 + 3]) * 100))
    return {k: (float(np.mean(v)) if v else None) for k, v in ref.items()} | {"n_succ": len(ref["succ_closes"]), "n_fail": len(ref["fail_closes"])}


def hint(diag, success, ref):
    """Flags a failed attempt's grasp numbers that differ from the task's successful attempts."""
    if success:
        return "成功"
    sc = ref["succ_closes"] if ref["succ_closes"] is not None else 1.0
    so = ref["succ_off"] if ref["succ_off"] is not None else 2.0
    parts = []
    for arm, r in diag.items():
        name = {"left": "左臂", "right": "右臂"}[arm]
        if r["grasps"] == 0:
            parts.append(f"{name}夹爪始终没闭合")
            continue
        if r.get("grasp_offset_cm") is not None and r["grasp_offset_cm"] > max(4.0, 2 * so):
            parts.append(f"{name}第一次抓的位置离专家 {r['grasp_offset_cm']:.1f} cm（成功的尝试平均 {so:.1f} cm）")
        if r["grasps"] >= round(sc) + 1:
            parts.append(f"{name}夹爪闭合了 {r['grasps']} 次（成功的尝试平均 {sc:.1f} 次），前面的抓取没成")
        if r.get("lift_after_last_grasp_cm", 99) < 2:
            parts.append(f"{name}最后一次抓之后几乎没抬起（{r['lift_after_last_grasp_cm']:.1f} cm）")
    return "；".join(parts) if parts else "抓取次数、位置和抬升都和成功的尝试差不多，问题在后段（看视频）"


# ------------------------------------------------------------------------------------------------ rendering
def plot_panel(attempts, expert, arms):
    """Static plot (end-effector height and gripper of the first acting arm) and a frame -> x-pixel map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(CJK_FONT)
    plt.rcParams["font.family"] = ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()]
    arm = arms[0]
    p0, gi = ARMS[arm]
    n = max(max(len(a["states"]) for a in attempts), len(expert["states"]))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(TILE_W / 100, TILE_H / 100), dpi=100, sharex=True)
    for k, a in enumerate(attempts):
        c = np.array(COLORS[k]) / 255
        ax1.plot(a["states"][:, p0 + 2] * 100, color=c, lw=1.1)
        ax2.plot(a["states"][:, gi], color=c, lw=1.1)
    ax1.plot(expert["states"][:, p0 + 2] * 100, color="k", lw=1.2, ls="--")
    ax2.plot(expert["states"][:, gi], color="k", lw=1.2, ls="--")
    ax1.set_ylabel("高度 cm", fontsize=6)
    ax2.set_ylabel("夹爪", fontsize=6)
    ax2.set_xlabel("帧（专家按自己的帧号）", fontsize=6)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=5)
        ax.set_xlim(0, n)
    ax1.set_title(f"{'左' if arm == 'left' else '右'}臂：彩色=尝试 1–4，黑虚线=专家", fontsize=6.5)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.88, bottom=0.17, hspace=0.15)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    bb = ax1.get_window_extent()
    x0, x1 = bb.x0, bb.x1
    y_top, y_bot = TILE_H - ax1.get_window_extent().y1, TILE_H - ax2.get_window_extent().y0
    plt.close(fig)
    return img, (lambda t: int(x0 + (x1 - x0) * t / n)), (int(y_top), int(y_bot))


def tile(frame, inset, label, label_color, status_lines):
    from PIL import Image, ImageDraw

    im = Image.fromarray(frame).resize((TILE_W, TILE_H))
    if inset is not None:
        w, h = 112, 84
        im.paste(Image.fromarray(inset).resize((w, h)), (TILE_W - w - 2, TILE_H - h - 2))
    d = ImageDraw.Draw(im)
    draw_text(d, (4, 3), label, 14, label_color, bg=(0, 0, 0))
    for i, (s, col) in enumerate(status_lines):
        draw_text(d, (4, TILE_H - 20 - 18 * (len(status_lines) - 1 - i)), s, 12, col, bg=(0, 0, 0))
    return im


def render_scene(task, seed, kind, note, out_dir):
    import av
    from PIL import Image, ImageDraw

    attempts, expert = load_scene(task, seed)
    arms = acting_arms(expert["states"])
    diags = [diagnose(a, expert, arms) for a in attempts]
    ref = task_reference(task)
    hints = [hint(dg, a["success"], ref) for dg, a in zip(diags, attempts)]
    panel, xpix, (ytop, ybot) = plot_panel(attempts, expert, arms)
    n_frames = max(max(len(a["head"]) for a in attempts), len(expert["head"])) + 6
    events = [{t: k for arm in arms for t, k in grip_events(a["states"], arm)} for a in attempts]
    inset_arm = arms[0]

    path = out_dir / f"{task}__{seed}__{kind}.mp4"
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=FPS)
    stream.width, stream.height, stream.pix_fmt = 3 * TILE_W, 2 * TILE_H + HEADER, "yuv420p"
    stream.options = {"crf": "23"}
    instr = attempts[0]["instruction"]
    for t in range(n_frames):
        canvas = Image.new("RGB", (3 * TILE_W, 2 * TILE_H + HEADER), (20, 20, 20))
        d = ImageDraw.Draw(canvas)
        outcome = "  ".join(f"{k + 1}{'✓' if a['success'] else '✗'}" for k, a in enumerate(attempts))
        draw_text(d, (6, 4), f"{task}  {seed}    尝试结果：{outcome}", 15, (255, 255, 255))
        draw_text(d, (6, 25), note, 12, (255, 220, 120))
        draw_text(d, (6, 44), f"指令：{instr[:120]}", 12, (200, 200, 200))
        draw_text(d, (6, 63), f"每格右下小图是{'左' if inset_arm == 'left' else '右'}臂腕部相机；黄字“夹爪闭合/张开”是夹爪事件；专家的帧率不同，只作参考", 11, (170, 170, 170))
        for k, a in enumerate(attempts):
            i = min(t, len(a["head"]) - 1)
            ended = t >= len(a["head"])
            g = a["states"][min(i, len(a["states"]) - 1), ARMS[inset_arm][1]]
            recent = [events[k][j] for j in range(max(0, i - 3), i + 1) if j in events[k]]
            lines = [(f"帧 {i}  夹爪 {'闭' if g < GRIP_CLOSED else '开'} ({g:.2f})", (230, 230, 230))]
            if recent:
                lines.append(("夹爪闭合" if recent[-1] == "close" else "夹爪张开", (255, 220, 0)))
            if ended:
                lines.append(("（已结束）", (180, 180, 180)))
            label = f"尝试 {k + 1} · {'成功' if a['success'] else '失败'}"
            im = tile(a["head"][i], a[inset_arm][min(i, len(a[inset_arm]) - 1)], label,
                      (120, 255, 120) if a["success"] else (255, 110, 110), lines)
            col, row = (k % 2, k // 2)
            canvas.paste(im, (col * TILE_W, HEADER + row * TILE_H))
            d.rectangle([col * TILE_W, HEADER + row * TILE_H, col * TILE_W + TILE_W - 1, HEADER + row * TILE_H + TILE_H - 1],
                        outline=COLORS[k], width=2)
        j = min(t, len(expert["head"]) - 1)
        canvas.paste(tile(expert["head"][j], expert[inset_arm][j], "专家（脚本规划，参考）", (255, 255, 255),
                          [(f"帧 {j}", (230, 230, 230))]), (2 * TILE_W, HEADER))
        pan = Image.fromarray(panel)
        pd = ImageDraw.Draw(pan)
        x = xpix(t)
        pd.line([(x, ytop), (x, ybot)], fill=(120, 120, 120), width=1)
        canvas.paste(pan, (2 * TILE_W, HEADER + TILE_H))
        for packet in stream.encode(av.VideoFrame.from_image(canvas)):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return path, arms, diags, hints, attempts


# ------------------------------------------------------------------------------------------------ selection
def select_scenes(all_fail=False):
    spec = importlib.util.spec_from_file_location("attempt_record", ZW / "Zero-WAM/evaluation/robotwin/attempt_record.py")
    ar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ar)
    res = collections.defaultdict(dict)
    for m in glob.glob(str(PROBE / "*/seed_*/attempt_*/meta.json")):
        p = pathlib.Path(m)
        res[(p.parts[-4], p.parts[-3])][int(p.parts[-2].split("_")[1])] = (bool(json.load(open(m))["success"]), p.parent)
    picks = []
    for task in sorted({t for t, _ in res}):
        scenes = {s: v for (t, s), v in res.items() if t == task}
        fail = []
        for s, v in scenes.items():
            if not any(v[a][0] for a in range(4)):
                st = [np.load(v[a][1] / "trajectory.npz")["states"] for a in range(4)]
                fail.append((np.mean([ar.path_distance(x, y) for x, y in itertools.combinations(st, 2)]) * 100, s))
        if fail and all_fail:
            for dist, s in sorted(fail):
                picks.append((task, s, "always_fail", f"4 次都失败，4 次失败轨迹平均相距 {dist:.1f} cm（本任务 {len(fail)} 个这样的场景之一）"))
        elif fail:
            dist, s = min(fail)
            picks.append((task, s, "always_fail", f"4 次都失败，4 次失败轨迹平均相距 {dist:.1f} cm（本任务 {len(fail)} 个这样的场景里最重复的）"))
        mixed = [(abs(sum(v[a][0] for a in range(4)) - 2), s) for s, v in scenes.items() if 0 < sum(v[a][0] for a in range(4)) < 4]
        if mixed:
            _, s = min(mixed)
            k = sum(scenes[s][a][0] for a in range(4))
            picks.append((task, s, "mixed", f"时成时败：成功 {k} 次、失败 {4 - k} 次"))
    return picks


def keyframe_sheet(task, seed, kind, out_dir, max_cols=7):
    """One row per attempt and one for the expert: the head-camera frame at every gripper event of the acting
    arm(s), then the last frame. A quick look without playing the video."""
    from PIL import Image, ImageDraw

    attempts, expert = load_scene(task, seed)
    arms = acting_arms(expert["states"])
    w, h, lab = 192, 144, 18
    rows = []
    for name, run, ok in [(f"尝试 {k + 1}", a, a["success"]) for k, a in enumerate(attempts)] + [("专家", expert, True)]:
        ev = sorted({(t, f"{'左' if arm == 'left' else '右'}爪{'闭合' if kind_ == 'close' else '张开'}") for arm in arms
                     for t, kind_ in grip_events(run["states"], arm)})
        ev = ev[: max_cols - 1] + [(len(run["head"]) - 1, "最后一帧")]
        rows.append((name, ok, ev, run))
    sheet = Image.new("RGB", (110 + max_cols * w, len(rows) * (h + lab) + 4), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for r, (name, ok, ev, run) in enumerate(rows):
        y = r * (h + lab) + 2
        draw_text(d, (4, y + h // 2), f"{name}{'' if name == '专家' else (' 成功' if ok else ' 失败')}", 14,
                  (0, 0, 0) if name == "专家" else ((20, 140, 20) if ok else (200, 30, 30)))
        for c, (t, what) in enumerate(ev):
            t = min(t, len(run["head"]) - 1)
            sheet.paste(Image.fromarray(run["head"][t]).resize((w, h)), (110 + c * w, y + lab))
            draw_text(d, (112 + c * w, y + 1), f"帧 {t} {what}", 12, (0, 0, 0))
    path = out_dir / f"{task}__{seed}__{kind}_keyframes.png"
    sheet.save(path)
    return path


def overview_sheets(out_dir, per_image=2, scale=0.72):
    """Stack the keyframe sheets of the always-failing scenes, per_image at a time, with a title per scene."""
    from PIL import Image, ImageDraw

    rows = [r for r in json.loads((out_dir / "index.json").read_text()) if r["kind"] == "always_fail"]
    paths = []
    for i in range(0, len(rows), per_image):
        group = rows[i:i + per_image]
        ims = [Image.open(out_dir / r["keyframes"]) for r in group]
        ims = [im.resize((int(im.width * scale), int(im.height * scale))) for im in ims]
        W, title = max(im.width for im in ims), 26
        sheet = Image.new("RGB", (W, sum(im.height + title for im in ims)), (255, 255, 255))
        d, y = ImageDraw.Draw(sheet), 0
        for r, im in zip(group, ims):
            d.rectangle([0, y, W, y + title - 2], fill=(235, 235, 235))
            draw_text(d, (6, y + 4), f"{r['task']}  {r['seed']}  ·  {r['note']}", 14, (0, 0, 0))
            sheet.paste(im, (0, y + title))
            y += im.height + title
        p = out_dir / f"overview_{i // per_image + 1:02d}.png"
        sheet.save(p)
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--index_only", action="store_true", help="rewrite index.md/html from index.json")
    ap.add_argument("--all_fail", action="store_true", help="every always-failing scene, not only the most repeated one")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.index_only:
        write_index(json.loads((out / "index.json").read_text()), out)
        return
    rows = []
    for task, seed, kind, note in select_scenes(args.all_fail):
        if args.tasks and task not in args.tasks:
            continue
        path, arms, diags, hints, attempts = render_scene(task, seed, kind, note, out)
        sheet = keyframe_sheet(task, seed, kind, out)
        rows.append({"task": task, "seed": seed, "kind": kind, "note": note, "video": path.name, "keyframes": sheet.name, "arms": arms,
                     "instruction": attempts[0]["instruction"],
                     "attempts": [{"success": a["success"], "hint": h, "diag": dg} for a, h, dg in zip(attempts, hints, diags)]})
        print("wrote", path.name, flush=True)
    (out / "index.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    write_index(rows, out)


def load_manual_labels(out):
    """Per-attempt labels written by hand after watching the videos (always_fail_labels.json, if present)."""
    p = pathlib.Path(out) / "always_fail_labels.json"
    if not p.exists():
        return {}
    lab = json.loads(p.read_text())
    names = lab["label_short"]
    return {(s["task"], s["seed"], a["attempt"]): f"【{names[a['label']]}】{a['note']}" for s in lab["scenes"] for a in s["attempts"]}


def write_index(rows, out):
    manual = load_manual_labels(out)
    md = ["# RoboTwin 探针：失败可视化", "",
          "Zero-WAM 官方模型，每个场景同一初始状态独立试 4 次。每个视频：左边 2×2 是 4 次尝试的头部相机（右下小图是腕部相机），"
          "右上是脚本专家的示范（帧率不同，只作参考），右下是末端高度和夹爪开合曲线。"
          "表里的“人工标注”是逐次看视频后的判断（只标了每次都失败的场景，定义和统计见同目录的 README.md）；"
          "“自动提示”由末端轨迹算出，只是线索，有的不对。", ""]
    html = ["<html><head><meta charset='utf-8'><title>失败可视化</title><style>body{font-family:sans-serif;margin:20px}"
            "td,th{border:1px solid #ccc;padding:3px 6px;font-size:13px}table{border-collapse:collapse}video{max-width:100%}</style></head><body>",
            f"<h2>RoboTwin 探针：失败可视化</h2><p>{md[2]}</p>"]
    html.append("<h3>各任务的抓取统计（全部 10 个场景 × 4 次）</h3><table><tr><th>任务</th><th>成功的尝试：每只手臂夹爪闭合次数</th>"
                "<th>失败的尝试</th><th>第一次抓的位置离专家（成功 / 失败，cm）</th></tr>")
    for task in sorted({r["task"] for r in rows}):
        ref = task_reference(task)
        f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
        html.append(f"<tr><td>{task}</td><td>{f(ref['succ_closes'])}（{ref['n_succ']} 个样本）</td><td>{f(ref['fail_closes'])}（{ref['n_fail']} 个样本）</td>"
                    f"<td>{f(ref['succ_off'])} / {f(ref['fail_off'])}</td></tr>")
    html.append("</table>")
    md += ["## 各任务的抓取统计（全部 10 个场景 × 4 次）", "",
           "| 任务 | 成功的尝试：每只手臂夹爪闭合次数 | 失败的尝试 | 第一次抓的位置离专家（成功 / 失败，cm） |", "|---|---|---|---|"]
    for task in sorted({r["task"] for r in rows}):
        ref = task_reference(task)
        f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
        md.append(f"| {task} | {f(ref['succ_closes'])}（{ref['n_succ']} 个样本） | {f(ref['fail_closes'])}（{ref['n_fail']} 个样本） | {f(ref['succ_off'])} / {f(ref['fail_off'])} |")
    md.append("")
    for task in sorted({r["task"] for r in rows}):
        md += [f"## {task}", ""]
        html.append(f"<h3>{task}</h3>")
        for r in [x for x in rows if x["task"] == task]:
            md += [f"**{r['seed']}**：{r['note']}。指令：{r['instruction']}", "",
                   f"视频：[{r['video']}]({r['video']})　关键帧：[{r['keyframes']}]({r['keyframes']})", "",
                   "| 尝试 | 结果 | 人工标注 | 自动提示 |", "|---|---|---|---|"]
            md += [f"| {k + 1} | {'成功' if a['success'] else '失败'} | {manual.get((task, r['seed'], k + 1), '-')} | {a['hint']} |"
                   for k, a in enumerate(r["attempts"])]
            md.append("")
            html.append(f"<p><b>{r['seed']}</b>：{r['note']}。指令：{r['instruction']}</p>"
                        f"<video controls loop src='{r['video']}'></video><br><img src='{r['keyframes']}' style='max-width:100%'>"
                        "<table><tr><th>尝试</th><th>结果</th><th>人工标注</th><th>自动提示</th></tr>")
            html += [f"<tr><td>{k + 1}</td><td>{'成功' if a['success'] else '失败'}</td><td>{manual.get((task, r['seed'], k + 1), '-')}</td>"
                     f"<td>{a['hint']}</td></tr>" for k, a in enumerate(r["attempts"])]
            html.append("</table>")
    html.append("</body></html>")
    (out / "index.md").write_text("\n".join(md))
    (out / "index.html").write_text("\n".join(html))


if __name__ == "__main__":
    main()

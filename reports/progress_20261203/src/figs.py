"""Figures of the progress report, all drawn from numbers.json (collect.py)."""

from __future__ import annotations

import datetime as dt

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

import common as C  # noqa: E402

font_manager.fontManager.addfont(C.CJK_FONT)
plt.rcParams.update({
    "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=C.CJK_FONT).get_name()],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
})

STATUS = {"done": ("完成", C.C_DONE), "run": ("进行中", C.C_RUN), "wait": ("等待", C.C_WAIT), "fail": ("没达标", C.C_FAIL),
          "decide": ("待你决定", C.C_WAIT), "plan": ("计划", C.C_PLAN), "idle": ("空闲", C.C_GREY)}


def save(fig, name: str) -> str:
    C.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"figures/{name}"


def T(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def hm(s: str) -> str:
    t = T(s)
    return t.strftime("%H:%M") if t.date() == dt.date(2026, 12, 3) else t.strftime("%m-%d %H:%M")


def pct(k, n, d=0) -> str:
    return f"{100 * k / n:.{d}f}%"


# ---------------------------------------------------------------------------------------------------- 1. dashboard
def cards(n: dict) -> list[tuple[str, str, list[tuple[str, str, list[str], str]]]]:
    d, h, r, cp, lat, e71, cr = (n["diagnosis"], n["heldout"], n["runs"], n["cappro"], n["latent"], n["e71"],
                                 n["critic"]["rows"])
    held = d["held"]
    off = d["official_runs_none"]
    lay = h["layout"]
    fin, fin_np = lay["rl_mate_held_shf"], lay["rl_mate_held_shf_np"]
    nov = h["novel"]
    ev = cp["eval"]
    hsum = lambda m: sum(ev[m][t]["k"] for t in ("S1", "S2", "O1", "O2"))  # noqa: E731
    tests = cp["tests"]
    e04 = lat["e04_l90"]
    cond = [c["rate"] for c in e04["conditional"][1:]]
    l1 = [v["k"] / v["n"] for g in lat["l1_expert"].values() for v in g.values()]
    l2 = lat["l2_pooled"]
    comp = lat["l2_compensated"]["45"]
    rep = e71["replay"]
    s0 = e71["step0"]
    cr_ = {x["label"]: x for x in cr}
    sub = n["subtasks"]
    e51 = n["e51"]
    eta71 = max(r["e71_h"]["eta_utc"], r["e71_nh"]["eta_utc"])
    s43 = r.get("rl_mate_held_shf_s43") or {}
    nc = r["cappro_l36_nocap"]
    stg = r["cappro_l36"].get("pipeline_stages", {})
    idle = [f"d9r42（{(e51.get('done_utc') or '')[11:16]} 起）"]
    if stg.get("nhat_nocap:done"):
        idle.append(f"r5hcz（{stg['nhat_nocap:done'][11:16]} 起）")
    if nc.get("eval_done_utc"):
        idle.append(f"p5wsv（{nc['eval_done_utc'][11:16]} 起）")
    A = [
        ("ContextFlow 在新任务上靠重放", "done", [
            f"复现的 CF* {held['cf_a2']['none']['k']}/200，开环执行示范动作 {held['replay_open']['none']['k']}/200",
            f"官方权重 3 个 run：{'、'.join(str(v['k']) for v in off.values())}（/200）",
            f"目标挪 10 cm：CF* {held['cf_a2']['shift10']['k']}/200；交换位置：{held['cf_a2']['swap']['k']}/100"],
         "已写进 relayout 论文草稿"),
        ("只改配对规则就不再重放", "done", [
            f"训练任务挪 10 cm：耦合配对 {d['train_shift10']['rl_cpl']['k']}/100 → 解耦配对 {d['train_shift10']['rl_dec']['k']}/100",
            "耦合：示范和目标同一种摆放；解耦：摆放不同",
            "目标帧、数据、步数、配方都一样，只换了配对"],
         "下一个问题：留出任务"),
        ("留出任务（relayout 最终检查点）", "run", [
            f"4 个留出任务：不动 {fin['held/none']['k']}/200（CF* {held['cf_a2']['none']['k']}），"
            f"挪 10 cm {fin['held/shift10']['k']}/200（CF* {held['cf_a2']['shift10']['k']}）",
            f"交换位置 {fin['held/swap']['k']}/100；新物体 N1–N3 {nov['rl_mate_held_shf']['none']['k']}/150",
            f"代价：训练任务降到 {fin['train/none']['k']}/100（rl_dec {lay['rl_dec']['train/none']['k']}/100）"],
         f"按规则自动训种子 43，约 {hm(s43['eta_utc'])} 训完" if s43.get("eta_utc") else "种子 43 待训"),
        ("CapPro 复现（人手视频）", "done", [
            f"留出任务 h1 {tests['h1 对 LoRA']['a']}/200：LoRA {tests['h1 对 LoRA']['b']}/200（p = {tests['h1 对 LoRA']['p']:.2f}），"
            f"B0 {tests['h1 对 B0']['b']}/200（p = {tests['h1 对 B0']['p']:.2f}）",
            f"换成配对任务的视频 {tests['h1（本任务视频）对 h3（配对任务视频）']['b']}/200（p = "
            f"{tests['h1（本任务视频）对 h3（配对任务视频）']['p']:.2f}）；屏蔽视频 {tests['h1 对 h2（屏蔽视频）']['b']}/200",
            "只在 S2 上高过两个基线；S1、O1、O2 都是 0"],
         (f"T2 去掉字幕损失：h1 {tests['CapPro h1 对 nocap h1']['b']}/200（对 CapPro p = {tests['CapPro h1 对 nocap h1']['p']:.2f}）"
          if "CapPro h1 对 nocap h1" in tests else f"去字幕损失的对照约 {hm(nc.get('end_utc') or nc['eta_utc'])} 训完，再评测")),
    ]
    rates = e51.get("rates", {})
    tr = e51.get("theta", {}).get("train", [])
    B = [
        ("E0.4：普通任务上重试有多少空间", "done", [
            f"B0 独立重试 4 次累计 {100 * e04['cumulative'][3]:.1f}%",
            "前面都失败后这一次成功：" + " / ".join(f"{100 * c:.1f}%" for c in cond),
            f"时成时败的场景 {e04['scene_classes']['mixed']}/300"],
         "这 10 个任务交给 E7.1"),
        ("E5.0：LIBERO-Latent 成立", "done", [
            f"L1 专家（给真实指令）{100 * min(l1):.0f}–{100 * max(l1):.0f}%",
            f"L2 旋转 30°：B0 {pct(l2['30']['k'], l2['30']['n'])}；补偿专家 {pct(comp['k'], comp['n'])}",
            "空指令的 B0 不会在候选间均匀猜（bowl 组 46/50 去盘子）"],
         "E5.1 的数据已经备好"),
        ("E7.1：普通任务上带历史重试", "run", [
            f"数据：{rep['ok']}/{rep['attempts']} 次重放和保存的状态逐位相同，{e71['size_GB']:.1f} GB",
            f"空上下文的新模型 = B0（损失 {s0['loss_e71']:.4f} 对 {s0['loss_b0']:.4f}）",
            (f"训练完了：H {hm(r['e71_h']['end_utc'])}、NH {hm(r['e71_nh']['end_utc'])}" if r["e71_h"].get("finished") and r["e71_nh"].get("finished")
             else f"训练 H {100 * r['e71_h']['fraction']:.0f}%、NH {100 * r['e71_nh']['fraction']:.0f}%，约 {hm(eta71)} 训完")],
         f"之后探针、30 个评测格子、报告，约 {hm(plus(eta71, 3))}"),
        ("E5.1 数据准备（d9r42）", "done" if e51.get("checks_ok") else "run", [
            f"训练角度按规则定为 {'、'.join(f'{a}°' for a in tr)}；第 1 次尝试和 E5.0 逐个相同",
            "B0 不补偿（第 1 次）：" + " / ".join(f"{a}° {pct(v['b0_first']['k'], v['b0_first']['n'])}" for a, v in rates.items()),
            "补偿专家 " + " / ".join(pct(v["expert_all"]["k"], v["expert_all"]["n"], 1) for v in rates.values()) +
            "；L1 专家 69–70/70"],
         f"{(e51.get('done_utc') or '')[11:16]} 完成；d9r42 之后一直空着"),
    ]
    TL = [
        ("critic 第一版", "fail", [
            f"见过的任务：F1 {cr_['见过的任务：子目标边界 F1（±10 步）']['value']:.3f}，AUC {cr_['见过的任务：成败 AUC']['value']:.3f}",
            f"没见过：F1 {cr_['没见过的任务：子目标边界 F1（±10 步）']['value']:.3f}（要 ≥ 0.7），"
            f"AUC {cr_['没见过的任务：成败 AUC']['value']:.3f}（要 ≥ 0.8）",
            "和直接用 SigLIP 特征差不多"],
         "按计划 G1 的退路：B 线先用仿真真值"),
        ("LIBERO 子任务标签", "done", [
            f"{sub['tasks']} 个任务、{sub['demos']:,} 条示范，有图文报告",
            f"抓取复查：误抓从报告里的 {sub['false_grasps_in_report']} 条改成 {sub['false_grasps_after_check']} 条（未更新进报告）",
            "抓取规则的改法已测好，没应用"],
         "等你决定改不改"),
        ("待你决定", "decide", [
            f"空着：{'、'.join(idle)}",
            "可做：E5.1 训练 / relayout 交换组版本 / StellaVLA",
            "CapPro 收不收尾；子任务报告改正；论文定位"],
         f"第 1 条最急：{len(idle)} 台机器在空等"),
    ]
    return [("A 线：从示范里读任务", C.LINE_A, A), ("B 线：多次尝试用上历史", C.LINE_B, B), ("工具和待你决定", C.LINE_T, TL)]


def plus(s: str, hours: float) -> str:
    return (dt.datetime.fromisoformat(s) + dt.timedelta(hours=hours)).isoformat(sep=" ")


def fig_dashboard(n: dict) -> str:
    cols = cards(n)
    fig = plt.figure(figsize=(16, 10.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.text(1, 98.3, f"整体进度一页看（{n['generated_at_utc'][:16]} UTC）", fontsize=17, weight="bold", va="top")
    legend = [Patch(color=STATUS[k][1], label=STATUS[k][0]) for k in ("done", "run", "fail", "decide")]
    ax.legend(handles=legend, loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=4, frameon=False, fontsize=10)
    W, gap, top = 31.6, 1.2, 92.5
    for ci, (title, color, items) in enumerate(cols):
        x0 = 1 + ci * (W + gap)
        ax.add_patch(FancyBboxPatch((x0, top - 3.2), W, 3.4, boxstyle="round,pad=0.2,rounding_size=0.6", fc=color, ec="none"))
        ax.text(x0 + W / 2, top - 1.5, title, ha="center", va="center", color="white", fontsize=12.5, weight="bold")
        h = 20.0 if len(items) == 4 else 26.5
        for i, (name, st, lines, nxt) in enumerate(items):
            y1 = top - 4.6 - i * (h + 1.3)
            y0 = y1 - h
            lab, scol = STATUS[st]
            ax.add_patch(FancyBboxPatch((x0, y0), W, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc="#fbfbfb",
                                        ec=scol, lw=2.0))
            ax.add_patch(FancyBboxPatch((x0, y0), 1.0, h, boxstyle="square,pad=0", fc=scol, ec="none"))
            ax.text(x0 + 2.0, y1 - 1.6, name, fontsize=11.5, weight="bold", va="top")
            ax.add_patch(FancyBboxPatch((x0 + W - 8.0, y1 - 3.6), 7.2, 2.6, boxstyle="round,pad=0.15,rounding_size=0.9",
                                        fc=scol, ec="none"))
            ax.text(x0 + W - 4.4, y1 - 2.3, lab, ha="center", va="center", color="white", fontsize=9.5, weight="bold")
            ystep = 3.55 if h < 25 else 4.6
            for j, line in enumerate(lines):
                ax.text(x0 + 2.0, y1 - 5.6 - j * ystep, "• " + line, fontsize=9.3, va="top", color="#222")
            ax.text(x0 + 2.0, y0 + 1.2, "→ " + nxt, fontsize=9.0, va="bottom", color="#555", style="italic")
    return save(fig, "fig01_dashboard.png")


# ---------------------------------------------------------------------------------------------------- 2. Gantt
MACHINES = ["psnzm", "d9r42", "r5hcz", "p5wsv", "xl5lq 卡 0–3", "xl5lq 卡 4–7"]
MACHINE_WHAT = {"psnzm": "E7.1", "d9r42": "CapPro 对照 → E5.1 数据", "r5hcz": "CapPro", "p5wsv": "CapPro 对照",
                "xl5lq 卡 0–3": "relayout", "xl5lq 卡 4–7": "relayout"}


def fig_gantt(n: dict) -> str:
    now = T(n["generated_at_utc"])
    t0 = (now - dt.timedelta(hours=20)).replace(minute=0, second=0)
    t1 = t0 + dt.timedelta(hours=33)
    fig, ax = plt.subplots(figsize=(16, 5.6))
    for ev in n["events"]:
        y = len(MACHINES) - 1 - MACHINES.index(ev["machine"])
        s, e = max(T(ev["start"]), t0), min(T(ev["end"]), t1)
        if e <= s:
            continue
        st = ev["status"]
        col = STATUS[st][1]
        def bar(a, b, **kw):
            ax.barh(y, (b - a).total_seconds() / 86400, left=mdates.date2num(a), height=0.6, **kw)
        if st == "run" and s < now < e:
            bar(s, now, color=col, ec="white")
            bar(now, e, color=C.C_PLAN, ec=col, hatch="///", lw=0.8)
        elif st in ("plan", "decide"):
            bar(s, e, color="#eef2f8" if st == "plan" else "#fdf1dc", ec=col if st == "decide" else "#8aa0c0",
                hatch="///" if st == "plan" else "xx", lw=1.0)
        else:
            bar(s, e, color=col, ec="white", alpha=0.95 if st != "idle" else 0.6)
        mid = s + (e - s) / 2
        if (e - s) > dt.timedelta(hours=0.95):
            solid = st in ("done", "wait") or (st == "run" and now - s > dt.timedelta(hours=1.5))
            # left-aligned at the start of the bar so that a label never runs into the previous segment
            ax.text(mdates.date2num(s + dt.timedelta(minutes=8)), y, ev["label"], ha="left", va="center", fontsize=8.2,
                    color="white" if solid else "#1a1a1a", weight="bold" if st in ("run", "decide") else None,
                    clip_on=True)
        del mid
    ax.axvline(mdates.date2num(now), color=C.C_FAIL, lw=1.6)
    ax.text(mdates.date2num(now), len(MACHINES) - 0.35, f" 现在 {now:%m-%d %H:%M}", color=C.C_FAIL, fontsize=9.5, weight="bold",
            va="bottom")
    ax.set_yticks(range(len(MACHINES)), [f"{m}\n{MACHINE_WHAT[m]}" for m in reversed(MACHINES)], fontsize=9)
    ax.set_xlim(mdates.date2num(t0), mdates.date2num(t1))
    ax.set_ylim(-0.6, len(MACHINES) - 0.1)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("各机器在做什么（UTC；实心 = 已发生，斜线 = 预计，交叉线 = 待你决定）", loc="left")
    legend = [Patch(color=C.C_DONE, label="完成"), Patch(color=C.C_RUN, label="进行中"), Patch(color=C.C_WAIT, label="等回复"),
              Patch(color=C.C_GREY, alpha=0.6, label="空闲"), Patch(fc="#eef2f8", ec="#8aa0c0", hatch="///", label="预计"),
              Patch(fc="#fdf1dc", ec=C.C_WAIT, hatch="xx", label="待你决定")]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=6, frameon=False)
    return save(fig, "fig02_gantt.png")


# ---------------------------------------------------------------------------------------------------- 3. gates
def fig_gates(n: dict) -> str:
    now = T(n["generated_at_utc"])
    status = {"G1": ("部分没过", C.C_WAIT, "LIBERO-Latent ✓  E0.4 ✓\ncritic 没见过的任务 ✗\n→ B 先用仿真真值"),
              "G2": ("数据已好", C.C_WAIT, "E5.1 数据 12-03 19:30 备好\n训练的任务书还没写"),
              "G3": ("没开始", C.C_FAIL, "计划的 E2.1、E3.1 还没训练\nA 线现在是 relayout、CapPro"),
              "G4": ("在跑", C.C_RUN, "E7.1 第一版训练快完\n12-04 早上出报告"),
              "摘要": ("", C.LINE_T, ""), "全文": ("", C.LINE_T, "")}
    fig, ax = plt.subplots(figsize=(16, 3.9))
    t0, t1 = dt.datetime(2026, 12, 1), dt.datetime(2027, 1, 25)
    ax.plot([mdates.date2num(t0), mdates.date2num(t1)], [0, 0], color="#999", lw=2, zorder=1)
    ax.plot([mdates.date2num(t0), mdates.date2num(now)], [0, 0], color=C.C_RUN, lw=5, zorder=2)
    for i, g in enumerate(n["gates"]):
        d = dt.datetime.fromisoformat(g["date"])
        lab, col, txt = status[g["name"]]
        x = mdates.date2num(d)
        ax.scatter([x], [0], s=170, color=col, zorder=3, edgecolor="white", lw=1.5)
        up = i % 2 == 0
        y = 0.55 if up else -0.55
        ax.annotate("", (x, 0.08 if up else -0.08), (x, y * 0.72), arrowprops=dict(arrowstyle="-", color="#aaa"))
        head = f"{g['name']}  {d:%m-%d}" + (f"  [{lab}]" if lab else "")
        ax.text(x, y, head + "\n" + g["what"] + ("\n" + txt if txt else ""), ha="center", va="bottom" if up else "top",
                fontsize=8.6, color="#222", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=1.4))
    ax.scatter([mdates.date2num(now)], [0], marker="v", s=160, color=C.C_FAIL, zorder=4)
    ax.text(mdates.date2num(now), 0.17, f"今天 {now:%m-%d}", color=C.C_FAIL, ha="center", fontsize=9.5, weight="bold")
    left = (dt.datetime(2027, 1, 14) - now).days
    ax.text(mdates.date2num(t1), -1.95, f"离摘要截止还有约 {left} 天", ha="right", fontsize=10, weight="bold", color=C.C_FAIL)
    ax.set_xlim(mdates.date2num(t0), mdates.date2num(t1))
    ax.set_ylim(-2.05, 2.05)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 22, 29]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_title("决策点和截止日期（计划第 10 节）", loc="left")
    return save(fig, "fig03_gates.png")


# ---------------------------------------------------------------------------------------------------- 4. replay diagnosis
def fig_replay(n: dict) -> str:
    d = n["diagnosis"]
    models = [("replay_open", "开环执行示范动作\n（不用模型）", "#9e9e9e"), ("official", "ContextFlow 官方权重\n（3 个 run 合计）", "#4c72b0"),
              ("cf_a2", "CF*（复现）", "#8fb3de"), ("cf_a2_demo_siglip", "CF*+DS\n（示范单独编码）", "#b39ddb"),
              ("vid_a_robot", "V-R\n（示范只有画面）", "#f2b880"), ("b1", "B1\n（用示范微调）", "#55a868")]
    conds = [("none", "不动"), ("shift10", "目标挪 10 cm"), ("swap", "和别的物体交换")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [3.1, 1]})
    ax = axes[0]
    w = 0.8 / len(models)
    for i, (m, lab, col) in enumerate(models):
        v = [100 * d["held"][m][p]["k"] / d["held"][m][p]["n"] for p, _ in conds]
        xs = np.arange(3) + (i - (len(models) - 1) / 2) * w
        ax.bar(xs, v, w * 0.95, color=col, label=lab)
        for x, y in zip(xs, v):
            ax.text(x, y + 1.2, f"{y:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(3), [c for _, c in conds], fontsize=10)
    ax.set_ylabel("留出任务成功率（%）")
    ax.set_ylim(0, 100)
    ax.legend(ncol=3, frameon=False, fontsize=8.3, loc="upper right")
    ax.set_title("(a) 4 个没训练过的任务：示范模型的表现和「照着示范动作开环执行」差不多", loc="left")
    ax = axes[1]
    mods = [("cf_a2", "CF*", "#8fb3de"), ("rl_cpl", "耦合配对\n（示范同摆放）", "#dd8452"),
            ("rl_dec", "解耦配对\n（示范换摆放）", "#c44e52")]
    v = [d["train_shift10"][m]["k"] for m, _, _ in mods]
    ax.bar(range(3), v, 0.6, color=[c for _, _, c in mods])
    for x, y in enumerate(v):
        ax.text(x, y + 1.5, f"{y}/100", ha="center", fontsize=9, weight="bold")
    ax.set_xticks(range(3), [lab for _, lab, _ in mods], fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("成功次数 / 100")
    ax.set_title("(b) 训练任务，目标挪 10 cm", loc="left")
    fig.tight_layout()
    return save(fig, "fig04_replay.png")


# ---------------------------------------------------------------------------------------------------- 4b. pairing schematic
C_CPL, C_DEC = "#dd8452", "#c44e52"  # the colours of rl_cpl / rl_dec in fig04 (b)
C_DEMO, C_TRUE = "#1f4e79", "#2e8b57"


def fmt_p(p: float) -> str:
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def _scene(ax, obj, ghost=None):
    """Top view of a pick-and-place scene (schematic): table, basket, one distractor, gripper start, target object."""
    ax.add_patch(FancyBboxPatch((0.3, 0.3), 9.4, 6.4, boxstyle="round,pad=0.05,rounding_size=0.3", fc="#f6f1e9",
                                ec="#cbbfae", lw=1))
    ax.add_patch(FancyBboxPatch((7.0, 4.6), 1.8, 1.4, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#e9dccb",
                                ec="#8d6e63", lw=1.4))
    ax.text(7.9, 5.3, "篮子", ha="center", va="center", fontsize=8.5, color="#5d4037")
    ax.add_patch(plt.Circle((1.7, 5.3), 0.38, fc="#c9c9c9", ec="#8a8a8a", lw=1))
    ax.text(1.7, 4.75, "别的物体", ha="center", va="top", fontsize=7.5, color="#666666")
    ax.plot([5.0], [0.85], marker="^", ms=10, color="#444444", zorder=5)
    ax.text(5.35, 0.85, "夹爪", va="center", fontsize=7.5, color="#444444")
    if ghost is not None:
        ax.add_patch(plt.Circle(ghost, 0.45, fc="white", ec="#f28e2b", lw=1.3, ls=(0, (2, 2)), zorder=3))
        ax.text(ghost[0], ghost[1], "×", ha="center", va="center", fontsize=13, color=C.C_FAIL, weight="bold", zorder=6)
        ax.text(ghost[0] - 0.65, ghost[1], "示范里的位置\n现在是空的", ha="right", va="center", fontsize=7.2, color=C.C_FAIL)
    ax.add_patch(plt.Circle(obj, 0.45, fc="#f28e2b", ec="#b35c00", lw=1.2, zorder=4))
    ax.text(obj[0] + 0.6, obj[1] - 0.15, "目标\n物体", ha="left", va="center", fontsize=7.2, color="#b35c00")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    ax.axis("off")


def _path(ax, pts, color, ls="-", lw=1.9, z=5):
    for a, b in zip(pts[:-1], pts[1:]):
        ax.annotate("", xy=b, xytext=a, zorder=z, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                                                  shrinkA=0, shrinkB=7, mutation_scale=13))


def fig_pairing(n: dict) -> str:
    """Schematic of coupled vs decoupled context pairing (relayout R1) with the measured numbers."""
    pr = n["pairing"]
    tr, ds, pp = pr["train"], pr["data"], pr["paired_shift10"]
    start, basket = (5.0, 0.85), (7.9, 5.3)
    old, new = (3.0, 2.9), (6.4, 2.7)
    jit = (old[0] + 0.15, old[1] + 0.1)
    fig = plt.figure(figsize=(15, 7.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.75], wspace=0.04, hspace=0.12, left=0.04, right=0.99, top=0.9,
                          bottom=0.17)
    rows = [("rl_cpl", "耦合配对", C_CPL, "示范和目标是同一种摆放", jit, None, [
                "同一种摆放下，两条示范的物体位置只差 LIBERO 初始状态的小抖动",
                "照抄示范的动作就能到对的位置，不看当前画面也能把损失降到最低",
                "所以学成了重放。原始摆放下的耦合配对就是 CF* 原来的配对"]),
            ("rl_dec", "解耦配对", C_DEC, "示范和目标是不同的摆放", new, old, [
                "示范仍然告诉模型做什么：拿哪个物体、放到哪里",
                "示范的轨迹去的是别处，照抄会扑空，只有看当前画面才能预测对动作",
                "所以学会了从示范读任务、从当前画面找位置"])]
    for r, (m, name, col, what, obj, ghost, lines) in enumerate(rows):
        ax = fig.add_subplot(gs[r, 0])
        _scene(ax, old)
        _path(ax, [start, old, basket], C_DEMO)
        ax.text(-0.2, 3.5, name, rotation=90, ha="center", va="center", fontsize=12, weight="bold", color=col)
        if r == 0:
            ax.set_title("示范（给模型看的上下文）", fontsize=10.5, loc="center")
        ax = fig.add_subplot(gs[r, 1])
        _scene(ax, obj, ghost)
        _path(ax, [start, obj, basket], C_TRUE, lw=3.2, z=4)
        _path(ax, [start, old, basket], C_DEMO, ls=(0, (3, 2)), lw=1.7, z=6)
        ok = ghost is None
        ax.text(5.0, 6.35, "照抄示范的动作就对" if ok else "照抄示范的动作会扑空", ha="center", va="center", fontsize=9.5,
                weight="bold", color=C_TRUE if ok else C.C_FAIL)
        if r == 0:
            ax.set_title("目标（模型要预测它的动作）", fontsize=10.5, loc="center")
        ax = fig.add_subplot(gs[r, 2])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.01, 0.04), 0.97, 0.92, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    transform=ax.transAxes, fc="#fbfbfb", ec=col, lw=1.6))
        ax.text(0.04, 0.86, f"{name}（{m}）：{what}", transform=ax.transAxes, fontsize=11.5, weight="bold", color=col,
                va="center")
        for i, line in enumerate(lines):
            ax.text(0.05, 0.69 - 0.14 * i, f"• {line}", transform=ax.transAxes, fontsize=9.6, va="center")
        t = tr[m]
        ax.text(0.05, 0.19, f"训练任务 TO1、TO2 目标挪 10 cm：{t['shift10']['k']}/{t['shift10']['n']}"
                f"（不动时 {t['none']['k']}/{t['none']['n']}）\n不动时成功、挪开后去老位置而失败：{t['lost_old']} 次",
                transform=ax.transAxes, fontsize=10, weight="bold", va="center", color="#222222", linespacing=1.6)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C_DEMO, lw=1.9, label="示范的动作"),
               Line2D([], [], color=C_DEMO, lw=1.7, ls=(0, (3, 2)), label="照抄示范的动作"),
               Line2D([], [], color=C_TRUE, lw=3.2, label="目标里正确的动作")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.985), ncol=3, frameon=False, fontsize=9)
    share = "一半" if ds["relayout_share"] == 0.5 else f"{ds['relayout_share']:.0%}"
    mk = pr["mode_kinds_cm"]
    cf = tr["cf_a2"]
    foot = (f"两个模型用同一批目标帧：{ds['relayout_tasks']} 个 Spatial、Object 训练任务的目标{share}来自原始示范、{share}来自 "
            f"{ds['relayout_episodes']:,} 条重新摆放的示范（目标挪 {'/'.join(map(str, mk['shift']))} cm，放置物单独挪 "
            f"{'/'.join(map(str, mk['place']))} cm，Object 任务还有和别的物体交换），\n"
            f"所以两边在训练里见过同样的挪过的场景。结构、步数、配方也一样，只有「给这个目标配哪条示范」不同。"
            f"同一测试下 CF* 是 {cf['shift10']['k']}/{cf['shift10']['n']}（去老位置而失败 {cf['lost_old']} 次）。\n"
            f"配对 McNemar：耦合对 CF* p = {fmt_p(pp['cf_a2|rl_cpl']['p'])}（没有显著差别），"
            f"解耦对耦合 p = {fmt_p(pp['rl_cpl|rl_dec']['p'])}。左边两列是示意图，不是真实的场景。")
    fig.text(0.04, 0.035, foot, fontsize=9, va="bottom", ha="left", color="#333333", linespacing=1.6)
    return save(fig, "fig04b_pairing.png")


# ---------------------------------------------------------------------------------------------------- 5. held-out objects
def fig_heldout(n: dict) -> str:
    h = n["heldout"]
    models = [("cf_a2_np", "CF*（重放）", "#8fb3de"), ("rl_dec_np", "rl_dec（解耦）", "#c44e52"),
              ("rl_app8_np", "rl_app8（+外观组）", "#f2b880"), ("rl_same_np", "rl_same（+同形状组）", "#a1887f"),
              ("rl_mate_held_shf_np_10000", "rl_mate_held_shf 第 10k 步", "#9fd3a8"),
              ("rl_mate_held_shf_np", "rl_mate_held_shf 最终（20k 步）", "#2e8b57")]
    tests = [("O1", "O1 牛奶"), ("O2", "O2 番茄酱罐"), ("N1", "N1 新沙拉酱\n（O1 场景）"), ("N2", "N2 通心粉\n（O2 场景）"),
             ("N3", "N3 爆米花\n（O2 场景）")]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1.75, 1]})
    ax = axes[0]
    w = 0.8 / len(models)
    for i, (m, lab, col) in enumerate(models):
        xs = np.arange(len(tests)) + (i - (len(models) - 1) / 2) * w
        for x, (t, _) in zip(xs, tests):
            c = h["none"][m][t]
            if c is None:
                ax.text(x, 1, "未测", ha="center", va="bottom", fontsize=6.3, color="#999", rotation=90)
                continue
            ax.bar(x, c["k"], w * 0.95, color=col, label=lab if t == "O2" else None)
            ax.text(x, c["k"] + 0.6, str(c["k"]), ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(range(len(tests)), [lab for _, lab in tests], fontsize=9)
    ax.set_ylabel("成功次数 / 50（不给指令）")
    ax.set_ylim(0, 56)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.set_title("(a) 没训练过的 Object 任务（不给指令）：之前的解耦模型都失败，rl_mate_held_shf 能做对一部分\n"
                 "（CF* 的 O2 是重放：目标正好站在示范里的位置）", loc="left", fontsize=10.5)
    ax = axes[1]
    lay, nov = h["layout"], h["novel"]
    conds = [("none", "不动"), ("shift10", "挪 10 cm"), ("swap", "交换")]
    pm = [("cf_a2", "CF*", "#8fb3de"), ("rl_mate_held_shf", "rl_mate_held_shf 最终", "#2e8b57")]
    groups = [("4 个留出任务", lambda m, p: lay[m].get(f"held/{p}")), ("新物体 N1–N3", lambda m, p: nov[m].get(p))]
    w = 0.38
    xt, xl = [], []
    for gi, (gname, get) in enumerate(groups):
        for ci, (p, plab) in enumerate(conds):
            x0 = gi * 3.7 + ci
            xt.append(x0)
            xl.append(f"{plab}")
            for mi, (m, lab, col) in enumerate(pm):
                c = get(m, p)
                x = x0 + (mi - 0.5) * w
                if not c:
                    continue
                v = 100 * c["k"] / c["n"]
                ax.bar(x, v, w * 0.95, color=col, label=lab if gi == 0 and ci == 0 else None)
                ax.text(x, v + 1, f"{c['k']}", ha="center", va="bottom", fontsize=7)
        ax.text(gi * 3.7 + 1, -16, gname, ha="center", fontsize=9.5, weight="bold")
    ax.set_xticks(xt, xl, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("成功率（%，给指令；柱上是次数）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("(b) 最终检查点：目标挪开后比 CF* 好得多，交换仍然失败", loc="left", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "fig05_heldout.png")


# ---------------------------------------------------------------------------------------------------- 6. toy
def fig_toy(n: dict) -> str:
    q = n["toy"]["q"]
    qs = [float(k) for k in q]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for p, lab, col, mk in (("swap", "交换", C.C_FAIL, "o"), ("shift", "挪开", C.C_RUN, "s"), ("none", "不动", C.C_DONE, "^")):
        means = []
        for x, k in zip(qs, q):
            vals = [100 * r[p] for r in q[k]]
            ax.scatter([x] * len(vals), vals, color=col, marker=mk, s=28, alpha=0.75, zorder=3)
            means.append(np.mean(vals))
        ax.plot(qs, means, color=col, lw=1.8, label=lab, marker=mk, ms=4)
    ax.set_xticks(qs, ["0\n（只挪）", "0.2", "0.5", "1.0\n（全交换）"])
    ax.set_xlabel("解耦配对里「交换位置」的比例 Q")
    ax.set_ylabel("没见过的任务成功率（%）")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("小模型：配对里两成是交换，交换测试就从 40% 升到 97% 以上", loc="left", fontsize=10.5)
    return save(fig, "fig06_toy_swap.png")


# ---------------------------------------------------------------------------------------------------- 7. CapPro
def fig_cappro(n: dict) -> str:
    cp = n["cappro"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1.1, 1.15, 0.75]})
    ax = axes[0]
    tasks = ["S1", "S2", "O1", "O2"]
    models = [("b0", "B0（只给指令）", "#9e9e9e"), ("pi05lora_l36", "LoRA 对照（同配方，不看视频）", "#4c72b0"),
              ("cappro_l36", "CapPro h1（本任务的人手视频 + 指令）", "#2e8b57")]
    w = 0.26
    for i, (m, lab, col) in enumerate(models):
        ev = cp["eval"].get(m, {})
        xs = np.arange(4) + (i - 1) * w
        v = [ev[t]["k"] if t in ev else 0 for t in tasks]
        ax.bar(xs, v, w * 0.95, color=col, label=f"{lab}：{sum(v)}/200")
        for x, y in zip(xs, v):
            ax.text(x, y + 0.4, str(y), ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(range(4), tasks)
    ax.set_ylabel("成功次数 / 50")
    ax.set_ylim(0, 32)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("(a) 4 个留出任务：只有 S2 高过两个基线", loc="left")
    ax = axes[1]
    conds = [("h1", "本任务视频\n+ 指令"), ("h3", "配对任务视频\n+ 指令"), ("h2", "屏蔽视频\n+ 指令"),
             ("h4", "本任务视频\n不给指令"), ("h5", "配对任务视频\n不给指令"), ("h6", "屏蔽视频\n不给指令")]
    vals = [sum(v["k"] for v in cp["cond"][f"29999/held/{c}"].values()) for c, _ in conds]
    cols = ["#2e8b57", "#e0a030", "#9e9e9e", "#2e8b57", "#e0a030", "#9e9e9e"]
    noc = cp.get("cond_nocap", {})
    nv = {c: sum(v["k"] for v in noc[f"29999/held/{c}"].values()) for c, _ in conds if f"29999/held/{c}" in noc}
    for x, ((c, _), y, col) in enumerate(zip(conds, vals, cols)):
        if c in nv:  # CapPro solid, the caption-loss-free control (T2) hatched
            ax.bar(x - 0.17, y, 0.32, color=col)
            ax.bar(x + 0.17, nv[c], 0.32, color="white", ec=col, hatch="///", lw=1.2)
            ax.text(x - 0.17, y + 0.5, str(y), ha="center", fontsize=8.5, weight="bold")
            ax.text(x + 0.17, nv[c] + 0.5, str(nv[c]), ha="center", fontsize=8.5, color="#444444")
        else:
            ax.bar(x, y, 0.62, color=col)
            ax.text(x, y + 0.5, f"{y}/200", ha="center", fontsize=8.5, weight="bold")
    if nv:
        tt = cp["tests"]
        ax.legend(handles=[Patch(color="#8a8a8a", label="CapPro（cappro_l36）"),
                           Patch(fc="white", ec="#8a8a8a", hatch="///",
                                 label=f"T2 去掉字幕损失（nocap）：h1 对 h3 p = {tt['nocap h1 对 h3']['p']:.2f}")],
                  frameon=False, fontsize=8, loc="upper right")
    for ref, lab, col in ((cp["tests"]["h1 对 LoRA"]["b"], "LoRA", "#4c72b0"), (cp["tests"]["h1 对 B0"]["b"], "B0", "#777")):
        ax.axhline(ref, color=col, ls="--", lw=1.2)
        ax.text(5.45, ref + 0.4, f"{lab} {ref}", color=col, fontsize=8, ha="right")
    t = cp["tests"]
    ax.annotate(f"p = {t['h1（本任务视频）对 h3（配对任务视频）']['p']:.2f}", (0.5, max(vals[0], vals[1]) + 3.2), ha="center",
                fontsize=8.5, color="#555")
    ax.annotate(f"p = {t['h4 对 h5（不给指令）']['p']:.2f}", (3.5, max(vals[3], vals[4]) + 3.2), ha="center", fontsize=8.5,
                color="#555")
    ax.set_xticks(range(6), [lab for _, lab in conds], fontsize=8)
    ax.set_ylabel("4 个留出任务合计 / 200")
    ax.set_ylim(0, 36)
    ax.set_title(f"(b) 换成别的任务的视频只少 {vals[0] - vals[1]} 次（p = "
                 f"{t['h1（本任务视频）对 h3（配对任务视频）']['p']:.2f}）：看不出在读视频里的任务", loc="left", fontsize=10.5)
    ax = axes[2]
    steps = [10000, 20000, 29999]
    for c, lab, col, mk in (("h1", "本任务视频", "#2e8b57", "o"), ("h3", "配对任务视频", "#e0a030", "s")):
        ys = [sum(v["k"] for v in cp["cond"][f"{s_}/held/{c}"].values()) for s_ in steps]
        ax.plot(steps, ys, marker=mk, color=col, lw=2, label=lab)
        for x, y in zip(steps, ys):
            ax.text(x, y + 0.8, str(y), ha="center", fontsize=8.5, color=col)
    nh = cp.get("nhat", {})
    if "29999" in nh:
        ns = nh["29999"]["N_swap"]
        txt = f"离线 N̂_swap（第 30k 步）：{ns[0]:+.2f} [{ns[1]:+.2f}, {ns[2]:+.2f}]×1e-3\n换视频，动作损失没有变大"
        nn = cp.get("nhat_nocap", {}).get("29999")
        if nn:
            q = nn["N_swap"]
            txt += f"\n去掉字幕损失：{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]，换了反而更低"
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round", fc="#fff8ec", ec="#e0a030"))
    ax.set_xticks(steps, ["10k", "20k", "30k"])
    ax.set_xlabel("检查点")
    ax.set_ylabel("留出任务合计 / 200（给指令）")
    ax.set_ylim(0, 36)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("(c) 训练越久越好，但两种视频一起涨", loc="left", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "fig07_cappro.png")


# ---------------------------------------------------------------------------------------------------- 8. B line
def fig_retry_latent(n: dict) -> str:
    lat = n["latent"]
    e = lat["e04_l90"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    ax = axes[0]
    k = np.arange(1, 5)
    ci = np.array(e["cumulative_bootstrap_ci95"])
    ax.fill_between(k, 100 * ci[:, 0], 100 * ci[:, 1], color=C.C_RUN, alpha=0.15)
    ax.plot(k, 100 * np.array(e["cumulative"]), "o-", color=C.C_RUN, lw=2, label="实测（B0 独立重试）")
    ax.plot(k, 100 * np.array(e["beta_cumulative"]), "--", color="#555", label="Beta-二项拟合（场景难度不同）")
    ax.plot(k, 100 * np.array(e["homogeneous_cumulative"]), ":", color=C.C_FAIL, lw=2, label="假设每个场景难度相同")
    for x, y in zip(k, e["cumulative"]):
        ax.text(x, 100 * y - 6, f"{100 * y:.1f}", ha="center", fontsize=8.5, color=C.C_RUN)
    ax.set_xticks(k)
    ax.set_xlabel("尝试次数 K")
    ax.set_ylabel("K 次内成功的场景（%）")
    ax.set_ylim(30, 100)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("(a) E0.4：重试 4 次累计 74.3%", loc="left")
    ax = axes[1]
    cond = e["conditional"]
    kk = [c["k"] for c in cond]
    ax.bar(kk, [100 * c["rate"] for c in cond], 0.6, color=C.C_RUN, alpha=0.85, label="实测")
    for c in cond:
        ax.text(c["k"], 100 * c["rate"] + 1, f"{c['successes']}/{c['at_risk']}", ha="center", fontsize=8.5)
    ax.plot(kk, [100 * x for x in [e["homogeneous_cumulative"][0]] * 4], ":", color=C.C_FAIL, lw=2, label="难度相同时（不下降）")
    ax.set_xticks(kk, ["第 1 次", "第 2 次", "第 3 次", "第 4 次"])
    ax.set_ylabel("前面都失败时，这一次的成功率（%）")
    ax.set_ylim(0, 60)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("(b) 越往后越难：剩下的都是难场景", loc="left")
    ax = axes[2]
    th = sorted(int(t) for t in lat["l2_pooled"])
    for name, curve in lat["l2_tasks"].items():
        xs = sorted(int(t) for t in curve)
        ax.plot(xs, [100 * curve[str(t)]["k"] / curve[str(t)]["n"] for t in xs], color="#bbb", lw=0.9)
    ax.plot(th, [100 * lat["l2_pooled"][str(t)]["k"] / lat["l2_pooled"][str(t)]["n"] for t in th], "o-", color="#1f77b4",
            lw=2.2, label="B0，6 个任务合计（灰线：单个任务）")
    comp = lat["l2_compensated"]
    ax.scatter([int(t) for t in comp], [100 * v["k"] / v["n"] for v in comp.values()], marker="*", s=140, color=C.C_DONE,
               zorder=4, label="补偿旋转的专家")
    e51 = n["e51"].get("theta")
    if e51:
        sup = {int(t): v for t, v in e51["pooled"].items() if int(t) not in th}
        ax.scatter(list(sup), [100 * v["k"] / v["n"] for v in sup.values()], marker="D", s=46, color="#e0a030", zorder=5,
                   label="E5.1 补测（20°、25°、35°、40°）")
        tr = e51["train"]
        ax.axvspan(min(tr), max(tr), color=C.C_WAIT, alpha=0.18, label=f"E5.1 训练角度（{'、'.join(f'{a}°' for a in tr)}）")
        for a in tr:
            ax.axvline(a, color=C.C_WAIT, lw=1, alpha=0.8)
    else:
        ax.axvspan(24, 32, color=C.C_WAIT, alpha=0.18, label="E5.1 训练角度（预计 24–32°）")
    for t in (15, 45):
        ax.axvline(t, color=C.C_FAIL, ls="--", lw=1)
    ax.text(15, 4, " 测试 15°", color=C.C_FAIL, fontsize=8.5)
    ax.text(45, 4, " 测试 45°", color=C.C_FAIL, fontsize=8.5)
    ax.set_xlabel("动作坐标系旋转角 |θ|（度）")
    ax.set_ylabel("成功率（%）")
    ax.set_xticks(th)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.set_title("(c) E5.0 L2：旋转越大 B0 越差，补偿后 97%", loc="left")
    fig.tight_layout()
    return save(fig, "fig08_retry_latent.png")


# ---------------------------------------------------------------------------------------------------- 9. E7.1
def fig_e71(n: dict) -> str:
    e = n["e71"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), gridspec_kw={"width_ratios": [1, 0.8, 1.35]})
    ax = axes[0]
    cls = [("always_fail", "总失败", "#cc4444"), ("mixed", "时成时败", "#e0a030"), ("always_success", "总成功", "#2e8b57")]
    splits = [("train", "训练\n初始状态 0–26"), ("val", "验证\n27–29")]
    left = np.zeros(2)
    for key, lab, col in cls:
        v = np.array([e["by_split"][s]["classes"][key] for s, _ in splits])
        ax.barh(range(2), v, left=left, color=col, label=lab)
        for i, (x, l) in enumerate(zip(v, left)):
            if x > 6:
                ax.text(l + x / 2, i, str(x), ha="center", va="center", color="white", fontsize=9, weight="bold")
        left += v
    ax.set_yticks(range(2), [lab for _, lab in splits])
    ax.invert_yaxis()
    ax.set_xlabel("场景数（10 个任务 × 初始状态）")
    ax.legend(frameon=False, ncol=1, fontsize=8.5, loc="lower right")
    ax.set_title("(a) 数据：只有时成时败的场景能配出\n「同场景的失败 → 成功」", loc="left", fontsize=10.5)
    ax = axes[1]
    mix = e["sample_mix"]
    vals = [mix["history"], mix["e04"], mix["libero4"]]
    labs = ["历史样本\n（失败当上下文）", "E0.4 成功\n（空上下文）", "原训练数据\n（空上下文）"]
    ax.pie(vals, labels=[f"{l}\n{100 * v / sum(vals):.0f}%" for l, v in zip(labs, vals)], colors=["#3b7dd8", "#9ecae1", "#cfcfcf"],
           startangle=90, counterclock=False, wedgeprops=dict(width=0.45, ec="white"), textprops=dict(fontsize=8.5))
    ax.set_title("(b) 训练样本的构成（H；NH 同样的帧\n但上下文永远为空）", loc="left", fontsize=10.5)
    ax = axes[2]
    for m, lab, col in (("h", "H（带历史）", "#3b7dd8"), ("nh", "NH（同数据不给历史）", "#e0a030")):
        pts = e["loss"][m]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3, color=col, lw=1.6, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("训练步数（共 10,000）")
    ax.set_ylabel("损失（每 50 步记录一次，对数轴）")
    rep, s0 = e["replay"], e["step0"]
    txt = (f"核对都通过：\n• 重放 {rep['ok']}/{rep['attempts']} 次，状态最大差 {rep['max_state_diff']}\n"
           f"• 重放画面上 B0 的动作和当时逐位相同\n• 空上下文 = B0：损失差 {abs(s0['loss_e71'] - s0['loss_b0'])}")
    ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round", fc="#f3f8f3", ec=C.C_DONE))
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    ax.set_title("(c) 训练刚开始：H 的压缩器从随机开始，所以起点更高", loc="left", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "fig09_e71.png")


# ---------------------------------------------------------------------------------------------------- 10. critic
def fig_critic(n: dict) -> str:
    rows = n["critic"]["rows"]
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ok = r["value"] >= r["threshold"]
        ax.barh(yi, r["value"], 0.55, color=C.C_DONE if ok else C.C_FAIL, alpha=0.9)
        ax.plot([r["threshold"]] * 2, [yi - 0.38, yi + 0.38], color="#222", lw=2)
        if r.get("siglip_cos") is not None:
            ax.scatter([r["siglip_cos"]], [yi], marker="D", color="#555", s=30, zorder=4)
        xr = max(r["value"], r["threshold"], r.get("siglip_cos") or 0) + 0.015
        ax.text(xr, yi, f"{r['value']:.3f}" + ("" if ok else f"（要 ≥ {r['threshold']}）"), va="center",
                fontsize=9, weight="bold", color=C.C_DONE if ok else C.C_FAIL)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=9)
    ax.set_xlim(0, 1.32)
    ax.set_xlabel("指标值（黑竖线 = G1 的验收线，菱形 = 直接用 SigLIP 特征的基线）")
    ax.set_title("critic 第一版：见过的任务好，没见过的任务和 SigLIP 基线差不多", loc="left")
    return save(fig, "fig10_critic.png")


def fig_e51(n: dict) -> str:
    e = n["e51"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    rates = e.get("rates", {})
    xs = np.arange(len(rates))
    b0 = [100 * v["b0_first"]["k"] / v["b0_first"]["n"] for v in rates.values()]
    ex = [100 * v["expert_all"]["k"] / v["expert_all"]["n"] for v in rates.values()]
    ax.bar(xs - 0.2, b0, 0.38, color="#9e9e9e", label="B0 不补偿（第 1 次尝试）：历史里的失败从这来")
    ax.bar(xs + 0.2, ex, 0.38, color=C.C_DONE, label="补偿旋转的专家：训练目标")
    for x, y1, y2, v in zip(xs, b0, ex, rates.values()):
        ax.text(x - 0.2, y1 + 1, f"{v['b0_first']['k']}/{v['b0_first']['n']}", ha="center", fontsize=8)
        ax.text(x + 0.2, y2 + 1, f"{v['expert_all']['k']}/{v['expert_all']['n']}", ha="center", fontsize=8)
    ax.set_xticks(xs, [f"{a}°" for a in rates])
    ax.set_ylim(0, 132)
    ax.set_ylabel("成功率（%）")
    ax.legend(frameon=False, fontsize=8.3, loc="upper center", ncol=1)
    def rng(v):
        lo, hi = round(min(v)), round(max(v))
        return f"{lo}%" if lo == hi else f"{lo}–{hi}%"
    ax.set_title(f"(a) L2 训练角度上：B0 第 1 次只成功 {rng(b0)}，补偿专家 {rng(ex)}", loc="left", fontsize=10.5)
    ax = axes[1]
    labels, both, tot = [], [], []
    for g, hs in e.get("l1_train", {}).items():
        for hgoal, v in hs.items():
            labels.append(f"L1 {g}\n隐藏={hgoal}")
            both.append(v["with_both"])
            tot.append(v["scenes"])
    for a, v in e.get("l2_train", {}).items():
        labels.append(f"L2\n{a}°")
        both.append(v["with_both"])
        tot.append(v["scenes"])
    xs = np.arange(len(labels))
    ax.bar(xs, tot, 0.65, color="#e8e8e8", label="训练场景数")
    ax.bar(xs, both, 0.65, color=C.C_RUN, label="既有目标又有失败（能配出训练样本）")
    for x, b_, t_ in zip(xs, both, tot):
        ax.text(x, b_ + 2, f"{b_}/{t_}", ha="center", fontsize=8)
    ax.set_xticks(xs, labels, fontsize=7.8)
    ax.set_ylabel("场景数（训练划分，初始状态 0–29）")
    ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    ax.set_title("(b) 能配出「同场景的失败 → 专家目标」的训练场景", loc="left", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "fig11_e51.png")


def all_figs(n: dict) -> list[str]:
    return [fig_dashboard(n), fig_gantt(n), fig_gates(n), fig_replay(n), fig_pairing(n), fig_heldout(n), fig_toy(n), fig_cappro(n),
            fig_retry_latent(n), fig_e51(n), fig_e71(n), fig_critic(n)]

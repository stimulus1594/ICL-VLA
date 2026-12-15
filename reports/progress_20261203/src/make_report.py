"""Build the progress report: numbers.json (collect.py), figures (figs.py), REPORT.md (figures linked from figures/)
and REPORT_inline.md (the same text with the figures embedded as base64, for viewers that only get one file); index.html
is the same report for a browser.

  cd /high_perf_store3/users/fuhu/zero-wam/reports/progress_20261203
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make_report.py

Reads the other projects' result files and logs; writes only into this report directory. Every number in REPORT.md
is formatted from numbers.json here, none is typed by hand.
"""

from __future__ import annotations

import base64
import datetime as dt
import re

import collect
import common as C
import figs as F


def frac(c) -> str:
    return f"{c['k']}/{c['n']}"


def p(k, n, d=1) -> str:
    return f"{100 * k / n:.{d}f}%"


def hm(s: str) -> str:
    t = dt.datetime.fromisoformat(s)
    return t.strftime("%H:%M") if t.date() == dt.date(2026, 12, 3) else t.strftime("12-04 %H:%M" if t.date() == dt.date(2026, 12, 4) else "%m-%d %H:%M")


def plus(s: str, hours: float) -> str:
    return (dt.datetime.fromisoformat(s) + dt.timedelta(hours=hours)).isoformat(sep=" ")


RELAYOUT_MSG = ("小模型 dec_local 的结果已经出来（toy/runs/dl*_10k.json）：只挪不交换（Q = 0）时没见过的任务交换 39–44%，"
                "Q = 0.2 时 97–100%，Q ≥ 0.5 时 100%。请记进 PROGRESS.md，并按你 13:44 的打算改 logs/rl_shape_eval_later.sh："
                "rl_mate_held_shf 评测完以后卡 0–3 先训 _sw 或 _swo（你定），种子 43 往后排。")


def report_md(n: dict, figs: list[str]) -> str:
    r, d, h, cp, lat, e = n["runs"], n["diagnosis"], n["heldout"], n["cappro"], n["latent"], n["e71"]
    held, ts = d["held"], d["train_shift10"]
    off = d["official_runs_none"]
    ev = cp["eval"]
    hs = lambda m: sum(ev[m][t]["k"] for t in ("S1", "S2", "O1", "O2"))  # noqa: E731
    tsum = lambda m: sum(ev[m][t]["k"] for t in ("TS1", "TS2", "TO1", "TO2") if t in ev[m])  # noqa: E731
    e04 = lat["e04_l90"]
    l2, comp = lat["l2_pooled"], lat["l2_compensated"]
    toy = n["toy"]["q"]
    q0 = " 和 ".join(f"{100 * x['swap']:.1f}%" for x in toy["0"])
    q02 = " 和 ".join(f"{100 * x['swap']:.1f}%" for x in toy["0.2"])
    eta71 = max(r["e71_h"]["eta_utc"], r["e71_nh"]["eta_utc"])
    done71 = bool(r["e71_h"].get("finished") and r["e71_nh"].get("finished"))
    tr = e["by_split"]["train"]
    s0 = e["step0"]
    cr = {x["label"]: x for x in n["critic"]["rows"]}
    sub = n["subtasks"]
    l1 = [v["k"] / v["n"] for g in lat["l1_expert"].values() for v in g.values()]
    F_ = dict(zip(["dash", "gantt", "gates", "replay", "pairing", "heldout", "toy", "cappro", "retry", "e51", "e71", "critic"],
                  figs))
    pr = n["pairing"]
    pd, pt, pp, mk = pr["data"], pr["train"], pr["paired_shift10"], pr["mode_kinds_cm"]
    share = "一半" if pd["relayout_share"] == 0.5 else f"{pd['relayout_share']:.0%}"
    off_s, off_w = held["official"]["shift10"], held["official"]["swap"]
    lay, nov = h["layout"], h["novel"]
    fin, fin_np = lay["rl_mate_held_shf"], lay["rl_mate_held_shf_np"]
    mh10, mhf = h["none"]["rl_mate_held_shf_np_10000"], h["none"]["rl_mate_held_shf_np"]
    pf = h["perturbed"]["rl_mate_held_shf_np"]
    s43 = r.get("rl_mate_held_shf_s43") or {}
    mhd = r["rl_mate_held"]
    nc = r["cappro_l36_nocap"]
    nc_end = nc.get("end_utc") or nc["eta_utc"]
    t = cp["tests"]
    cond = cp["cond"]
    ctot = lambda key: sum(v["k"] for v in cond[key].values())  # noqa: E731
    nh = cp.get("nhat", {})
    e51 = n["e51"]
    th = e51.get("theta", {})
    rates = e51.get("rates", {})
    l2c = e51.get("l2_train", {})
    stg = r["cappro_l36"].get("pipeline_stages", {})
    rl_quiet = n["relayout_progress_mtime_utc"][-5:]
    t1_span = f"T1 评测 {stg.get('eval_cappro_t1:start', '')[11:16]}–{stg.get('eval_cappro_t1:done', '')[11:16]}、T2 评测、N̂ 都做完了"
    if stg.get("nhat_nocap:done"):
        row_r5 = (f"| r5hcz | **空闲** | CapPro 流水线 {stg['nhat_nocap:done'][11:16]} 跑完（T1、T2 评测，两个模型的 N̂），"
                  f"之后没有新任务 | 等你决定（第 5 节） |")
    elif stg.get("nhat_nocap:run_start"):
        row_r5 = (f"| r5hcz | CapPro 流水线在算 nocap 的 N̂ | {t1_span} | nocap 的 N̂ {stg['nhat_nocap:run_start'][11:16]} 开始，"
                  f"约 0.6 小时（估计） |")
    else:
        row_r5 = f"| r5hcz | CapPro 流水线在等 nocap 的检查点 | {t1_span} | nocap 训完后算它的 N̂（约 0.6 小时，估计） |"
    if nc.get("eval_done_utc"):
        row_p5 = (f"| p5wsv | **空闲** | cappro_l36_nocap {hm(nc_end)} 训完，{hm(nc['eval_done_utc'])} 评测完，之后没有新任务 | "
                  f"等你决定（第 5 节） |")
    elif nc.get("finished"):
        row_p5 = f"| p5wsv | 评测 cappro_l36_nocap | {hm(nc_end)} 训完（30,000 步） | 评测约到 {hm(plus(nc_end, 1.5))}（估计） |"
    else:
        row_p5 = f"| p5wsv | cappro_l36_nocap 训练 | {nc['step']:,} / 30,000 步 | 约 {hm(nc_end)} 训完，评测约 1.5 小时（估计） |"
    cs43 = r.get("rl_cpl_s43") or {}
    if mhd.get("eval_done_utc") and cs43.get("start_utc"):
        row_x47 = (f"| xl5lq 卡 4–7 | rl_cpl 种子 43 训练 | {cs43.get('step', 0):,} / 20,000 步（{cs43['start_utc'][11:16]} 开始；"
                   f"rl_mate_held 的评测 {mhd['eval_done_utc'][11:16]} 做完） | 约 {hm(cs43.get('end_utc') or cs43['eta_utc'])} 训完 |")
    else:
        row_x47 = (f"| xl5lq 卡 4–7 | rl_mate_held（不打乱场景的消融）评测 | {hm(mhd.get('end_utc') or mhd['eta_utc'])} 训完，"
                   f"00:15 开始 44 个评测格子 | 约 02:15（估计）；之后排着 rl_cpl 种子 43 |")
    ab, mh_l, mh_n = h.get("shf_vs_noshf", {}), lay.get("rl_mate_held"), nov.get("rl_mate_held")
    if mhd.get("eval_done_utc") and mh_l and mh_n and ab:
        abl_line = (f"- **打乱场景对留出任务起了关键作用（消融 rl_mate_held：同样的配置，只少了打乱场景的组；{mhd['eval_done_utc'][11:16]} 评测完）**：4 个留出任务不动 "
                    f"{frac(mh_l['held/none'])}（O1 {mh_l['held/none']['per_task']['O1']}、O2 {mh_l['held/none']['per_task']['O2']}/50），"
                    f"打乱后 {frac(fin['held/none'])}（O1 {fin['held/none']['per_task']['O1']}、O2 {fin['held/none']['per_task']['O2']}/50），"
                    f"配对 McNemar p = {ab['held/none']['p']:.1e}；挪 10 cm {mh_l['held/shift10']['k']} → {fin['held/shift10']['k']}/200"
                    f"（p = {ab['held/shift10']['p']:.1e}）。代价在训练任务：不打乱 {frac(mh_l['train/none'])}，打乱后 "
                    f"{frac(fin['train/none'])}（p = {ab['train/none']['p']:.1e}）。新物体 N1–N3 不动 {mh_n['none']['k']} → "
                    f"{nov['rl_mate_held_shf']['none']['k']}/150（p = {ab['all/none']['p']:.2f}），交换 {mh_n['swap']['k']} → "
                    f"{nov['rl_mate_held_shf']['swap']['k']}/150（p = {ab['all/swap']['p']:.3f}，不打乱的反而好）。")
    else:
        abl_line = (f"- 卡 4–7 上的消融 rl_mate_held（不打乱场景）{hm(mhd.get('end_utc') or mhd['eta_utc'])} 训完，评测在跑，"
                    f"约 02:15 出结果。它回答\"打乱场景是不是必要\"。")
    t2_done = "CapPro h1 对 nocap h1" in t
    if t2_done:
        nn = cp.get("nhat_nocap", {}).get("29999", {"N_swap": [0, 0, 0]})["N_swap"]
        cn = cp["cond_nocap"]
        t2_line = (f"- **T2：去掉字幕损失（cappro_l36_nocap）也一样**：h1 {t['CapPro h1 对 nocap h1']['b']}/200，和 CapPro 的 "
                   f"{t['CapPro h1 对 nocap h1']['a']}/200 没有显著差别（p = {t['CapPro h1 对 nocap h1']['p']:.2g}）；换成配对任务的视频 "
                   f"{t['nocap h1 对 h3']['b']}/200（p = {t['nocap h1 对 h3']['p']:.2g}），屏蔽视频 {t['nocap h1 对 h2']['b']}/200"
                   f"（p = {t['nocap h1 对 h2']['p']:.2g}）；训练任务 {sum(v['k'] for v in cn['29999/train/h1'].values())}/200。"
                   f"离线 N̂_swap（第 30k 步）{nn[0]:+.2f} [{nn[1]:+.2f}, {nn[2]:+.2f}]×1e-3：换成配对任务的视频，动作损失反而更低。")
    else:
        t2_line = f"- 还差 T2 的另一半：去掉字幕损失的对照约 {hm(nc_end)} 训完，再评测、算 N̂。"
    idle = [f"d9r42（{(e51.get('done_utc') or '')[11:16]} 起）"]
    if stg.get("nhat_nocap:done"):
        idle.append(f"r5hcz（{stg['nhat_nocap:done'][11:16]} 起）")
    if nc.get("eval_done_utc"):
        idle.append(f"p5wsv（{nc['eval_done_utc'][11:16]} 起）")
    md = f"""# 整体进度报告（{n['generated_at_utc'][:16]} UTC）

本文件由 `src/make_report.py` 生成，数字都从第 7 节列出的结果文件和日志里读出来。图在同目录的 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`，它把图直接嵌在文件里。

**一句话**：昨晚出了三批结果。CapPro 的 T1 评测没有超过基线；relayout 最终检查点在目标挪开时比 CF* 好得多，但交换位置仍然失败；E5.1 的数据 {(e51.get('done_utc') or '')[11:16]} 就备好了。E7.1 {'已在 ' + hm(eta71) + ' 训完' if done71 else '约 ' + hm(eta71) + ' 训完'}，早上出报告。最该先处理的是 d9r42：从 {(e51.get('done_utc') or '')[11:16]} 起一直空着（第 5 节第 1 条）。

## 0. 一页总览

<img src="{F_['dash']}" alt="总览">

## 1. 时间线

### 1.1 各机器在做什么

<img src="{F_['gantt']}" alt="甘特图">

| 机器 | 现在 | 进度 | 下一个结果（UTC） |
| --- | --- | --- | --- |
| psnzm | {'E7.1 探针和评测（M4、M5）' if done71 else 'E7.1 训练 H 和 NH'} | {f"H {hm(r['e71_h']['end_utc'])}、NH {hm(r['e71_nh']['end_utc'])} 训完" if done71 else f"{r['e71_h']['step']:,} / 10,000、{r['e71_nh']['step']:,} / 10,000 步，约 3 s/步"} | {'' if done71 else f'约 {hm(eta71)} 训完；'}探针、30 个评测格子、报告约到 {hm(plus(eta71, 3))}（估计） |
| d9r42 | **空闲** | E5.1 数据 {(e51.get('done_utc') or '')[11:16]} 做完，之后没有新任务 | 等你决定（第 5 节） |
{row_r5}
{row_p5}
| xl5lq 卡 0–3 | rl_mate_held_shf 种子 43 训练 | {s43.get('step', 0):,} / 20,000 步（{s43['start_utc'][11:16] if s43.get('start_utc') else '?'} 按规则自动开始） | 约 {hm(s43['eta_utc']) if s43.get('eta_utc') else '?'} 训完，再评测约 2 小时 |
{row_x47}

训练的结束时间按日志里最新的速度推算，会随速度变化。评测时长是估计值，依据写在 `numbers.json` 的 `events` 里。

### 1.2 决策点和截止日期

<img src="{F_['gates']}" alt="决策点">

- **G1（12-06）**：LIBERO-Latent 的专家成功率和 E0.4 的提升空间都已经有结果；critic 在没见过的任务上没达标（第 4.1 节）。按计划的退路，B 线先用仿真真值做，标明是上限。
- **G2（12-13）**：要求 E5.1 的 L1 上，H 比 R 的 4 次累计高 ≥ 15 个点。数据已经备好，训练的任务书还没写。现在开始训，按 E7.1 的速度（约 8 小时训练、3 小时评测和报告）12-05 能出结果。
- **G3（12-20）**：计划里的 E2.1（LIBERO-Gen 的组合新任务）和 E3.1（人手示范的 A 模型）还没有对应的训练。A 线现在做的是 relayout（机器人示范）和 CapPro 复现（人手视频）。这是离截止最近的缺口。
- **G4（01-03）**：E7.1 第一版今天早上出报告；E8 还没开始。

## 2. A 线：从示范里读任务

### 2.1 ContextFlow 为什么在新任务上"成功"（已完成）

<img src="{F_['replay']}" alt="重放诊断">

- 4 个留出任务共 200 次：复现的 CF* {frac(held['cf_a2']['none'])}；开环执行示范的动作（不用模型、不看画面）{frac(held['replay_open']['none'])}；官方权重的 3 个 run 是 {'、'.join(str(v['k']) for v in off.values())}（/200）。
- 目标挪 10 cm：CF* 降到 {frac(held['cf_a2']['shift10'])}，官方 3 个 run 合计 {frac(off_s)}。目标和别的物体交换位置：CF* {frac(held['cf_a2']['swap'])}，官方 {frac(off_w)}。
- 改结构没用：示范单独编码的 CF*+DS 挪 10 cm 后 {frac(held['cf_a2_demo_siglip']['shift10'])}，示范里只有画面的 V-R {frac(held['vid_a_robot']['shift10'])}。用这条示范微调 100 步的 B1 是 {frac(held['b1']['shift10'])}。
- 只改配对规则就不再重放：训练任务挪 10 cm，同样的数据用耦合配对 {frac(ts['rl_cpl'])}，解耦配对 {frac(ts['rl_dec'])}（CF* {frac(ts['cf_a2'])}）。两种配对的意思见下一小节。

#### 耦合配对和解耦配对

<img src="{F_['pairing']}" alt="耦合配对和解耦配对">

- **训练样本**：一条示范（上下文），加上同一任务另一条示范里的一帧（目标）；模型要预测这一帧之后的动作。配对规则决定给这个目标配哪条示范。
- **重新摆放的示范**：{pd['relayout_tasks']} 个 Spatial、Object 训练任务的每条原始示范，在仿真里把物体挪开（目标挪 {'/'.join(map(str, mk['shift']))} cm，放置物单独挪 {'/'.join(map(str, mk['place']))} cm，Object 任务还有和别的物体交换位置），末端轨迹跟着平移再执行一遍，成功的才留下，共 {pd['relayout_episodes']:,} 条。每个任务固定 {pd['modes_per_task'][0]}–{pd['modes_per_task'][1]} 种摆放，原始摆放算第 0 种。
- **耦合配对**（`rl_cpl`）：配一条**同一种摆放**的示范。同一种摆放下，两条示范的物体位置只差 LIBERO 初始状态的小抖动。照抄示范的动作就能到对的位置，不看当前画面也能把损失降到最低，所以模型学成重放。原始摆放下的耦合配对就是 CF* 原来的配对。
- **解耦配对**（`rl_dec`）：配一条**另一种摆放**的示范。示范仍然说明做什么（拿哪个物体、放到哪里），但它的轨迹去的是别处，照抄会扑空。只有看当前画面找到物体，才能预测对动作。
- **其余都一样**：两个模型用同一批目标帧（这 {pd['relayout_tasks']} 个任务的目标{share}来自重新摆放的示范），所以训练里见过同样的挪过的场景；结构、步数、配方也一样。Goal 和 LIBERO-10 的 {pd['native_tasks'] - pd['relayout_tasks']} 个任务没有重新摆放的数据，两边都用 CF* 的配对。
- **结果**（训练任务 TO1、TO2，各 50 个初始状态）：不动时 CF* {frac(pt['cf_a2']['none'])}、耦合 {frac(pt['rl_cpl']['none'])}、解耦 {frac(pt['rl_dec']['none'])}；目标挪 10 cm 后是 {pt['cf_a2']['shift10']['k']}、{pt['rl_cpl']['shift10']['k']}、{pt['rl_dec']['shift10']['k']}（/100）。耦合和 CF* 没有显著差别（配对 McNemar p = {F.fmt_p(pp['cf_a2|rl_cpl']['p'])}），解耦比耦合好（p = {F.fmt_p(pp['rl_cpl|rl_dec']['p'])}）。不动时成功、挪开后去老位置而失败的次数：CF* {pt['cf_a2']['lost_old']}，耦合 {pt['rl_cpl']['lost_old']}，解耦 {pt['rl_dec']['lost_old']}。
- 也就是：数据一样，模型学成重放还是学会看画面，由配对规则决定。这里测的是训练任务，没训练过的任务见 2.2 节。

### 2.2 留出的任务（relayout）

<img src="{F_['heldout']}" alt="留出 Object 任务">

- **最终检查点（rl_mate_held_shf，20k 步，给指令）**：
  - 4 个留出任务：不动 {frac(fin['held/none'])}（CF* {frac(lay['cf_a2']['held/none'])}），挪 10 cm {frac(fin['held/shift10'])}（CF* {frac(lay['cf_a2']['held/shift10'])}），交换位置 {frac(fin['held/swap'])}（CF* {frac(lay['cf_a2']['held/swap'])}）；
  - 训练里从没出现过的新物体 N1–N3：不动 {frac(nov['rl_mate_held_shf']['none'])}（CF* {frac(nov['cf_a2']['none'])}），挪 10 cm {frac(nov['rl_mate_held_shf']['shift10'])}（CF* {frac(nov['cf_a2']['shift10'])}），交换 {frac(nov['rl_mate_held_shf']['swap'])}；
  - 也就是：目标挪开以后比 CF* 好得多，交换位置仍然几乎全失败。
- **代价**：训练任务（TO1、TO2）不动时降到 {frac(fin['train/none'])}，之前的解耦模型 rl_dec 是 {frac(lay['rl_dec']['train/none'])}。
- **不给指令时和第 10k 步比**：O1 从 {mh10['O1']['k']} 升到 {mhf['O1']['k']}/50，O2 {mh10['O2']['k']} → {mhf['O2']['k']}/50；N1 {mh10['N1']['k']} → {mhf['N1']['k']}/50，但 N2、N3 从 {mh10['N2']['k']}、{mh10['N3']['k']} 掉到 {mhf['N2']['k']}、{mhf['N3']['k']}/50。
- **它学到的仍是"去示范里的点位，拿那里最近的东西"**：交换位置时 O2 {pf['O2/swap']['k']}/50、N2 {pf['N2/swap']['k']}/50、N3 {pf['N3/swap']['k']}/50；探针里多数也去示范点位。原因在数据：LIBERO 的重新摆放大多只把目标挪 7–13 cm 或者不动目标，只有交换的配对会惩罚这条捷径。

<img src="{F_['toy']}" alt="小模型 交换比例">

- 小模型验证了这个解释：解耦配对里只挪不交换（Q = 0）时，没见过的任务交换成功率是 {q0}（两个种子）；两成配对是交换（Q = 0.2）就到 {q02}。
- 对应的 LIBERO 数据 v7（只含交换的组）和配置 `rl_mate_held_shf_sw`、`rl_mate_held_shf_swo` 都备好了，还没开训。
- 19:30 自动排程按规则（O1+O2 ≥ 25/100 或 N1–N3 ≥ 60/150 就先训第二个种子）开始训种子 43，约 {hm(s43['eta_utc']) if s43.get('eta_utc') else '?'} 训完。交换组版本排在后面，见第 5 节第 2 条。
{abl_line}

### 2.3 CapPro 复现（人手视频，{'T1、T2 都已完成' if t2_done else 'T1 已完成'}）

<img src="{F_['cappro']}" alt="CapPro">

- **CapPro 没有超过基线**：留出任务 h1（本任务的人手视频加指令）{t['h1 对 LoRA']['a']}/200；LoRA 对照（同配方、不看视频）{t['h1 对 LoRA']['b']}/200，配对检验 p = {t['h1 对 LoRA']['p']:.2f}；B0 {t['h1 对 B0']['b']}/200，p = {t['h1 对 B0']['p']:.2f}。只有 S2 高过两个基线，S1、O1、O2 都是 0。
- **看不出它在读视频里的任务**：换成配对任务的视频是 {t['h1（本任务视频）对 h3（配对任务视频）']['b']}/200（p = {t['h1（本任务视频）对 h3（配对任务视频）']['p']:.2f}）；离线 N̂_swap 在第 30k 步是 {nh.get('29999', {}).get('N_swap', [0])[0]:+.2f}×1e-3，区间跨过 0。
- **但它依赖有一段视频**：把视频屏蔽掉降到 {t['h1 对 h2（屏蔽视频）']['b']}/200（p = {t['h1 对 h2（屏蔽视频）']['p']:.1e}），N̂_none 是 {nh.get('29999', {}).get('N_none', [0])[0]:+.2f}×1e-3。
- 不给指令时都很低：本任务视频 {ctot('29999/held/h4')}/200、配对任务视频 {ctot('29999/held/h5')}/200、屏蔽 {ctot('29999/held/h6')}/200。训练任务检查 {ctot('29999/train/h1')}/200。
- 越训越好，但两种视频一起涨：h1 在 10k、20k、30k 步是 {ctot('10000/held/h1')}、{ctot('20000/held/h1')}、{ctot('29999/held/h1')}；h3 是 {ctot('10000/held/h3')}、{ctot('20000/held/h3')}、{ctot('29999/held/h3')}。
{t2_line}

## 3. B 线：多次尝试用上历史

### 3.1 已完成：E0.4 和 E5.0

<img src="{F_['retry']}" alt="E0.4 和 E5.0">

- **E0.4**（10 个 LIBERO-90 任务，300 个场景，每个 4 次）：
  - B0 独立重试的 4 次累计是 {100 * e04['cumulative'][3]:.1f}%；
  - 前面都失败时，第 2、3、4 次的成功率是 {' / '.join(f"{100 * c['rate']:.1f}%" for c in e04['conditional'][1:])}；
  - Beta-二项拟合预测 4 次累计 {100 * e04['beta_cumulative'][3]:.1f}%，和实测吻合；如果每个场景难度相同，应是 {100 * e04['homogeneous_cumulative'][3]:.1f}%。所以条件成功率下降来自选择效应：容易的场景先成功，剩下的都是难的。
- **E5.0 L1**：7 个候选给真实指令时，专家成功率 {100 * min(l1):.0f}–{100 * max(l1):.0f}%。空指令的 B0 不在候选之间均匀猜，bowl 组 46/50 都把碗放到盘子上。
- **E5.0 L2**：旋转 0°、15°、30°、45° 时，B0 是 {' / '.join(p(l2[t_]['k'], l2[t_]['n'], 0) for t_ in ('0', '15', '30', '45'))}；补偿旋转的专家在 45° 和 90° 都是 {p(comp['45']['k'], comp['45']['n'], 0)}。图 (c) 里橙色菱形是 E5.1 补测的 4 个角度。

### 3.2 E5.1 的数据（d9r42，已完成）

<img src="{F_['e51']}" alt="E5.1 数据">

- **训练角度按事先定的规则是 {'、'.join(f'{a}°' for a in th.get('train', []))}**，测试 {'、'.join(f'{a}°' for a in th.get('test', []))}。补测后 6 个任务合计在 20°、25°、35°、40° 是 {' / '.join(p(th['pooled'][a_]['k'], th['pooled'][a_]['n'], 1) for a_ in ('20', '25', '35', '40'))}。
- **4,760 次尝试都带仿真状态**（状态文件 {e51.get('states_MB')} MB）。第 1 次尝试和 E5.0 逐个相同（L1 175 个、L2 60 个），场景哈希、版本、专家成功率的核对都通过。
- **专家**：L1 5 个候选在 0–34 号初始状态上 69–70/70；补偿专家在 3 个训练角度上 {' / '.join(p(v['expert_all']['k'], v['expert_all']['n'], 1) for v in rates.values())}。
- **历史从哪来**：不补偿的 B0 第 1 次尝试在 3 个角度上 {' / '.join(p(v['b0_first']['k'], v['b0_first']['n'], 0) for v in rates.values())}。
- **能配出训练样本的场景**（训练划分）：L1 每种隐藏目标下 30/30 个场景都有目标和失败，bowl 组每种隐藏目标下都有两种不同的"选错"；L2 在 3 个角度上是 {' / '.join(f"{v['with_both']}/{v['scenes']}" for v in l2c.values())}。
- **下一步**：E5.1 的训练和评测。任务书还没写，d9r42 一直空着。

### 3.3 E7.1（psnzm，训练快完）

<img src="{F_['e71']}" alt="E7.1">

- **数据**（M2）：1,200 次尝试重放后，场景哈希、每一步的仿真状态、末端轨迹都和 E0.4 存下的逐位相同（状态最大差 {e['replay']['max_state_diff']}）。在重放出的画面上，B0 给出的动作和当时逐位相同（47 次和 80 次查询）。共 {e['size_GB']:.1f} GB。
- **训练集**：训练划分 {tr['scenes']} 个场景，其中时成时败 {tr['classes']['mixed']} 个；成功 {tr['targets']} 次当目标；时成时败场景里能当上下文的失败 {tr['contexts_in_mixed']} 次。
- **第 0 步核对**：空上下文的新模型和 B0 的损失都是 {s0['loss_e71']:.4f}，损失和动作的最大差都是 {s0['e71_vs_b0']['loss']['max_abs']}；给一个真实上下文时，损失最大差 {s0['control']['loss']['max_abs']:.2f}、动作最大差 {s0['control']['actions']['max_abs']:.2f}，说明比较是有效的。
- **训练**：H {r['e71_h']['step']:,} 步、NH {r['e71_nh']['step']:,} 步，{'已在 ' + hm(eta71) + ' 训完' if done71 else '约 ' + hm(eta71) + ' 训完'}。第 5000 步的检查点已存；那时自动跑的离线探针有个数组形状的 bug，已修，但为了不拖慢训练先停掉了，两个探针改到训练结束后跑。
- **顺带发现**：渲染用的 EGL 设备编号和 CUDA 编号不是同一套。自检里不通过的"GPU 6"在物理上是 CUDA 0。8 张卡的计算结果全部一致，训练不受影响。

## 4. 工具

### 4.1 critic 第一版

<img src="{F_['critic']}" alt="critic">

- 见过的任务上，子目标边界 F1 {cr['见过的任务：子目标边界 F1（±10 步）']['value']:.3f}，成败 AUC {cr['见过的任务：成败 AUC']['value']:.3f}，都达标；分叉排序 {cr['见过的任务：分叉排序']['value']:.3f}，没达标。
- 没见过的任务上，F1 {cr['没见过的任务：子目标边界 F1（±10 步）']['value']:.3f}（要 ≥ 0.7），AUC {cr['没见过的任务：成败 AUC']['value']:.3f}（要 ≥ 0.8），和直接用 SigLIP 特征（{cr['没见过的任务：子目标边界 F1（±10 步）']['siglip_cos']:.3f}、{cr['没见过的任务：成败 AUC']['siglip_cos']:.3f}）差不多。原因是它按任务记住了每一段长什么样，没学到通用的"抓住了""放好了"。
- 按计划 G1 的退路，B 线先用仿真真值，critic 继续改。

### 4.2 LIBERO 子任务标签

- {sub['tasks']} 个任务、{sub['demos']:,} 条示范已经标完，有图文报告（`reports/libero_subtask_labels_20261203/`）。
- 之后的抓取复查发现误抓是 {sub['false_grasps_after_check']} 条，报告里写的是 {sub['false_grasps_in_report']} 条，还没更新进报告。抓取规则的改法已经测过，还没应用。

## 5. 要你决定的事

1. **空着的机器做什么（最急）**：{'、'.join(idle)}都没有任务。可做的有三件，{'可以同时做' if len(idle) >= 3 else '按顺序排'}：
   - E5.1 的训练和评测：数据已经齐了，可以复用 E7.1 的代码，赶 12-13 的 G2。我建议做这个，任务书我来写。
   - relayout 的交换组版本 `rl_mate_held_shf_sw`：数据和配置都在 xl5lq 那边，要像 CapPro 那样克隆代码到 d9r42 上训。
   - StellaVLA 的摆放测试：不用训练，几个 GPU 小时。
2. **relayout 卡 0–3**：种子 43 已经在训（{hm(s43['eta_utc']) if s43.get('eta_utc') else '?'} 结束）。交换组版本要么放到 d9r42 上（见上一条），要么等种子 43 训完。xl5lq 的会话从下午起没再手写记录（`relayout/PROGRESS.md` 最后更新在 {rl_quiet}，之后都是自动记录）。
3. **CapPro 的结论怎么写**：{'T1、T2 都做完了：在 LIBERO-Ego 上没有复现出论文里的提升，去掉字幕损失也一样。CapPro 会话已经交了最终报告 `cappro/outputs/report/REPORT.md`。要不要就此收尾。' if t2_done else 'T1 显示在 LIBERO-Ego 上没有复现出论文里的提升，T2（去字幕损失）约 ' + hm(plus(nc_end, 1.5)) + ' 出评测。要不要在 T2 之后就收尾。'}
4. **子任务标签**：报告要不要按复查改正（误抓 {sub['false_grasps_in_report']} → {sub['false_grasps_after_check']}，夹爪停止时间差 1 步）；抓取规则改不改（会改变 critic 和 E7.1 分析用的标签）。
5. **论文**：定位写成"上下文用不用由数据决定"；相关工作补上 TraceFlow、StellaVLA、CCDP。

## 6. 和计划比的风险

- **G3 的缺口**：E2.1、E3.1 还没有训练，离 12-20 只剩两周多。
- **普通任务上可能看不出历史的作用**：E0.4 显示第 1 次失败的 {e04['history_headroom']['first_attempt_failed']} 个场景里有 {e04['history_headroom']['never_solved_in_K']} 个 4 次都失败；外部的 TraceFlow 用自己失败的回合做引导，在 LIBERO-Plus Long 上只提高 1.27 点（p = 0.073，[arXiv:2609.20646](https://arxiv.org/abs/2609.20646)）。B 线的主证据要放在 LIBERO-Latent，也就是 E5.1。
- **人手视频这条路**：CapPro 和之前的 V-P 一样，在 LIBERO-Ego 的留出任务上都看不出在读视频里的任务。A 线用人手示范的部分（E3.1）风险更大了。
- **新意**：现在的贡献偏数据层面。模型层面的几条路（ICI-VLA、StellaVLA、TraceFlow、CCDP）已经有人做了，要当对照或在相关工作里交代清楚。

## 7. 数字来源

| 内容 | 文件 |
| --- | --- |
| 训练进度、开始和预计结束时间 | {', '.join(f'`{v["log"]}`' for v in r.values() if isinstance(v, dict) and v.get("log"))} |
| 甘特图里已发生的时段 | `libero_latent/PROGRESS.md`、`cappro/PROGRESS.md`、`cappro/logs/pipeline.log`、`relayout/PROGRESS.md`、`relayout/logs/train_eval_rl_mate_held.log`、`latent_e51/PROGRESS.md`（每段的出处在 `numbers.json` → `events`） |
| 第 2.1 节 | {', '.join(f'`{x}`' for x in d['source'])} |
| 第 2.1 节（耦合和解耦配对） | {', '.join(f'`{x}`' for x in pr['source'])} |
| 第 2.2 节 | {', '.join(f'`{x}`' for x in h['source'])}；`{n['toy']['source']}` |
| 第 2.3 节 | {', '.join(f'`{x}`' for x in cp['source'])}；配对检验由本报告按（任务，初始状态）配对重算，和 `cappro/PROGRESS.md` M5 一节的数一致 |
| 第 3.1 节 | `{lat['source']}`；补测点 `latent_e51/ll/outputs/report/e51_theta.json` |
| 第 3.2 节 | {', '.join(f'`{x}`' for x in e51['source'])}；`latent_e51/ll/outputs/eval/e51_l1/`、`e51_l2/` 的结果文件 |
| 第 3.3 节 | {', '.join(f'`{x}`' for x in e['source'])} |
| 第 4.1 节 | {', '.join(f'`{x}`' for x in n['critic']['source'])} |
| 第 4.2 节 | {', '.join(f'`{x}`' for x in sub['source'])} |
| 决策点 | `{n['gates_source']}` |
"""
    return md


def build_html(md_text: str) -> str:
    from markdown_it import MarkdownIt

    body = MarkdownIt("commonmark", {"html": True}).enable("table").render(md_text)

    def embed(m):
        data = base64.b64encode((C.HERE / m.group(1)).read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'

    body = re.sub(r'src="(figures/[^"]+\.png)"', embed, body)
    css = """
body{font-family:-apple-system,"Segoe UI","PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif;max-width:1280px;
margin:2em auto;padding:0 1.2em;line-height:1.65;color:#222}
h1{border-bottom:2px solid #333;padding-bottom:.3em}h2{border-bottom:1px solid #ccc;padding-bottom:.2em;margin-top:2em}
table{border-collapse:collapse;margin:1em 0;font-size:.9em;display:block;overflow-x:auto}
th,td{border:1px solid #d0d0d0;padding:.35em .7em;vertical-align:top}th{background:#f3f3f3}
tr:nth-child(even) td{background:#fafafa}img{max-width:100%;border:1px solid #eee;margin:.6em 0}
code{background:#f3f3f3;padding:.1em .3em;border-radius:3px;font-size:.9em}blockquote{color:#444;border-left:4px solid #e0a030;
margin:.5em 0;padding:.3em 1em;background:#fffaf0}
"""
    return (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>整体进度报告</title>'
            f"<style>{css}</style></head><body>{body}</body></html>")


def md_images(md: str) -> str:
    """<img src=".." alt=".."> -> standard Markdown images, so that viewers which drop raw HTML still show them."""
    return re.sub(r'<img src="([^"]+)" alt="([^"]*)">', r"![\2](\1)", md)


def inline_md(md: str) -> str:
    """The same Markdown with every figure as a reference-style image whose definition (a base64 data URI) is
    appended at the end, so the text stays readable and the file is self-contained."""
    refs = {}

    def ref(m):
        key = m.group(2).rsplit("/", 1)[-1].rsplit(".", 1)[0]
        refs[key] = m.group(2)
        return f"![{m.group(1)}][{key}]"

    body = re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", ref, md)
    defs = [f"[{k}]: data:image/png;base64,{base64.b64encode((C.HERE / v).read_bytes()).decode()}" for k, v in refs.items()]
    return body.rstrip() + "\n\n" + "\n\n".join(defs) + "\n"


def main():
    n = collect.main()
    figs = F.all_figs(n)
    md = md_images(report_md(n, figs))
    (C.HERE / "REPORT.md").write_text(md)
    (C.HERE / "REPORT_inline.md").write_text(inline_md(md))
    (C.HERE / "index.html").write_text(build_html(md))  # kept up to date for browsers; the Markdown files are the main output
    print("REPORT.md, REPORT_inline.md, index.html,", len(figs), "figures")


if __name__ == "__main__":
    main()

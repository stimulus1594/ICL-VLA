"""REPORT.md text. Every number is computed here from the label files / HDF5 (via data.py) or from figs_data.stats()."""

from __future__ import annotations

import numpy as np

import common as C
import data as D

HZ = C.HZ


def s1(x: float) -> str:
    return f"{x:.1f}"


def closures(cmd: np.ndarray) -> list[tuple[int, int]]:
    c = (cmd > 0).astype(int)
    on = np.flatnonzero(np.diff(np.r_[0, c]) == 1)
    off = np.flatnonzero(np.diff(np.r_[c, 0]) == -1) + 1
    return list(zip(on.tolist(), off.tolist()))


def anatomy_facts(rec: dict, key: str) -> dict:
    """Gripper closures inside the first subtask; the finger width minimum counts until the next closure starts
    (the fingers keep closing for a few steps after the command flips back)."""
    d = next(x for x in rec["demos"] if x["key"] == key)
    sig = D.signals(rec["suite"], rec["task"], key)
    e1 = d["subs"][0][2]
    cl = [(a, b) for a, b in closures(sig["cmd"]) if a < e1]
    starts = [a for a, _ in cl] + [e1]
    mins = [float(sig["width"][a:max(starts[i + 1], a + 1)].min() * 100) for i, (a, _) in enumerate(cl)]
    hold = float(np.median(sig["width"][e1:d["subs"][1][2]]) * 100)
    return {"d": d, "closures": cl, "min_cm": mins, "hold_cm": hold, "e1": e1}


def med(x) -> float:
    return float(np.median(np.asarray(x, dtype=float)))


def pct(x, q) -> float:
    return float(np.percentile(np.asarray(x, dtype=float), q))


def late_grasp_example(recs) -> dict:
    """KITCHEN_SCENE4 wine rack demo_0: first labelled grasp run, what the gripper and end-effector did in it, and the
    later boundary. Pad contact comes from the 12-03 follow-up audit cache (read only)."""
    import json
    r = next(x for x in recs if x["task"] == "KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack")
    d = r["demos"][0]
    g0, g1 = D.label(r["suite"], r["task"])["demos"]["demo_0"]["grasps"]["wine_bottle_1"][0]
    sig = D.signals(r["suite"], r["task"], "demo_0")
    opened = int(next(t for t in range(g0, d["T"]) if sig["cmd"][t] < 0))
    cases = json.loads((C.OLD_REPORT / "cache/grasp_rule_cases.json").read_text())["cases"]
    case = next(c for c in cases if c["task"] == r["task"] and c["demo"] == "demo_0")
    first_on = D.label(r["suite"], r["task"])["demos"]["demo_0"]["pred_first_true"][0]
    return {"rec": r, "end": d["subs"][0][2], "g0": g0, "g1": g1, "opened": opened, "pad": case["pad_runs"][0],
            "first_on": first_on,
            "category": case["category"], "known_issue": case["known_issue"],
            "width_cm": med(sig["width"][g0:opened]) * 100,
            "dxy_cm": float(np.linalg.norm(sig["ee"][opened, :2] - sig["ee"][g0, :2]) * 100),
            "dz_cm": float((sig["ee"][opened, 2] - sig["ee"][g0, 2]) * 100)}


def boundary_spread(rec: dict) -> list[dict]:
    """Horizontal spread of the end-effector position at each boundary over the demos that follow the mode."""
    md = [d for d in rec["demos"] if d["seq"] == rec["mode"]]
    out = []
    for k, name in enumerate(rec["mode"]):
        P = np.array([D.signals(rec["suite"], rec["task"], d["key"])["ee"][d["subs"][k][2], :2] for d in md])
        c = np.median(P, axis=0)
        out.append({"name": name, "median_cm": float(np.median(np.linalg.norm(P - c, axis=1)) * 100), "n": len(md)})
    return out


def transport_cm(recs, suite) -> float:
    """Median horizontal end-effector distance between the end of 'grasp X' and the end of 'place X' (2-step tasks)."""
    dist = []
    for r in recs:
        if r["suite"] != suite or len(r["mode"]) != 2:
            continue
        for d in r["demos"]:
            if d["seq"] != r["mode"]:
                continue
            ee = D.signals(r["suite"], r["task"], d["key"])["ee"]
            dist.append(np.linalg.norm(ee[d["subs"][1][2], :2] - ee[d["subs"][0][2], :2]) * 100)
    return float(np.median(dist))


def internal_boundary_spread(recs) -> dict:
    """For every boundary except a task's last one: width of the 10-90% range of end/T (fraction of the demo) and
    of end in seconds, over the demos that follow the task's most common sequence."""
    frac, sec = [], []
    for r in recs:
        for k in range(len(r["mode"]) - 1):
            x = r["ends"][:, k] / r["T_mode"]
            frac.append(float(np.percentile(x, 90) - np.percentile(x, 10)))
            y = r["ends"][:, k] / HZ
            sec.append(float(np.percentile(y, 90) - np.percentile(y, 10)))
    return {"n": len(frac), "frac_median": float(np.median(frac)), "sec_median": float(np.median(sec))}


def table_suites(recs, st) -> str:
    rows = ["| 套件 | 任务 | 示范 | 1 / 2 / 3 / 4 段的任务数 | 50 条序列完全一致的任务 | 示范长度中位（5%–95%） |",
            "| --- | --- | --- | --- | --- | --- |"]
    for s in C.SUITES:
        rs = [r for r in recs if r["suite"] == s]
        nb = st["tasks_by_nseg"][s]
        T = st["_T_suite"][s]
        rows.append(f"| {C.SUITE_ZH[s]} | {len(rs)} | {sum(r['n'] for r in rs):,} | {nb[1]} / {nb[2]} / {nb[3]} / {nb[4]} | "
                    f"{st['consistent_by_suite'][s]}/{len(rs)} | {s1(med(T))} s（{s1(pct(T, 5))}–{s1(pct(T, 95))}） |")
    nb = st["tasks_by_nseg_total"]
    T = np.concatenate(list(st["_T_suite"].values()))
    rows.append(f"| **合计** | **{st['tasks']}** | **{st['demos']:,}** | **{nb[1]} / {nb[2]} / {nb[3]} / {nb[4]}** | "
                f"**{st['consistent_tasks']}/{st['tasks']}** | **{s1(med(T))} s（{s1(pct(T, 5))}–{s1(pct(T, 95))}）** |")
    return "\n".join(rows)


def table_roles(recs) -> str:
    order = ["留出 S1", "留出 S2", "留出 O1", "留出 O2", "门槛 TS1", "门槛 TS2", "门槛 TO1", "门槛 TO2"]
    by = {r["role"]: r for r in recs if r["role"]}
    rows = ["| 角色 | 任务 | 子任务 | 一致 | 每段平均时长 | 边界时刻的 10%–90% 范围 | 示范长度中位 |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for role in order:
        r = by[role]
        md = r["durs"].mean(0) / HZ
        rng = "；".join(f"{s1(np.percentile(r['ends'][:, k] / HZ, 10))}–{s1(np.percentile(r['ends'][:, k] / HZ, 90))} s"
                       for k in range(len(r["mode"])))
        rows.append(f"| {role} | {C.SUITE_ZH[r['suite']]} {r['idx']}：{r['language']} | "
                    f"{' → '.join(C.subtask_zh(n) for n in r['mode'])} | {r['n_mode']}/{r['n']} | "
                    f"{' / '.join(s1(x) + ' s' for x in md)} | {rng} | {s1(np.median(r['T_all']) / HZ)} s |")
    return "\n".join(rows)


def report(recs, st, sel, nums) -> str:
    gen = nums["generated_at_utc"]
    fam = {f: {"median": med(v), "p5": pct(v, 5), "p95": pct(v, 95)} for f, v in st["_dur"].items()}
    cv = {f: {"median": med(v)} for f, v in st["_cv"].items()}
    cvT = {"median": med(st["_cv_T"])}
    nb = st["tasks_by_nseg_total"]
    T = {s: {"median": med(v)} for s, v in st["_T_suite"].items()}
    T_all = med(np.concatenate(list(st["_T_suite"].values())))
    lg = late_grasp_example(recs)
    anat, akey = sel["anatomy"]
    af = anatomy_facts(anat, akey)
    n_iss = sum(bool(d["issues"]) for r in recs for d in r["demos"])
    iss_4 = sum(bool(d["issues"]) for r in recs if r["suite"] != "libero_90" for d in r["demos"])
    dev = sum(d["seq"] != r["mode"] for r in recs for d in r["demos"])
    tie_r = next(r for r in recs if r["tie"])
    dev_no_tie = sum(d["seq"] != r["mode"] for r in recs if not r["tie"] for d in r["demos"])
    dev_and_iss = sum(d["seq"] != r["mode"] and bool(d["issues"]) for r in recs if not r["tie"] for d in r["demos"])
    split_sp = sum("split" in d["issues"] for r in recs if r["suite"] == "libero_spatial" for d in r["demos"])
    kinds = {}
    for r in recs:
        for d in r["demos"]:
            for k in d["issues"]:
                kinds[k] = kinds.get(k, 0) + 1
    n_tags = sum(kinds.values())
    top = st["shared_names_top"]
    roles = {r["role"]: r for r in recs if r["role"]}
    s1r = roles["留出 S1"]
    held = sel["heldout"]
    held_ok = all(r["n_mode"] == r["n"] and len(r["mode"]) == 2 for r in held)
    held_T = [np.median(r["T_all"]) / HZ for r in held]
    gnd = [r for r in recs if r["suite"] == "libero_goal" and len(r["mode"]) == 1]
    l10 = [r for r in recs if r["suite"] == "libero_10"]
    l10_4 = [r for r in l10 if len(r["mode"]) == 4]
    l10_3 = [r for r in l10 if len(r["mode"]) == 3]
    l10_2 = [r for r in l10 if len(r["mode"]) == 2]
    sp_s = [r for r in recs if r["suite"] == "libero_spatial"]
    ob_s = [r for r in recs if r["suite"] == "libero_object"]
    sp_g, sp_p = (np.mean([r["durs"][:, k].mean() for r in sp_s]) / HZ for k in (0, 1))
    ob_g, ob_p = (np.mean([r["durs"][:, k].mean() for r in ob_s]) / HZ for k in (0, 1))
    n_milk = sum(1 for r in recs if "grasp milk_1" in r["mode"])
    n_tom = sum(1 for r in recs if "grasp tomato_sauce_1" in r["mode"])
    n_bowl = sum(1 for r in recs if "grasp akita_black_bowl_1" in r["mode"])
    multi = {s: sum(1 for r in recs if r["suite"] == s and len(r["mode"]) >= 3) for s in C.SUITES}
    n_multi = sum(multi.values())
    tr_sp, tr_ob = transport_cm(recs, "libero_spatial"), transport_cm(recs, "libero_object")
    ibs = internal_boundary_spread(recs)
    order_top = sorted(((sum("order" in d["issues"] for d in r["demos"]), r) for r in recs), key=lambda x: -x[0])
    order_top = [(k, r) for k, r in order_top if k > 0]
    s1_sp = boundary_spread(s1r)
    s1_w = [float(np.percentile(s1r["ends"][:, k] / HZ, 90) - np.percentile(s1r["ends"][:, k] / HZ, 10))
            for k in range(len(s1r["mode"]))]
    paths = [(r, boundary_spread(r)) for r in sel["paths"]]
    missed_tie = sum("missed_grasp" in d["issues"] for d in tie_r["demos"])
    missed_other = [(r, sum("missed_grasp" in d["issues"] for d in r["demos"])) for r in recs if not r["tie"]]
    missed_other = [(r, k) for r, k in missed_other if k]
    cl = af["closures"]
    miss = af["min_cm"][:-1]

    def name90(r):
        return f"{C.scene_code(r['task'])} · 90-{r['idx']}" if r["suite"] == "libero_90" else D.tag(r)

    order_txt = "，".join(f"{name90(r)}「{r['language']}」{k} 条" for k, r in order_top[:4])
    multi_txt = "，".join(f"{C.SUITE_ZH[s]} {v} 个" for s, v in multi.items() if v)

    md = f"""# LIBERO 子任务划分数据：可视化

生成时间 {gen} UTC。图和数字都由 `src/make.py` 从下面三类文件算出。只读这些文件，没有改动别的目录：

- 子任务标签：`embodied_icl/outputs/subtasks/libero_raw/<suite>/<task>.json`，130 个文件，一个任务一个。
- 画面和末端轨迹：`shared/datasets/libero_original_hdf5/<suite>/<task>_demo.hdf5`（第三人称相机、手腕相机、末端位置、夹爪）。
- 任务编号：LIBERO 官方的 `libero_suite_task_map.py`。下文 "Spatial 3" 指 Spatial 套件官方顺序里的第 3 个任务（从 0 数）。

12-03 的报告 `reports/libero_subtask_labels_20261203/REPORT.md` 讲标签是怎么算出来的、对不对。这份只看数据本身：每个任务切成哪几段，每段多长，50 条示范之间差多少，边界那一刻的画面是什么。

## 0. 结论

- **规模。** {st['tasks']} 个任务、{st['demos']:,} 条示范，共 {st['subtasks_total']:,} 个子任务，{st['unique_names']} 个不同的子任务名。名字就是 BDDL 谓词，例如 `grasp akita_black_bowl_1`（抓黑碗）、`on akita_black_bowl_1 plate_1`（黑碗放到盘子上）。
- **结构。** 按任务数，1 段的 {nb[1]} 个，2 段的 {nb[2]} 个，3 段的 {nb[3]} 个，4 段的 {nb[4]} 个。Spatial 和 Object 的 20 个任务全是"抓 X → 放 X"两段。3、4 段的 {n_multi} 个任务里，{multi_txt}。
- **一致性。** {st['consistent_tasks']}/{st['tasks']} 个任务的 50 条示范子任务序列完全相同。其余 8 个任务共 {dev} 条示范和本任务最常见的序列不同。除去平底锅任务打平的 {tie_r['n'] - tie_r['n_mode']} 条，剩下 {dev_no_tie} 条{'全' if dev_and_iss == dev_no_tie else f'有 {dev_and_iss} 条'}在 12-03 报告的问题清单里。
- **时长。** 示范长度中位 {s1(T_all)} s，LIBERO-10 最长，中位 {s1(T['libero_10']['median'])} s。一段的时长中位：抓取 {s1(fam['grasp']['median'])} s（含伸手），放置 {s1(fam['place']['median'])} s（含搬运），开关类 {s1(fam['articulation']['median'])} s。
- **示范之间差多少。** 同一任务里同一位置的一段，时长在示范之间的变异系数中位：抓取 {cv['grasp']['median']:.2f}，放置 {cv['place']['median']:.2f}，开关类 {cv['articulation']['median']:.2f}。按时间比例对齐示范的话，同一个中间边界在示范里的相对位置，10%–90% 范围的宽度中位是 {ibs['frac_median']:.2f} 个示范长度（{ibs['n']} 个中间边界）。要把不同示范的同一个动作节点对上，得按子任务边界对齐。
- **我们实验用的 4 个留出任务**（S1、S2、O1、O2）{"都是两段，50 条示范序列完全一致" if held_ok else "见第 5 节"}，示范长度中位分别是 {"、".join(s1(x) for x in held_T)} s。各看 8 条示范，"抓 X"结束那一步的手腕画面里，物体都卡在两指之间（图 6）。
- **图里能看到的已知问题。** 12-03 报告列出的 {n_iss} 条问题示范在甘特图里用 ◆ 标出，4 个标准套件 {iss_4} 条，LIBERO-90 {n_iss - iss_4} 条。最显眼的是 Spatial 里伸得很长的橙色条：抓着碗的时候指垫接触断开超过 10 步，抓取段被拆成两段，"抓 X"的结束点晚了。Spatial 有 {split_sp} 条这样的示范，全数据 {kinds.get('split', 0)} 条。

{table_suites(recs, st)}

## 1. 一条示范怎么读

![一条示范](figures/fig1_one_demo.jpg)

*图 1　{D.tag(anat)}「{anat['language']}」{akey}（选取规则：LIBERO-10 官方顺序的第一个任务，demo_0）。上两行是开始和每个子任务结束那一步的画面，边框颜色是子任务类型。中间是子任务时间轴，虚线连到对应的画面。下面三行是两指间距（灰底是夹爪闭合指令）、末端高度和末端速度，竖虚线是子任务边界。*

- 每条示范切成首尾相接的几段，第 k 段是 `[start, end)`，单位是控制步，20 步 = 1 秒。最后一段结束以后、录制结束之前的几步不属于任何子任务，图里画成灰色。
- **"抓 X"在物体被夹住的那一步结束。** 判定是两个指垫都碰到物体，或者物体比开始时高 2 cm 以上并且在末端附近（12-03 报告 §2.2）。这一段从上一段结束算起，所以包含伸手、对准和没夹住的尝试。图 1 的第一段就是这样：这一段里夹爪合了 {len(cl)} 次，在第 {"、".join(str(a) for a, _ in cl)} 步（{"、".join(f"{a / HZ:.2f}" for a, _ in cl)} s）。前 {len(miss)} 次两指间距最小到 {"、".join(f"{m:.1f} cm" for m in miss)}，比夹着字母汤时的 {af['hold_cm']:.1f} cm 小得多，说明两指之间没有东西。最后一次合上以后间距停在 {af['hold_cm']:.1f} cm，第 {af['e1']} 步（{af['e1'] / HZ:.2f} s）判定抓住，第一段结束。
- **"放 X 到 Y"在 On/In 谓词成立、并且一直保持到最后的那一步结束。** 图 1 第三列，字母汤已经在篮子里。
- **开关类**（开、关抽屉和微波炉门，开、关炉子）在 LIBERO 自己的谓词越过阈值的那一步结束，例如抽屉拉出超过 14 cm。
- 同一任务里第二个物体的两段画成浅色，方便看顺序。
- 画面和步的对应：标签的第 e 步是录制的第 e 个仿真状态。HDF5 里的 `obs[t]` 是执行第 t 个动作以后录的，所以第 e 步的画面取 `obs[e-1]`。核对过：`obs/joint_states[t]` 和 `states[t+1]` 里的关节角逐位相同。

## 2. 130 个任务各切成哪几段

![4 个标准套件](figures/fig2a_atlas_4suites.png)

*图 2a　Spatial、Object、Goal、LIBERO-10 的 40 个任务，一行一个。条是按最常见序列的示范算出的每段平均时长，灰色是目标完成以后。条下面的细线是每个边界在示范之间的 10%–90% 范围，颜色和结束的那一段相同。右边是"序列和最常见序列相同的示范数 · 示范长度中位"。红字是留出任务，蓝字是训练任务里的门槛任务（`pi0_check/GOAL.md` 第 78、85 行）。*

- **Spatial、Object：** 都是"抓 → 放"。Spatial 的抓取段平均 {s1(sp_g)} s、放置段 {s1(sp_p)} s；Object 是 {s1(ob_g)} s 和 {s1(ob_p)} s。Object 的放置段更长，搬得也更远：抓住和放好这两个时刻，末端的水平距离中位 {tr_ob:.0f} cm，Spatial 是 {tr_sp:.0f} cm。
- **Goal：** {len(gnd)} 个任务只有 1 段（{"、".join(r['language'] for r in gnd)}）。Goal 3「open the top drawer and put the bowl inside」的 BDDL 目标只写了"碗在上层抽屉里"，标注器补了隐含步骤"打开上层抽屉"（紫色）。全数据只有这一个任务用了隐含步骤。
- **LIBERO-10：** {len(l10_4)} 个 4 段（两个物体，各抓一次、放一次），{len(l10_3)} 个 3 段（一个开关类步骤加一次抓放），{len(l10_2)} 个 2 段（{l10_2[0]['language'] if l10_2 else '-'}）。
- **平底锅任务**（LIBERO-90 {name90(tie_r)}「{tie_r['language']}」）：50 条里 {tie_r['n'] - tie_r['n_mode']} 条有"抓平底锅"、{tie_r['n_mode']} 条没有，打平。最常见序列沿用 12-03 报告的取法，算作 1 段。12-03 报告认为没有抓取的那 {tie_r['n_mode']} 条是漏标：锅是拖着走的，两个指垫没有同时夹住，也没抬高 2 cm。

![LIBERO-90](figures/fig2b_atlas_libero90.png)

*图 2b　LIBERO-90 的 90 个任务，按厨房（K）、客厅（L）、书房（St）和场景号排，场景之间有细线分隔。读法同图 2a。*

## 3. 每条示范的划分

![Spatial 和 Object](figures/fig3a_gantt_spatial_object.png)

*图 3a　Spatial 和 Object：每个面板是一个任务的 50 条示范，一行一条，从上到下由短到长。红箭头：这条示范的子任务序列和多数不同。黑菱形：12-03 报告列出的问题示范，标题里 ◆ 后面是条数。*

![Goal 和 LIBERO-10](figures/fig3b_gantt_goal_10.png)

*图 3b　Goal 和 LIBERO-10，读法同图 3a。每个套件用自己的横轴范围。*

![LIBERO-90](figures/fig4_gantt_libero90.png)

*图 4　LIBERO-90 的 90 个任务，读法同图 3a，横轴统一。标题是红色的任务有示范和多数序列不同。*

- **Spatial 里伸得很长的橙色条**是"抓取段被拆开"：抓着碗的时候指垫接触断开超过 10 步，标注器取"放置前最后一段抓取"的开始做边界，"抓 X"就一直延伸到第二段抓取开始。全数据 {kinds.get('split', 0)} 条，CapPro 只在它的训练集里修了其中 13 条（12-03 报告 §4.2）。
- **顺序和多数不同**最多的任务：{order_txt}。多数是因为先完成的那个谓词后来断开过（碗没放稳，或者抽屉退回到 14 cm 以内），完成时刻要等它重新稳定，于是排到了后面的步骤之后（12-03 报告 §3.2）。
- **红箭头和 ◆：** 除平底锅任务外，序列和多数不同的 {dev_no_tie} 条示范里 {dev_and_iss} 条在 12-03 的清单里。平底锅任务打平，没有画红箭头，◆ 标的是没有"抓平底锅"的那 {missed_tie} 条。
- ◆ 的 5 类：顺序和多数不同 {kinds.get('order', 0)}，抓取段被拆开 {kinds.get('split', 0)}，误判抓取 {kinds.get('false_grasp', 0)}，漏了抓取 {kinds.get('missed_grasp', 0)}（平底锅 {missed_tie}，其余在 {"、".join(f"{name90(r)}「{r['language']}」{k} 条" for r, k in missed_other)}），漏了隐含步骤 {kinds.get('implicit', 0)}。合计 {n_tags} 个，有 {n_tags - n_iss} 条示范同时属于两类，所以是 {n_iss} 条示范。

## 4. 边界那一刻的画面

每个任务取 demo_0（固定规则），画开始和每个子任务结束那一步的第三人称画面，边框颜色是子任务类型。demo_0 如果在 12-03 的问题清单里，标题上方用红字写出问题。

![Spatial 和 Object 的关键帧](figures/fig5a_keyframes_spatial_object.jpg)

*图 5a　Spatial（左）和 Object（右）。*

![Goal 和 LIBERO-10 的关键帧](figures/fig5b_keyframes_goal_10.jpg)

*图 5b　Goal（左）和 LIBERO-10（右）。Goal 9「put the wine bottle on the rack」的 demo_0 是 12-03 报告查出的误判抓取："抓酒瓶"结束时夹爪没有拿着瓶子。*

![LIBERO-90 关键帧 1](figures/fig5c_keyframes_libero90_1.jpg)

*图 5c　LIBERO-90 第 1–30 个（顺序同图 2b）。*

![LIBERO-90 关键帧 2](figures/fig5d_keyframes_libero90_2.jpg)

*图 5d　LIBERO-90 第 31–60 个。*

![LIBERO-90 关键帧 3](figures/fig5e_keyframes_libero90_3.jpg)

*图 5e　LIBERO-90 第 61–90 个。*

- 我逐张看了这 5 张图。画面是 128×128 的原始分辨率，只看得出大的错误，例如抓取边界时夹爪离物体很远，或者放置边界时物体还没到目标附近。这样的错误没有看到。
- 只看边界那一帧，看不出边界来得太晚。例如图 5c 的 K4 · 90-27「{lg['rec']['language']}」demo_0，画面里"抓酒瓶"结束时夹爪确实在瓶子上，但这已经是 {lg['end'] / HZ:.2f} s。标签里的第一段抓取是 {lg['g0'] / HZ:.2f}–{lg['g1'] / HZ:.2f} s：这段时间两个指垫一直碰着瓶子（第 {lg['pad'][0]}–{lg['pad'][1] - 1} 步），两指间距中位 {lg['width_cm']:.1f} cm，到 {lg['opened'] / HZ:.2f} s 松开夹爪时，末端已经带着瓶子水平移动了 {lg['dxy_cm']:.0f} cm、升高了 {lg['dz_cm']:.0f} cm；"酒瓶在酒架上"在 {lg['first_on'] / HZ:.2f} s 就第一次成立了。按"物体刚被抓住的那一步"，"抓酒瓶"应该在 {lg['g0'] / HZ:.2f} s 结束。12-03 报告之后做的抓取规则复查（`reports/libero_subtask_labels_20261203/cache/grasp_rule_cases.json`，上面的指垫接触也取自这里）把它归为 `{lg['category']}`：松手以后，"抬高 + 离末端近"的备用规则又判成抓住。那份报告的问题清单还没有按复查更新，所以这里的 ◆ 没有标它。

## 5. 留出任务：同一个边界在 8 条示范里

![留出任务的边界](figures/fig6_heldout_boundaries.jpg)

*图 6　S1、S2、O1、O2 的 demo_0–demo_7（固定规则）。每个任务三行："抓 X"结束时的第三人称画面和手腕画面，"放 X"结束时的第三人称画面。*

- 32 张"抓 X"结束的手腕画面里，物体都卡在画面底部的两指之间：黑碗是碗沿卡在两指间，牛奶盒和番茄酱罐在两指正中。32 张"放 X"结束的第三人称画面里，夹爪都在盘子或篮子正上方；按标签，这一步物体已经在盘子上或篮子里，画面里被夹爪挡住了一部分。不同示范里的同一个子任务边界，对应的是同一个动作节点。
- 边界的时刻在示范之间不同，范围见下表。

{table_roles(recs)}

## 6. 末端轨迹

![末端轨迹](figures/fig7_paths.png)

*图 7　四个任务的全部 50 条示范（选取规则：S1、O1、图 1 的任务、LIBERO-10 官方顺序里第一个有开关类步骤的任务）。左：末端的俯视轨迹（世界坐标），按子任务着色，灰点是开始，黑点是子任务结束。右：末端高度随时间变化。*

- 抓取边界的黑点在俯视图里聚成一小团（物体的位置），在高度图里落在末端高度的低谷；放置边界的黑点聚在目标上方。
- 边界处末端的水平位置，离 50 条示范中心点的距离（中位数）："""
    for r, spl in paths:
        md += f"\n  - {D.tag(r)}：" + "；".join(f"{C.subtask_zh(x['name'])} {x['median_cm']:.1f} cm" for x in spl)
    md += f"""
- 以 S1 为例，"{C.subtask_zh(s1r['mode'][0])}"和"{C.subtask_zh(s1r['mode'][1])}"结束时刻的 10%–90% 范围分别宽 {s1_w[0]:.1f} s 和 {s1_w[1]:.1f} s，结束时末端位置离中心点中位 {s1_sp[0]['median_cm']:.1f} cm 和 {s1_sp[1]['median_cm']:.1f} cm。

## 7. 统计

![统计](figures/fig8_stats.png)

*图 8　(a) 每个套件里任务的段数。(b) 示范长度。(c) 各类子任务的时长，全部 {st['subtasks_total']:,} 段。(d) 同一任务、同一位置的一段，时长在示范之间的变异系数（只用序列和最常见序列相同、并且这样的示范不少于 10 条的任务），以及整条示范长度的变异系数。*

- 示范长度中位：Spatial {s1(T['libero_spatial']['median'])} s，Object {s1(T['libero_object']['median'])} s，Goal {s1(T['libero_goal']['median'])} s，LIBERO-10 {s1(T['libero_10']['median'])} s，LIBERO-90 {s1(T['libero_90']['median'])} s。
- 一段的时长（5%–95%）：抓取 {s1(fam['grasp']['p5'])}–{s1(fam['grasp']['p95'])} s，放置 {s1(fam['place']['p5'])}–{s1(fam['place']['p95'])} s，开关类 {s1(fam['articulation']['p5'])}–{s1(fam['articulation']['p95'])} s。
- 整条示范长度的变异系数中位 {cvT['median']:.2f}，比单独一段（{cv['place']['median']:.2f}–{cv['grasp']['median']:.2f}）小。
- 按示范数，1 段的 {st['demos_by_nseg'].get(1, 0):,} 条，2 段的 {st['demos_by_nseg'].get(2, 0):,} 条，3 段的 {st['demos_by_nseg'].get(3, 0):,} 条，4 段的 {st['demos_by_nseg'].get(4, 0):,} 条。

![子任务名](figures/fig9_names.png)

*图 9　(a) 按谓词，不同的子任务名有多少个。(b) 被最多任务的最常见序列共用的 20 个名字，按套件分色。名字是 BDDL 实例名：同名在不同场景里是同一类物体、同一个角色，位置不一定相同。*

- {st['unique_names']} 个名字里，{st['shared_names_in_2plus_tasks']} 个出现在至少 2 个任务里。最常见的是「{top[0]['zh']}」（{top[0]['tasks']} 个任务）、「{top[1]['zh']}」（{top[1]['tasks']} 个）、「{top[2]['zh']}」（{top[2]['tasks']} 个）。
- 4 个留出任务的第一段在别的任务里也有同名的段：「抓黑碗」（S1、S2）出现在 {n_bowl} 个任务里，「抓牛奶」（O1）{n_milk} 个，「抓番茄酱罐」（O2）{n_tom} 个，都含留出任务自己。

## 8. 和 12-03 报告的关系

- 12-03 报告讲做法（逐步读仿真状态，按谓词和抓取切段）、检查（重跑、对照夹爪、对照人手示范）和已知问题（5 类，{n_iss} 条示范）。这份没有重新检查，只把那份清单里的示范标了出来。
- 那份报告留下的两件事这里没有处理：问题清单按之后的复查更新（第 4 节的例子），以及抓取规则要不要改。

## 9. 文件和复现

| 文件 | 内容 |
| --- | --- |
| `REPORT.md` | 本报告，图在 `figures/` |
| `REPORT_inline.md` | 同一份报告，图片以 base64 内嵌，单个文件就能看 |
| `numbers.json` | 报告里的数字、选取规则，以及每个任务的序列、平均时长和边界范围 |
| `per_task.csv` | 130 个任务一行一个：段数、一致性、中文和 BDDL 的子任务序列、每段平均时长 |
| `src/` | `data.py` 读标签和 HDF5，`figs_data.py`、`figs_frames.py` 画图，`report_text.py` 写报告，`make.py` 是入口 |

```bash
cd /high_perf_store3/users/fuhu/zero-wam/reports/libero_subtasks_viz_20261205
mkdir -p tmp && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \\
    /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make.py && rm -rf tmp
```

只用 CPU，只写本目录。
"""
    return md

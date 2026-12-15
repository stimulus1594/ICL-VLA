"""REPORT.md of layout_test (GOAL.md section 7), written from numbers.json (layout_report.compute), checks.json and
repro.json. Every number in the report comes from these files; the conclusion section only uses numbers that also
appear in the tables above it."""

from __future__ import annotations

import json
import socket
import time

import layout_report as R

HEAD = R.git_describe(R.LT)


def _succ_cell(N, m, p, k):
    c = N["cells"].get(f"{m}/{p}/{k}")
    return "—" if c is None else f"{c['success']}/{c['n']}"


def _agg_cell(N, m, p, name, ci=True):
    a = N["agg"].get(f"{m}/{p}/{name}")
    if a is None:
        return "—"
    s = f"{a['success']}/{a['n']} = {100 * a['success'] / a['n']:.1f}%"
    return s + (f" [{100 * a['wilson'][0]:.1f}–{100 * a['wilson'][1]:.1f}%]" if ci else "")


def success_tables(N) -> list[str]:
    out = []
    for m in R.MODELS:
        held = [k for k in R.HELD if k in R.MODEL_TASKS[m]]
        train = [k for k in R.TRAIN if k in R.MODEL_TASKS[m]]
        cols = held + (["留出合计 [Wilson 95%]", "其中 O1+O2"] if held else []) + train + (["训练合计 [Wilson 95%]"] if train else [])
        out += [f"**{R.LABEL[m]}**", "", "| 扰动 | " + " | ".join(cols) + " |", "|" + " --- |" * (len(cols) + 1)]
        for p in R.PERTURBS:
            row = [_succ_cell(N, m, p, k) if p in R.perturbs_of(k) else "—" for k in held]
            if held:
                row += [_agg_cell(N, m, p, "held"), _agg_cell(N, m, p, "held_object", ci=False)]
            row += [_succ_cell(N, m, p, k) for k in train]
            if train:
                row += [_agg_cell(N, m, p, "train")]
            out.append(f"| {p}（{R.P_DESC[p]}） | " + " | ".join(row) + " |")
        out.append("")
    return out


def mcnemar_tables(N) -> list[str]:
    out = ["每格：只有不动时成功 / 只有扰动后成功（配对数），双侧精确 McNemar 的 p。留出合计按（任务，初始状态）配对，"
           "swap 只有 O1、O2 两个任务（100 对），shift 有 4 个任务（200 对）。", "",
           "| 模型 | 扰动 | 留出合计 | S1 | S2 | O1 | O2 | 训练合计 | TO1 | TO2 |", "|" + " --- |" * 10]

    def cell(key):
        a = N["agg"].get(key)
        if a is None:
            return "—"
        mc = a["mcnemar"]
        return f"{mc['only_none']} / {mc['only_perturbed']}（{mc['pairs']}），p = {R.fmt_p(mc['p'])}"

    for m in R.MODELS:
        for p in R.PERTURBS[1:]:
            row = [cell(f"{m}/{p}/held")] + [cell(f"{m}/{p}/{k}") for k in R.HELD] + [cell(f"{m}/{p}/train")] + \
                  [cell(f"{m}/{p}/{k}") for k in R.TRAIN]
            if all(x == "—" for x in row):
                continue
            out.append(f"| {R.SHORT[m]} | {p} | " + " | ".join(row) + " |")
    out.append("")
    return out


def _lifted(c, target):
    if not c["lifted"]:
        return "无"
    return "、".join(f"{R.OBJ_DESC.get(n, n)} {v}" for n, v in c["lifted"].items())


def where_tables(N) -> list[str]:
    out = ["夹爪第一次合上（夹爪指令由开变合的那一步）时末端的 xy，离目标物体老位置（不扰动时它落稳的位置）更近还是离新位置"
           "（它实际落稳的位置）更近；`none` 时两者相同，只记合上没有。中位距离用来看合上点是真的在某个位置上，还是两边都不靠"
           "（碗是捏着碗沿抓的，`none` 行的中位距离就是正常抓取时合上点离碗心多远）。合上时离末端最近的物体按物体中心算。抬起：最大抬高超过 5 cm 的物体及次数。"
           "swap 时另列换到老位置上的那个物体被抬起、被放进篮子的次数。", ""]
    for m in R.MODELS:
        out += [f"**{R.LABEL[m]}**", "",
                "| 任务 | 扰动 | 成功 | 离老位置更近 | 离新位置更近 | 没合上 | 合上点到老 / 新位置的中位距离（cm） | 合上时离末端最近的物体（次数） | 抬起过的物体（次数） | 换过去的物体：抬起 / 放进篮子 |",
                "|" + " --- |" * 10]
        for k in R.MODEL_TASKS[m]:
            for p in R.perturbs_of(k):
                c = N["cells"][f"{m}/{p}/{k}"]
                fc = c["first_close"]
                if p == "none":
                    old, new = f"（合上 {fc['closed']}）", "—"
                else:
                    old, new = str(fc["old"]), str(fc["new"])
                dist = "—" if c["median_dist_old_cm"] is None else f"{c['median_dist_old_cm']} / {c['median_dist_new_cm']}"
                sw = f"{R.OBJ_DESC[c['partner']]}：{c['partner_lifted']} / {c['partner_in_basket']}" if p == "swap" else "—"
                near = "—" if not c["nearest_at_close"] else "、".join(
                    f"{R.OBJ_DESC.get(n, n)} {v}" for n, v in c["nearest_at_close"].items())
                out.append(f"| {k} | {p} | {c['success']}/{c['n']} | {old} | {new} | {fc['none']} | {dist} | {near} | "
                           f"{_lifted(c, c['target'])} | {sw} |")
        out.append("")
    return out


def comparison_table(N) -> list[str]:
    out = ["同一扰动下各模型的成功（不动 → 扰动，下降多少）和第一次合上离老位置、新位置更近的次数，分母是合上过的次数（没合上的不算）。", "",
           "| 扰动 | 任务 | " + " | ".join(R.SHORT[m] for m in R.MODELS) + " |", "|" + " --- |" * (len(R.MODELS) + 2)]
    for p in R.PERTURBS[1:]:
        for name, desc in (("held", "留出"), ("train", "训练")):
            row = []
            for m in R.MODELS:
                a = N["agg"].get(f"{m}/{p}/{name}")
                if a is None:
                    row.append("—")
                    continue
                fc = a["first_close"]
                closed = fc.get("old", 0) + fc.get("new", 0)
                row.append(f"{a['none_success']} → {a['success']}（−{a['drop']}）/{a['n']}；离老位置更近 "
                           f"{fc.get('old', 0)}/{closed}（{R.pct(fc.get('old', 0), closed)}），离新位置更近 {fc.get('new', 0)}/{closed}")
            tasks = N["agg"].get(f"cf_a2/{p}/{name}", {}).get("tasks") or next(
                (N["agg"][f"{m}/{p}/{name}"]["tasks"] for m in R.MODELS if f"{m}/{p}/{name}" in N["agg"]), [])
            out.append(f"| {p} | {desc}（{'、'.join(tasks)}） | " + " | ".join(row) + " |")
    out.append("")
    return out


def fate_table(N) -> list[str]:
    out = ["按（任务，初始状态）配对：不动时成功的那些试验，扰动以后还成功的有多少，失败的里面第一次合上离老位置更近、离新位置更近、"
           "没合上的各多少。括号里的比例都以不动时成功的次数为分母。", "",
           "| 模型 | 扰动 | 任务 | 不动时成功 | 扰动后仍成功（比例） | 丢掉（比例） | 失败：离老位置更近 | 失败：离新位置更近 | 失败：没合上 |",
           "|" + " --- |" * 9]
    for m in R.MODELS:
        for p in R.PERTURBS[1:]:
            for name, desc in (("held", "留出"), ("train", "训练")):
                a = N["agg"].get(f"{m}/{p}/{name}")
                if a is None:
                    continue
                f = a["none_success_fate"]
                kept, n0 = f.get("success", 0), a["none_success"]
                fo, fn, fx = f.get("fail_old", 0), f.get("fail_new", 0), f.get("fail_none", 0)

                def fr(x):
                    return f"{x}/{n0}（{R.pct(x, n0)}）"

                out.append(f"| {R.SHORT[m]} | {p} | {desc}（{'、'.join(a['tasks'])}） | {n0} | {fr(kept)} | {fr(n0 - kept)} | "
                           f"{fr(fo)} | {fr(fn)} | {fx} |")
    out.append("")
    return out


def layout_table(N) -> list[str]:
    out = ["从 M2 的 `layout.json` 统计（每个（任务，扰动）取一个模型的文件；核对时确认了所有模型拿到的位移逐个相同）。"
           "位移：shift 是每个物体的水平位移，swap 是两个物体之间的距离。老新位置间距：目标物体落稳后离它不扰动时落稳位置的距离。", "",
           "| 任务 | 扰动 | 位移 最小 / 平均 / 最大（cm） | 满足间距条件 | 退路（间距最大的方向） | 最小中心距（cm） | 最小外接框间隙（cm） | 落稳检查否决的方向 | 老新位置间距 最小 / 平均 / 最大（cm） | 用到的方向（编号×45°：次数） |",
           "|" + " --- |" * 10]
    for k in R.TASKS:
        for p in R.perturbs_of(k):
            if p == "none":
                continue
            s = N["layout"][f"{p}/{k}"]
            d = s["distance_cm"]
            sep = s["old_new_separation_cm"]
            dirs = "—" if not s["directions"] else "、".join(f"{a}:{b}" for a, b in s["directions"].items())
            out.append(f"| {k} | {p} | {d[0]} / {d[1]} / {d[2]} | {s['condition_met']}/{s['n']} | {s['fallback']} | "
                       f"{s['min_center_dist_cm']} | {s['min_footprint_gap_cm']} | {s['settle_rejections']} | "
                       f"{sep[0]} / {sep[1]} / {sep[2]} | {dirs} |")
    out.append("")
    return out


def repro_table(rp) -> list[str]:
    out = ["`none` 和以前同样协议的结果逐个初始状态比较（成功与否和所用步数）。以前的结果和路径复制在 "
           "`outputs/report/previous_results.json`。", "",
           "| 模型 | 任务 | 应该一致？ | 以前 | 这次 | 成功一致的初始状态 | 成功和步数都一致 | 不一致的初始状态 | 以前的渲染 |",
           "|" + " --- |" * 9]
    for r in rp["rows"]:
        diff = "无" if not r["differ_init_states"] else "、".join(map(str, r["differ_init_states"][:12])) + (
            " …" if len(r["differ_init_states"]) > 12 else "")
        exp = {True: "是", False: "否", None: "不确定"}[r["expected_equal"]]
        out.append(f"| {R.SHORT[r['model']]} | {r['task']} | {exp} | "
                   f"{r['previous_success']}/50 | {r['new_success']}/50 | {r['same_success']}/50 | "
                   f"{r['same_success_and_steps']}/50 | {diff} | {r['note']} |")
    vh = rp["vid_a_robot_held_total"]
    exp = [f"{R.SHORT[r['model']]} {r['task']}" for r in rp["rows"] if r["expected_equal"]]
    unk = [f"{R.SHORT[x.split('/')[0]]} {x.split('/')[1]}" for x in rp["unknown_identical"]]
    out += ["", f"应该一致的 {rp['n_expected_equal']} 格（{'、'.join(exp)}）里有 {rp['n_expected_equal_identical']} 格逐个初始状态完全一致"
            f"（成功与否和步数都一样），vid_a_robot 留出 4 个任务合计 {vh['new']}/200（以前 {vh['previous']}/200）。"
            + ("渲染方式没记录的 " + "、".join(unk) + " 也完全一致，说明当时也用了渲染修正。" if unk else "")
            + "S1、S2 以前是原始渲染，这次用了渲染修正，结果不同，以这次的 `none` 为基准；B0 的 TO1、TO2 同理。", ""]
    return out


def write_report(N: dict, conclusions=None) -> None:
    checks = json.loads((R.REP / "checks.json").read_text())
    rp = json.loads((R.REP / "repro.json").read_text())
    if conclusions is None:
        from layout_conclusions import conclusions as conclusions
    lines = [
        "# ContextFlow 是不是在重放示范轨迹？——改动物体位置的评测（layout_test）",
        "",
        f"生成：{time.strftime('%F %T', time.gmtime())} UTC，{socket.gethostname()}，`python -m layout_report report`"
        f"（`$LT` 仓库 {HEAD}）。评测代码：包装模块 `layout_eval`（tag `{R.WRAPPER_TAG}`），模型代码 `code_cf`"
        "（tag `demo_swap_m1`）和 `code_vid`（tag `video_icl_m2`），都没有改。",
        "",
        "数据：`outputs/eval/<模型>/<扰动>/<suite>/task_XX.json`（模型的评测脚本照常写出）和 `task_XX.layout.json`"
        "（包装模块写出，每次试验的扰动和记录）。本报告的所有数都由 `lib/layout_report.py` 从这些文件算出，汇总在 "
        "`outputs/report/numbers.json`；核对 `outputs/report/checks.json`，复现检查 `outputs/report/repro.json`。",
        "",
        "## 0. 设置",
        "",
        "| 模型 | 代码 | checkpoint | 示范和指令 | 测的任务 |",
        "| --- | --- | --- | --- | --- |",
        "| CF-A'（`cf_a2`） | code_cf | `contextflow_pi05/outputs/checkpoints/cf_a2/run/19999` | 本任务固定示范（`--demo task`），给指令 | S1 S2 O1 O2 TO1 TO2 |",
        "| `cf_a2_demo_siglip` | code_cf | `contextflow_pi05/outputs/checkpoints/cf_a2_demo_siglip/run/19999` | 同上 | S1 S2 O1 O2 TO1 TO2 |",
        "| B1（`--config b0`） | code_cf | `contextflow_pi05/outputs/checkpoints/b1_paper/<任务>/99`（用这条示范微调 100 步，lr 2.5e-6） | 只给指令 | S1 S2 O1 O2 |",
        "| `vid_a_robot` | code_vid | `video_icl/outputs/checkpoints/vid_a_robot/s42/19999` | 本任务的机器人俯视视频（`--demo robot_video`），不给指令 | S1 S2 O1 O2 TO1 TO2 |",
        "| B0（`--config b0`） | code_cf | `contextflow_pi05/outputs/checkpoints/b0/run/29999` | 只给指令 | TO1 TO2 |",
        "",
        "- 任务：S1 = libero_spatial 3（碗在饼干盒上），S2 = libero_spatial 8（碗在盘子旁边），O1 = libero_object 7（牛奶），"
        "O2 = libero_object 5（番茄酱罐），TO1 = libero_object 9（橙汁，训练任务），TO2 = libero_object 4（番茄酱瓶，训练任务）。",
        "- 协议：每格 50 次，初始状态 0–49，env seed 7，每 5 步重新规划，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，"
        "`MUJOCO_EGL_DEVICE_ID` = `CUDA_VISIBLE_DEVICES`；6 个任务都用纹理颜色修正后的渲染（`eicl.cf_colorspace_eval` 的补丁）。成功按 LIBERO 本任务的目标判断。",
        "- 扰动（`set_init_state` 之后、10 步等待之前，`set_joint_qpos` 改自由关节的 xy，`sim.forward()`）：",
        "  - `shift5` / `shift10`：Object 任务把目标物体水平挪 5 / 10 cm；Spatial 任务把目标碗连同参照物（S1 饼干盒、S2 盘子）一起挪。",
        "  - `swap`（只有 Object 任务）：目标物体和指定物体交换水平位置，各自保留高度和朝向：O1 牛奶↔番茄酱罐，O2 番茄酱罐↔牛奶，TO1 橙汁↔番茄酱瓶，TO2 番茄酱瓶↔牛奶。",
        "  - 方向：8 个方向，起始方向 `np.random.default_rng([0, 初始状态编号]).integers(8)`，逆时针找第一个满足条件的方向。",
        "  - 条件（阈值按物体尺寸调整过）：移动物体的中心到其他每个可移动物体的中心不小于 8 cm；移动物体的水平外接框和其他每个可移动物体、"
        "固定物体的外接框之间至少 1 cm（盘子、碗、饼干盒、篮子比 8 cm 宽，只看中心距会重叠）；中心在 bddl 放置区域（去掉放柜子、炉子的区域）"
        "合起来的范围内，Spatial 还要外接框在桌面内；另加落稳检查：在仿真数据的副本上空跑 10 步等待，移动的物体要落在"
        "「不扰动时落稳的位置 + 位移」的 1 cm 内，没移动的物体要落在不扰动时的位置 1 cm 内"
        f"（S2 有 {N['native_settle']['S2']['n_over_1cm']}/{N['native_settle']['S2']['n']} 个初始状态不扰动时碗就在 10 步等待里被盘子推开 "
        f"{N['native_settle']['S2']['min_over_1cm_cm']}–{N['native_settle']['S2']['max_cm']} cm，见 `none` 的 `layout.json`，扰动不能改变这个推动）。",
        "- 记录的定义：目标物体的**老位置**是不扰动时它落稳的位置（10 步等待之后），**新位置**是它实际落稳的位置；"
        "**合上**是夹爪指令（动作最后一维）由 ≤0 变成 >0 的第一个策略步（robosuite 按符号开合，正数合，仿真核对过），记这一步动作执行前的末端位置；"
        "**抬起**是物体比 10 步等待之后的高度高出 5 cm 以上。",
        "",
        f"核对（M2）：{checks['n_ok']}/{checks['n_cells']} 个格子通过（50 次、初始状态 0–49、seed 7、replan 5、config、checkpoint、"
        "示范、指令、扰动名、包装版本 `layout_m1`、模型代码版本、渲染修正、两种文件的试验逐个对应、所有模型拿到的位移逐个相同、每次扰动都满足条件）。",
        "",
        "## 1. 成功率",
        "",
        "每格是成功次数 / 50；合计给 Wilson 95% 区间。swap 只在 Object 任务上做，所以 swap 的留出合计只有 O1+O2（100 次），和 `none` 比时看「其中 O1+O2」一列。",
        "",
        *success_tables(N),
        "## 2. 配对检验（每个扰动对 `none`）",
        "",
        *mcnemar_tables(N),
        "## 3. 去了哪里",
        "",
        *where_tables(N),
        "## 4. 方法对比",
        "",
        *comparison_table(N),
        "### 不动时成功的试验在扰动后怎样了",
        "",
        *fate_table(N),
        "## 5. 扰动统计",
        "",
        *layout_table(N),
        "## 6. 复现检查",
        "",
        *repro_table(rp),
        "## 7. 结论",
        "",
        *conclusions(N, rp),
        "",
    ]
    (R.REP / "REPORT.md").write_text("\n".join(lines))
    print("outputs/report/REPORT.md written")

"""REPORT_EXT.md of the extension task (GOAL_EXT.md section 6, X3), from $CO/outputs/eval/ext/report/numbers_ext.json
and checks_ext.json (ext_report.py report). The conclusions are in ext_conclusions.py."""

from __future__ import annotations

import json
import socket
import time

import ext_report as X

COND_DESC = {"rt_none": "不动 + 平移后的示范", "rt_shift5": "挪 5 cm + 平移后的示范", "rt_shift10": "挪 10 cm + 平移后的示范",
             "rt_swap": "交换 + 平移后的示范", "arrays_identity": "数据集原样数组走新字段（等价检查）",
             "no_prompt": "不给指令（示范照常）", "no_demo": "去掉示范（示范掩码全关，给指令）",
             "demo_ep2": "换成本任务第 2 条 episode 的示范", "demo_ep3": "换成本任务第 3 条 episode 的示范"}
GDESC = {"held": "留出合计", "held_object": "O1+O2", "held_spatial": "S1+S2"}
PROBE_ROWS = [("task", "all_task", "本任务示范"), ("images", "img_mm", "只换图像"), ("states", "state_mm", "只换状态"),
              ("actions", "act_mm", "只换动作"), ("states_actions", "state_act_mm", "状态和动作都换"),
              ("all", "all_mm", "全换"), ("no_demo", "no_demo", "去掉示范"), ("no_prompt", None, "去掉指令")]


def ci(x) -> str:
    return f"[{100 * x[0]:.1f}–{100 * x[1]:.1f}%]"


def frac(k, n) -> str:
    return f"{k}/{n}（{100 * k / n:.0f}%）" if n else "—"


def pt(r) -> str:
    return f"{r['only_a']} / {r['only_b']}（{r['pairs']}），p = {X.fmt_p(r['p'])}"


class W:
    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, s: str = "") -> None:
        self.lines.append(s)

    def table(self, head, rows) -> None:
        self("| " + " | ".join(head) + " |")
        self("| " + " | ".join("---" for _ in head) + " |")
        for r in rows:
            self("| " + " | ".join(str(x) for x in r) + " |")
        self()


def sec_setup(w: W, N: dict, chk: dict) -> None:
    w("## 0. 设置")
    w()
    w("- **和主任务的关系**：同一台机器、同一个会话，在主任务 M2 跑完以后做。官方服务端、客户端、颜色修正和 `layout_eval` 全部用主任务按 tag `official_m1` 固定的代码（`$EXT/core`，只读导入）；本任务只在它的两个扩展点上加一层（服务端 `build_demo`、客户端请求构造），代码在 `$EXT/lib`（`$EXT` 仓库，tag `ext_m1`）。relayout 的 `retarget_arrays` 从 `$EXT/relayout_code`（提交 f7a82b9）导入。")
    w("- **协议**：和主任务 M2b 相同：run1，我们的评测循环（`code_cf` tag `demo_swap_m1`），颜色修正，`layout_eval`（tag `layout_m1`），50 个初始状态，seed 7，每 5 步重新规划；除「不给指令」以外都给真实指令。每个格子一个新起的服务端。")
    w("- **条件**：")
    for c in X.CONDS:
        w(f"  - `{c}`：{COND_DESC[c]}。")
    w("- **平移的做法**（照 relayout R7）：每次试验第一次推理时（10 步等待之后）从仿真器读出目标物体和放置物当前落稳的位置，减去它们在示范自己的场景里的位置（`relayout/outputs/retarget/demo_sources.json`）得到 d_T、d_P；用 `retarget_arrays` 改写 A8 示范的完整状态和动作序列（改写的基础数组从 LeRobot 数据集读，和服务端读的是同一处，和 relayout 用的 libero4 数组逐位相同，最大差值 0，`outputs/eval/ext/report/arrays_check_x0.json`），通过请求字段 `demo_arrays` 发给服务端；服务端替换示范 episode 的状态和动作行后按官方方法取 128 步、归一化，图像不变。每次试验的 d_T、d_P 和改写后数组的 sha1 记在结果文件的 `retrieval` 里。")
    w("- **去掉示范**：请求字段 `demo_off` 让服务端把示范图像、状态、动作的掩码全设成 False（模型的压缩器和注意力读这些掩码，掩码全关时示范不参与计算；单元测试：换掉示范内容输出逐位不变）。")
    w(f"- **核对（X2）**：{chk['n_ok']}/{chk['n_cells']} 个格子通过（50 次、初始状态 0–49、seed 7、replan 5、条件名、扰动名、渲染、run、官方提交号、`$EXT` / core / layout_lib 版本、服务端报告的示范来源；平移格子的位移和 layout_test 的同一格逐次相同，每次的 d_T 和 `layout.json` 里落稳的位置一致）（`outputs/eval/ext/report/checks_ext.json`）。")
    a = chk.get("arrays_identity_vs_main_none_O2")
    if a:
        w(f"- **等价检查**：`arrays_identity`（O2，数据集原样的状态和动作通过新字段发送）和主任务的 `none` O2 逐个初始状态比较：成功与否一致 {a['same_success']}/50，成功与否和步数都一致 {a['same_success_and_steps']}/50（{a['b']}/50 对 {a['a']}/50）。")
    w()


def sec_rt(w: W, N: dict) -> None:
    RT, C = N["rt"], N["cells"]
    w("## 1. 平移后的示范")
    w()
    w("**成功率**（每格 /50；合计带 Wilson 95% 区间）。「不平移」是主任务同一扰动的格子（`outputs/eval/official/`），CF\\* 两列来自 layout_test 的 `cf_a2` 和 relayout 的 `cf_a2_rt`。")
    w()
    rows = []
    for rc in X.RT:
        p = X.COND_PERTURB[rc]
        for g in ("held", "held_object") + tuple(X.HELD):
            r = RT.get(f"{rc}/{g}")
            if not r or (rc == "rt_swap" and g == "held"):
                continue
            if g in X.HELD and rc == "rt_swap" and g not in ("O1", "O2"):
                continue
            rows.append([p, GDESC.get(g, g), f"{r['success']}/{r['n']} {ci(r['wilson'])}", f"{r.get('official_success', '—')}/{r['n']}",
                         pt(r["paired_rt_vs_official"]) if "paired_rt_vs_official" in r else "—",
                         f"{r.get('cf_a2_success', '—')}/{r['n']}", f"{r.get('cf_a2_rt_success', '—')}/{r['n']}"])
    w.table(["扰动", "任务", "官方 + 平移", "官方不平移", "平移后 / 不平移：只有平移成功 / 只有不平移成功（配对），p", "CF\\*", "CF\\* + 平移"], rows)
    w("**第一次合上离老位置、新位置更近的次数**（老位置：不扰动时目标物体落稳的位置；新位置：它实际落稳的位置；`none` 时两者相同）")
    w()
    rows = []
    for rc in X.RT[1:]:
        p = X.COND_PERTURB[rc]
        g = "held_object" if rc == "rt_swap" else "held"
        r = RT.get(f"{rc}/{g}")
        if not r:
            continue
        f, fo = r["first_close"], r.get("official_first_close", {})
        fc, fcr = r.get("cf_a2_first_close", {}), r.get("cf_a2_rt_first_close", {})
        rows.append([p, GDESC[g], f"{f.get('old', 0)} / {f.get('new', 0)}", f"{fo.get('old', 0)} / {fo.get('new', 0)}",
                     f"{fc.get('old', 0)} / {fc.get('new', 0)}", f"{fcr.get('old', 0)} / {fcr.get('new', 0)}"])
    w.table(["扰动", "任务", "官方 + 平移：老 / 新", "官方不平移：老 / 新", "CF\\*：老 / 新", "CF\\* + 平移：老 / 新"], rows)
    w("**挪 10 cm 时，不动时成功的试验变成去老位置而失败的比例**（分母是同一模型、同一示范处理方式不扰动时成功的次数：平移的以 `rt_none` 为准，不平移的以主任务 `none` 为准，和 relayout R7 的算法相同）")
    w()
    rows = []
    for g in ("held", "held_object", "held_spatial") + tuple(X.HELD):
        r = RT.get(f"rt_shift10/{g}")
        if not r:
            continue
        fr, fo, fc = r.get("fate_vs_rt_none"), r.get("official_fate_vs_official_none"), r.get("cf_a2_rt_fate")
        cell = lambda f: (f"去老位置失败 {frac(f.get('fail_old', 0), f['base_success'])}，保住 {frac(f.get('success', 0), f['base_success'])}" if f else "—")  # noqa: E731
        rows.append([GDESC.get(g, g), cell(fr), cell(fo), cell(fc)])
    w.table(["任务", "官方 + 平移", "官方不平移", "CF\\* + 平移"], rows)
    w("**交换时换到老位置的物体**（O1+O2）：")
    w()
    rows = []
    for k in ("O1", "O2"):
        c, o = C.get(f"ext/rt_swap/{k}"), C.get(f"official/swap/{k}")
        if c and o:
            rows.append([k, f"{c['success']}/50", f"{c.get('partner_lifted')} / {c.get('partner_in_basket')}", f"{c.get('target_lifted')}",
                         f"{o['success']}/50", f"{o.get('partner_lifted')} / {o.get('partner_in_basket')}", f"{o.get('target_lifted')}"])
    w.table(["任务", "官方 + 平移：成功", "换过去的物体 抬起 / 放进篮子", "目标物体被抬起", "官方不平移：成功", "换过去的物体 抬起 / 放进篮子", "目标物体被抬起"], rows)
    w("**位移**（每次试验读出的 |d_T| 和 |d_P|，最小 / 平均 / 最大，cm）：")
    w()
    rows = []
    for rc in X.RT:
        for k in X.cond_tasks(rc):
            c = C.get(f"ext/{rc}/{k}")
            if c and "d_target_cm" in c:
                rows.append([rc, k, " / ".join(map(str, c["d_target_cm"])), " / ".join(map(str, c["d_place_cm"]))])
    w.table(["条件", "任务", "|d_T|", "|d_P|"], rows)


def sec_other(w: W, N: dict) -> None:
    O, S = N["other"], N["cf_side"]
    w("## 2. 指令和示范的对照、换一条示范")
    w()
    w("每格是成功次数 /50，括号里是对主任务 `none`（本任务示范、给指令，`outputs/eval/official/none/`）的配对：只有 `none` 成功 / 只有本条件成功，McNemar p。")
    w()
    rows = []
    for cond in X.OTHER:
        r = [COND_DESC[cond]]
        for k in X.HELD:
            x = O.get(f"{cond}/{k}")
            r.append(f"{x['success']}（{x['paired_none_vs_cond']['only_a']} / {x['paired_none_vs_cond']['only_b']}，p = {X.fmt_p(x['paired_none_vs_cond']['p'])}）" if x else "—")
        x = O.get(f"{cond}/held")
        r.append(f"{x['success']}/200（{pt(x['paired_none_vs_cond'])}）" if x else "—")
        rows.append(r)
    base = [O.get(f"no_prompt/{k}", {}).get("none") for k in X.HELD]
    rows.insert(0, ["主任务 `none`（本任务示范，给指令）"] + [f"{b}" for b in base] + [f"{sum(b or 0 for b in base)}/200"])
    w.table(["条件", "S1", "S2", "O1", "O2", "留出合计"], rows)
    w("**以前的模型的同类结果**（`contextflow_pi05/outputs/eval/`；这些结果的 S1、S2 是原始渲染，和这里的颜色修正不同，只能并排看）：")
    w()
    rows = []
    for key, desc in (("CF-R/no_demo", "CF-R 无示范（c2）"), ("CF-R/no_prompt", "CF-R 不给指令（c4）"),
                      ("CF-P/no_demo", "CF-P 无示范（c2）"), ("CF-P/no_prompt", "CF-P 不给指令（c4）"),
                      ("CF*+DS/no_demo", "CF\\*+DS 无示范")):
        x = S.get(key)
        if x:
            rows.append([desc] + [x["per_task"].get(k, "—") for k in X.HELD] + [f"{x['total']}/200", f"`{x['dir']}`"])
    w.table(["模型和条件", "S1", "S2", "O1", "O2", "合计", "目录"], rows)


def sec_probe(w: W, N: dict) -> None:
    P = N["probe"]
    if "official" not in P:
        return
    w("## 3. 离线探针")
    w()
    w("查询帧照搬 demo_swap 的 `cf_a2.json`（每个留出任务 24 帧，来自 3 条不是测试示范的 episode），观测和真值动作取自 LeRobot 数据集的同一帧；指标是前 5 步预测动作（7 维，环境单位）相对本任务示范时的预测的平均绝对变化（change），和相对真值的平均绝对误差（MAE）。同一查询帧的所有变体用同一个噪声。CF\\* 和 CF\\*+DS 的数来自 `demo_swap/outputs/probe/`。")
    w()
    tasks = ["S1", "S2", "O1", "O2"]
    rows = []
    for ours, cf, desc in PROBE_ROWS[1:]:
        r = [desc]
        for k in tasks:
            o = P["official"][k][ours]["change"]
            c = P["cf_a2"][k][cf]["change"] if cf else None
            d = P["cf_a2_demo_siglip"][k][cf]["change"] if cf else None
            r.append(f"{o:.4f} / {c:.4f} / {d:.4f}" if cf else f"{o:.4f} / — / —")
        rows.append(r)
    w.table(["变体（change：官方 / CF\\* / CF\\*+DS）"] + tasks, rows)
    rows = []
    for ours, cf, desc in PROBE_ROWS:
        r = [desc]
        for k in tasks:
            o = P["official"][k][ours]["mae"]
            c = P["cf_a2"][k][cf]["mae"] if cf else None
            r.append(f"{o:.4f} / {c:.4f}" if cf else f"{o:.4f} / —")
        rows.append(r)
    w.table(["变体（MAE 对真值：官方 / CF\\*）"] + tasks, rows)


def write_report(N: dict) -> None:
    chk = json.loads((X.XREP / "checks_ext.json").read_text())
    w = W()
    w("# 官方 ContextFlow 怎样使用示范——平移后的示范、去掉指令或示范、换一条示范、离线探针（cf_official 扩展）")
    w()
    w(f"生成：{time.strftime('%F %T', time.gmtime())} UTC，{socket.gethostname()}，`python -m ext_report report`（`$EXT` 仓库 {N['ext_version']}）。"
      "所有数都由 `ext/lib/ext_report.py` 从结果文件算出，汇总在 `outputs/eval/ext/report/numbers_ext.json`（每格附结果文件路径），核对在 `outputs/eval/ext/report/checks_ext.json`。"
      "结果文件：`outputs/eval/ext/<条件>/<suite>/task_XX.json` 和 `task_XX.layout.json`，探针 `outputs/eval/ext/probe/official.{json,txt}`。")
    w()
    sec_setup(w, N, chk)
    sec_rt(w, N)
    sec_other(w, N)
    sec_probe(w, N)
    try:
        from ext_conclusions import conclusions

        w.lines += conclusions(N, chk)
    except ImportError:
        w("## 4. 结论")
        w()
        w("（待写）")
    (X.CO / "outputs" / "report" / "REPORT_EXT.md").write_text("\n".join(w.lines) + "\n")
    print("outputs/report/REPORT_EXT.md written")

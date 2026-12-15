"""REPORT.md of cf_official (GOAL.md section 7), written from outputs/report/numbers.json and checks.json by
official_report.py report. Table layout of sections 3-4 follows layout_test lib/layout_report_md.py at e60d758."""

from __future__ import annotations

import json
import socket
import time

import official_report as R

SRC_ORDER = ["official", "cf_a2", "cf_a2_demo_siglip", "b1", "vid_a_robot", "b0", "replay_open", "replay_state"]
GROUP_DESC = {"held": "留出（S1、S2、O1、O2）", "held_object": "留出 Object（O1、O2）", "held_spatial": "留出 Spatial（S1、S2）",
              "train": "训练（TO1、TO2）"}
COND_DESC = {"task": "本任务示范", "images": "只换图像", "states": "只换状态", "actions": "只换动作",
             "states_actions": "状态和动作都换", "all": "全换（配对任务的整条示范）"}


def ci(lo_hi) -> str:
    lo, hi = lo_hi
    return f"[{100 * lo:.1f}–{100 * hi:.1f}%]"


def frac(k, n) -> str:
    return f"{k}/{n}（{100 * k / n:.0f}%）" if n else "—"


def kn(c) -> str:
    return f"{c['success']}/{c['n']}" if c else "—"


def objs(d: dict, top: int = 3) -> str:
    items = sorted(d.items(), key=lambda x: -x[1])[:top]
    return "、".join(f"{R.OBJ_DESC.get(n, n)} {v}" for n, v in items) if items else "—"


def ptest(r: dict, a="a", b="b") -> str:
    return f"{r['only_a']} / {r['only_b']}（{r['pairs']}），p = {R.fmt_p(r['p'])}"


class W:
    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, s: str = "") -> None:
        self.lines.append(s)

    def table(self, head: list[str], rows: list[list[str]]) -> None:
        self("| " + " | ".join(head) + " |")
        self("| " + " | ".join("---" for _ in head) + " |")
        for r in rows:
            self("| " + " | ".join(str(x) for x in r) + " |")
        self()


# ----------------------------------------------------------------------------------------------------------------------

def sec_setup(w: W, N: dict, chk: dict) -> None:
    import official_report as R  # noqa: F811

    m2a = N["m2a"]
    w("## 0. 设置")
    w()
    w("**版本和来源**")
    w()
    w("- 官方代码：`$CO/code_official`，提交 c6dee891f0afd520aec5a8869891e9b06b99f856，LIBERO 子模块 f78abd68ee283de9f9be3c8f7e2a9ad60246e95c（PROGRESS.md M0）。官方文件一个没改：服务端的离线设置、示范替换和我们的客户端都是 `$CO/lib` 里的外挂模块（`$CO` 仓库 tag `official_m1`）。")
    w("- 权重：`$CO/checkpoints/ContextFlow/ContextFlow_run{1,2,3}/19999`，每个文件的大小和 sha256 都和 MANIFEST 一致（`outputs/report/manifest_check_m0.json`，M0 的 `logs/m0/manifest_check.json` 的副本）。MANIFEST 的 sha256：" +
      "；".join(f"{r} `{R.manifest_sha(r)[:16]}…`" for r in R.RUNS) + "。")
    w("- 服务端环境 `tools/fallback_env`（`--system-site-packages` 的 venv，底座 `conda_envs/openpi`）：Python 3.11.16，jax / jaxlib 0.5.3（uv.lock 是 0.5.0），flax 0.10.2，orbax-checkpoint 0.11.13（lock 0.11.1），transformers 4.53.2（lock 4.48.1），lerobot @6674e368（和 lock 相同），torch 2.7.1+cu126。float32 推理：`JAX_DEFAULT_MATMUL_PRECISION=float32`、`inference_dtype=float32`。")
    w("- 客户端环境 `conda_envs/openpi`：mujoco 3.8.1，robosuite 1.4.1。官方客户端要求的 Python 3.8 环境（mujoco 3.2.3）没有建，M2a 在这个环境里跑官方的 `main_incontext.py`，所以 M2a 只是近似官方流程（mujoco 版本不同）。mujoco 3.8.1 会把 LIBERO 的一张纹理按 sRGB 处理，画面比训练数据暗；`eicl.cf_colorspace_eval` 的颜色修正把所有文件纹理设成 linear。M0 在 O2 第 0 个初始状态上和 LeRobot episode 821 的第 0 帧比：不修正平均像素差 0.158（官方子模块和我们的 LIBERO 渲染逐位相同），修正后 0.027（`outputs/report/render_consistency_m0.json`）。")
    w("- 官方客户端在我们的环境里加载初始状态要 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`（torch 2.7.1 的 `torch.load` 默认 `weights_only=True`，子模块没传这个参数）。")
    w()
    w("**离线设置和示范**")
    w()
    w("- 服务端在进程里把配置改成 `policy_local_files_only=True`（官方默认 False 会去 HF hub 查数据集版本，离线时报错）。这是环境上的必要改动，不影响模型和示范；M2a 也一样做了。lerobot @6674e368 的数据集根目录取自 `LEROBOT_HOME`（未设，默认 `~/.cache/huggingface/lerobot`，即 shared 里的 LeRobot 数据），服务端只读那里；M0 和 M2 之后核对过 shared 里没有新文件（PROGRESS.md）。")
    dl = []
    for j in m2a["jobs"].values():
        dl += [(d["task_index"], d["episodes"][0]) for d in j["demo_log_lines"]]
    w(f"- 示范：服务端每个任务取第一条 episode。M2a 服务端日志里的示范（task_index → episode）：{', '.join(f'{ti} → {ep}' for ti, ep in sorted(set(dl)))}，"
      "和任务书第 1.2 节的表一致（S1 1278、S2 1280、O1 814、O2 821）。M2b 的服务端每次推理都在返回里写明示范三个部分各来自哪个 episode，每个结果文件的 `demo.part_episodes` 都核对过。")
    w("- 和 CF\\* 的已知差别：官方从 π0 base 初始化，CF\\* 从 π0.5；官方训练 32 个任务，CF\\* 36 个（多出的 4 个里有一个要拿番茄酱罐，即 O2 的目标物体）；示范取帧官方向下取整（`np.linspace(..., dtype=int)`），CF\\* 四舍五入：8 帧里 S1、S2、O1、O2、TO1 各有 3 帧不同，128 步状态和动作里 O1、O2、TO1、TO2 各有 63 步不同（S1、S2 短于 128 步，每一步都用，`outputs/report/demo_positions_m1.json`，单元测试写出的 `logs/m1/demo_positions.json` 的副本）。")
    w()
    w("**两个评测流程**")
    w()
    w("- M2a（官方流程）：官方服务端 `scripts/serve_policy.py`（只加离线设置）加官方客户端 `examples/libero/main_incontext.py`（不改，在同一进程里先打颜色修正补丁再用 runpy 运行），每个 suite 一个服务端进程、一个客户端进程，测 suite 里的两个留出任务，各 50 次，seed 7，等待 10 步，每 5 步重新规划。客户端只发观测、指令、task_index 和 `split: test`，示范由服务端自己取。录像每个任务留前 5 次。每次试验的成败从客户端写录像时的文件名记下（`<suite>.episodes.json`）。")
    w("- M2b（我们的协议）：我们的评测循环 `libero_icl.eval_libero.run_task`（`code_cf`，tag `demo_swap_m1`）、包装模块 `layout_eval`（tag `layout_m1`）、颜色修正（渲染对照的格子除外）、50 个初始状态、seed 7、每 5 步重新规划、给真实指令；客户端 `OfficialPolicy` 发的请求和 `main_incontext.py` 对同一观测发的逐位相同（单元测试），状态按官方客户端用 float64。每个格子一个新起的服务端（`serve_official.py`，不带新字段时和官方服务端输出逐位相同，单元测试），所以每格的随机数序列都从头开始。")
    w()
    w("**核对（M2）**")
    w()
    w(f"- M2b：{chk['n_ok']}/{chk['n_cells']} 个格子通过（50 次、初始状态 0–49、seed 7、replan 5、扰动名、示范替换、渲染方式（结果文件和 layout.json 的纹理颜色空间都对）、run、checkpoint 和 MANIFEST 哈希、官方提交号、`$CO` 和 `layout_lib` 的版本、服务端报告的示范 episode、两种文件逐次对应；扰动格子的位移和 layout_test 的同一格逐次相同、每次都满足间距和落稳条件）（`outputs/report/checks.json`）。")
    w(f"- M2a：{chk['m2a_ok']}/{chk['m2a_n']} 个作业通过（每个任务 50 次并且逐次记下了成败、成功数和官方结果 JSON 一致、前 5 次的录像、服务端日志的示范 episode、MANIFEST 哈希和官方提交号）。")
    d = m2a.get("determinism_o2")
    if d:
        w(f"- 确定性（M2a）：run1 开修正的 O2 完整再跑一次：{d['first']}/50 → {d['repeat']}/50，成功与否一致 {d['same_success']}/50，成功与否和步数都一致 {d['same_success_and_steps']}/50" +
          ("。" if not d["differ"] else f"，不一致的初始状态 {', '.join(map(str, d['differ'][:12]))}。"))
    d = chk.get("determinism_m2b_o2")
    if d:
        w(f"- 确定性（M2b）：O2 `none` 完整再跑一次：{d['a']}/50 → {d['b']}/50，成功与否一致 {d['same_success']}/50，成功与否和步数都一致 {d['same_success_and_steps']}/50" +
          ("。" if not d["differ"] else f"，不一致的初始状态 {', '.join(map(str, d['differ'][:12]))}。"))
    w()


def sec_m2a(w: W, N: dict) -> None:
    m2a = N["m2a"]
    runs = m2a["runs"]
    w("## 1. M2a：官方流程对论文")
    w()
    w("每格是成功次数 / 50 和 Wilson 95% 区间；论文的数是 86 / 42 / 76 / 90%，即 43、21、38、45 次。")
    w()
    head = ["任务", "论文"] + [n.replace("_colorspace_linear", " 开修正").replace("_default", " 不开修正") for n in R.M2A_NAMES if n in runs]
    rows = []
    for k in R.HELD:
        r = [k, f"{R.PAPER[k]}/50"]
        for n in R.M2A_NAMES:
            if n in runs:
                t = runs[n]["tasks"][k]
                inside = t["wilson"][0] <= R.PAPER[k] / 50 <= t["wilson"][1]
                r.append(f"{t['success']}/50 {ci(t['wilson'])}" + ("" if inside else " ✗"))
        rows.append(r)
    r = ["合计", "147/200"]
    for n in R.M2A_NAMES:
        if n in runs:
            r.append(f"{runs[n]['total']}/200 {ci(runs[n]['total_wilson'])}")
    rows.append(r)
    w.table(head, rows)
    w("✗：论文的数落在这次的 95% 区间之外。")
    w()
    a = m2a.get("across_runs_fix")
    if a:
        w("三个 run（开修正）的平均和极差：" + "，".join(f"{k} 平均 {a[k]['mean']:.1f}（{a[k]['min']}–{a[k]['max']}）" for k in R.HELD) +
          f"，合计平均 {a['total']['mean']:.1f}/200（{a['total']['min']}–{a['total']['max']}）。")
        sc = m2a["stop_condition"]
        w(f"论文值落在区间外的任务数：" + "，".join(f"{n.split('_')[0]} {v} 个" for n, v in sc["per_run"].items()) +
          f"。任务书第 9 节的停止条件（三个 run 每个都有 2 个或更多任务在区间外）{'成立' if sc['triggered'] else '不成立'}。")
        w()


def sec_protocol(w: W, N: dict) -> None:
    P = N["protocol"]
    w("## 2. 协议对照")
    w()
    w("同一个 run1、不扰动、本任务示范，换评测流程和渲染。M2a 用官方客户端（每个 suite 一个服务端进程连续测两个任务，所以第二个任务的随机数序列接着第一个任务往下走），M2b 用我们的客户端（每格一个新服务端）。配对是按初始状态：成功一致 / 成功和步数都一致。")
    w()
    rows = []
    for k in R.HELD:
        p = P.get(k, {})
        f1 = p.get("paired_m2a_run1_colorspace_linear_vs_m2b_none")
        f2 = p.get("paired_m2a_run1_default_vs_m2b_render_default")
        fd = p.get("paired_fix_vs_default")
        rows.append([k, f"{p.get('m2a_run1_colorspace_linear', '—')}/50", f"{p.get('m2b_none', '—')}/50",
                     f"{p.get('m2a_run1_default', '—')}/50", f"{p.get('m2b_render_default', '—')}/50",
                     f"{f1['same_success']}/50，{f1['same_success_and_steps']}/50" if f1 else "—",
                     f"{f2['same_success']}/50，{f2['same_success_and_steps']}/50" if f2 else "—",
                     ptest(fd) if fd else "—"])
    tot = lambda key: sum(P[k].get(key, 0) for k in R.HELD)  # noqa: E731
    fds = [P[k]["paired_fix_vs_default"] for k in R.HELD if "paired_fix_vs_default" in P[k]]
    rows.append(["合计", f"{tot('m2a_run1_colorspace_linear')}/200", f"{tot('m2b_none')}/200", f"{tot('m2a_run1_default')}/200",
                 f"{tot('m2b_render_default')}/200", "", "", ptest(R.paired_sum(fds)) if len(fds) == 4 else "—"])
    w.table(["任务", "M2a 开修正", "M2b 开修正（`none`）", "M2a 不开修正", "M2b 不开修正（渲染对照）",
             "M2a↔M2b 开修正：成功一致，成功和步数都一致", "M2a↔M2b 不开修正：同左", "M2b 开修正 / 不开修正：只有开修正成功 / 只有不开修正成功（配对），McNemar p"], rows)


def success_table(w: W, N: dict, src: str, keys: list[str]) -> None:
    C = N["cells"]
    head = ["扰动"] + keys + ["留出合计 [Wilson 95%]", "其中 O1+O2"] + (["训练合计 [Wilson 95%]"] if set(R.TRAIN) & set(keys) else [])
    rows = []
    for p in R.PERTURBS:
        r = [f"{p}（{R.P_DESC[p]}）"]
        for k in keys:
            c = C.get(f"{src}/{p}/{k}")
            r.append(kn(c) if p in R.perturbs_of(k) else "—")
        a = N["agg"].get(f"{src}/{p}/held")
        ao = N["agg"].get(f"{src}/{p}/held_object")
        r.append(f"{a['success']}/{a['n']} = {100 * a['success'] / a['n']:.1f}% {ci(a['wilson'])}" if a and p != "swap" else
                 (f"{ao['success']}/{ao['n']} = {100 * ao['success'] / ao['n']:.1f}% {ci(ao['wilson'])}" if ao and p == "swap" else "—"))
        r.append(f"{ao['success']}/{ao['n']} = {100 * ao['success'] / ao['n']:.1f}%" if ao else "—")
        if set(R.TRAIN) & set(keys):
            at = N["agg"].get(f"{src}/{p}/train")
            r.append(f"{at['success']}/{at['n']} = {100 * at['success'] / at['n']:.1f}% {ci(at['wilson'])}" if at else "—")
        rows.append(r)
    w.table(head, rows)


def sec_layout(w: W, N: dict, src: str = "official", title_prefix: str = "3") -> None:
    C, A = N["cells"], N["agg"]
    keys = R.HELD + R.TRAIN
    w(f"### {title_prefix}.1 成功率")
    w()
    w("每格是成功次数 / 50；合计给 Wilson 95% 区间。交换只在 Object 任务上做，所以交换的留出合计只有 O1+O2（100 次），和 `none` 比时看「其中 O1+O2」一列。")
    w()
    success_table(w, N, src, keys)
    w(f"### {title_prefix}.2 配对检验（每个扰动对 `none`）")
    w()
    w("每格：只有不动时成功 / 只有扰动后成功（配对数），双侧精确 McNemar 的 p。")
    w()
    rows = []
    for p in ["shift5", "shift10", "swap"]:
        r = [p]
        for g in ("held", "held_object", "held_spatial", "train"):
            a = A.get(f"{src}/{p}/{g}")
            r.append(f"{a['mcnemar']['only_none']} / {a['mcnemar']['only_perturbed']}（{a['mcnemar']['pairs']}），p = {R.fmt_p(a['mcnemar']['p'])}" if a else "—")
        for k in keys:
            a = A.get(f"{src}/{p}/{k}")
            r.append(f"{a['mcnemar']['only_none']} / {a['mcnemar']['only_perturbed']}，p = {R.fmt_p(a['mcnemar']['p'])}" if a else "—")
        rows.append(r)
    w.table(["扰动", "留出合计", "留出 Object", "留出 Spatial", "训练合计"] + keys, rows)
    w(f"### {title_prefix}.3 去了哪里")
    w()
    w("夹爪第一次合上（夹爪指令由开变合的那一步）时末端的 xy，离目标物体老位置（不扰动时它落稳的位置）更近还是离新位置（它实际落稳的位置）更近；`none` 时两者相同，只记合上没有。抬起：最大抬高超过 5 cm 的物体及次数。交换时另列换到老位置上的那个物体被抬起、被放进篮子的次数。定义和 layout_test 相同（`layout_eval` 的记录）。")
    w()
    rows = []
    for k in keys:
        for p in R.perturbs_of(k):
            c = C.get(f"{src}/{p}/{k}")
            if not c:
                continue
            fc = c["first_close"]
            rows.append([k, p, kn(c), f"（合上 {fc['closed']}）" if p == "none" else fc["old"], "—" if p == "none" else fc["new"],
                         fc["none"], f"{c['median_dist_old_cm']} / {c['median_dist_new_cm']}", objs(c["nearest_at_close"]),
                         objs(c["lifted"]),
                         f"{R.OBJ_DESC.get(c['partner'], c['partner'])}：{c['partner_lifted']} / {c['partner_in_basket']}" if p == "swap" and "partner" in c else "—"])
    w.table(["任务", "扰动", "成功", "离老位置更近", "离新位置更近", "没合上", "合上点到老 / 新位置的中位距离（cm）",
             "合上时离末端最近的物体（次数）", "抬起过的物体（次数）", "换过去的物体：抬起 / 放进篮子"], rows)
    w(f"### {title_prefix}.4 不动时成功的试验扰动后怎样了")
    w()
    w("按（任务，初始状态）配对：不动时成功的那些试验，扰动以后还成功的有多少，失败的里面第一次合上离老位置更近、离新位置更近、没合上的各多少。括号里的比例都以不动时成功的次数为分母。")
    w()
    rows = []
    for p in ["shift5", "shift10", "swap"]:
        for g in ("held", "held_object", "held_spatial", "train"):
            a = A.get(f"{src}/{p}/{g}")
            if not a or (p == "swap" and g in ("held", "held_spatial")):
                continue
            f, b = a["none_success_fate"], a["none_success"]
            rows.append([p, GROUP_DESC[g], b, frac(f.get("success", 0), b), frac(b - f.get("success", 0), b),
                         frac(f.get("fail_old", 0), b), frac(f.get("fail_new", 0), b), f.get("fail_none", 0)])
    w.table(["扰动", "任务", "不动时成功", "扰动后仍成功（比例）", "丢掉（比例）", "失败：离老位置更近", "失败：离新位置更近", "失败：没合上"], rows)
    w(f"### {title_prefix}.5 扰动统计")
    w()
    w("位移由 `layout_eval` 按初始状态确定，和 layout_test 的同一格逐次相同（M2 核对）。老新位置间距：目标物体落稳后离它不扰动时落稳位置的距离。")
    w()
    rows = []
    for k in keys:
        for p in R.perturbs_of(k):
            L = N["layout"].get(f"{p}/{k}")
            if L:
                rows.append([k, p, " / ".join(map(str, L["distance_cm"])), f"{L['condition_met']}/{L['n']}",
                             " / ".join(map(str, L["old_new_separation_cm"]))])
    w.table(["任务", "扰动", "位移 最小 / 平均 / 最大（cm）", "满足条件", "老新位置间距 最小 / 平均 / 最大（cm）"], rows)


def sec_compare(w: W, N: dict) -> None:
    A, CMP = N["agg"], N["compare"]
    w("## 4. 和其他方法比")
    w()
    w("同一协议（`layout_eval` tag `layout_m1`、颜色修正、同样的初始状态和扰动、A8 示范）下的已有结果：CF\\*（`cf_a2`）、CF\\*+DS（`cf_a2_demo_siglip`）、B1（用示范微调 100 步，评测时不给示范）、V-R（`vid_a_robot`，只给机器人视频）、B0（只给指令，只测训练任务），来自 `layout_test/outputs/eval/`；开环照抄示范动作（`replay_open`）和按示范状态跟踪（`replay_state`），来自 `relayout/outputs/eval/`。")
    w()
    w("**成功次数（不动 → 扰动）和第一次合上离老位置更近的比例**（分母是合上过的次数）")
    w()
    rows = []
    for p in ["none", "shift5", "shift10", "swap"]:
        for g in ("held", "held_object", "train"):
            if p == "swap" and g == "held":
                continue
            r = [p, GROUP_DESC[g]]
            for s in SRC_ORDER:
                a = A.get(f"{s}/{p}/{g}")
                if not a:
                    r.append("—")
                    continue
                fc = a["first_close"]
                cl = fc.get("old", 0) + fc.get("new", 0)
                if p == "none":
                    r.append(f"{a['success']}/{a['n']}")
                else:
                    r.append(f"{a['none_success']} → {a['success']}（−{a['drop']}）/{a['n']}；老 {fc.get('old', 0)}/{cl}")
            rows.append(r)
    w.table(["扰动", "任务"] + [R.SOURCES[s][0] for s in SRC_ORDER], rows)
    w("**官方 run1 对每个方法的配对检验**：只有官方成功 / 只有对方成功（配对数），McNemar p；按（任务，初始状态）配对。")
    w()
    rows = []
    for p in ["none", "shift5", "shift10", "swap"]:
        for g in ("held", "held_object", "held_spatial", "train"):
            if p == "swap" and g in ("held", "held_spatial"):
                continue
            r = [p, GROUP_DESC[g]]
            any_ = False
            for s in SRC_ORDER[1:]:
                c = CMP.get(f"{s}/{p}/{g}")
                r.append(f"{c['a']} 对 {c['b']}：{ptest(c)}" if c else "—")
                any_ |= c is not None
            if any_:
                rows.append(r)
    w.table(["扰动", "任务"] + [R.SOURCES[s][0] for s in SRC_ORDER[1:]], rows)
    w("**每个格子的配对检验**（官方 run1 成功次数对对方成功次数，只有官方成功 / 只有对方成功，McNemar p；/50）")
    w()
    rows = []
    for k in R.HELD + R.TRAIN:
        for p in R.perturbs_of(k):
            r = [k, p]
            for s in SRC_ORDER[1:]:
                c = CMP.get(f"{s}/{p}/{k}")
                r.append(f"{c['a']} 对 {c['b']}，{c['only_a']} / {c['only_b']}，p = {R.fmt_p(c['p'])}" if c else "—")
            rows.append(r)
    w.table(["任务", "扰动"] + [R.SOURCES[s][0] for s in SRC_ORDER[1:]], rows)
    w("**挪 10 cm 时，不动时成功的试验变成去老位置而失败的比例**（分母是该方法不动时成功的次数）")
    w()
    rows = []
    for g in ("held", "held_object", "held_spatial", "train"):
        r = [GROUP_DESC[g]]
        for s in SRC_ORDER:
            a = A.get(f"{s}/shift10/{g}")
            if a:
                f, b = a["none_success_fate"], a["none_success"]
                r.append(f"{frac(f.get('fail_old', 0), b)}；保住 {frac(f.get('success', 0), b)}")
            else:
                r.append("—")
        rows.append(r)
    w.table(["任务"] + [R.SOURCES[s][0] for s in SRC_ORDER], rows)


def sec_parts(w: W, N: dict) -> None:
    PT = N["parts"]
    w("## 5. 示范替换")
    w()
    w("示范的图像、状态、动作分别换成配对任务示范的同一部分（S1↔S2：1278↔1280，O1↔O2：814↔821），取帧和取步的方法不变（服务端用官方函数从被换的 episode 取）。成功按本任务的目标判断；「完成配对任务」是配对任务的目标在某一步成立（`eval_libero` 的 `OTHER_TASK`）。CF\\* 的结果来自 demo_swap（`demo_swap/outputs/eval/cf_a2/`），那里 S1、S2 是原始渲染，O1、O2 是颜色修正后的渲染；这里全部开颜色修正。所以 O1、O2 可以按初始状态配对，S1、S2 只并排列出。")
    w()
    rows = []
    for d in ["task"] + R.PARTS_CONDS:
        r = [COND_DESC[d]]
        for k in R.HELD:
            x = PT.get(f"{d}/{k}")
            r.append(f"{x['official']}（{x['official_other']}）对 {x.get('cf', '—')}（{x.get('cf_other', '—')}）" if x else "—")
        x = PT.get(f"{d}/held")
        r.append(f"{x['official']}（{x['official_other']}）对 {x['cf']}（{x['cf_other']}）" if x else "—")
        y = PT.get(f"{d}/held_object", {}).get("paired_official_vs_cf")
        r.append(ptest(y) if y else "—")
        z = (PT.get(f"{d}/held") or {}).get("paired_vs_task")
        r.append(f"{z['only_a']} / {z['only_b']}，p = {R.fmt_p(z['p'])}" if z else "—")
        rows.append(r)
    w.table(["示范", "S1", "S2", "O1", "O2", "留出合计", "O1+O2 官方对 CF\\*：只有官方成功 / 只有 CF\\* 成功（配对），p",
             "官方：只有本任务示范成功 / 只有替换后成功，p"], rows)
    w("每格：官方 run1 成功次数（完成配对任务的次数）对 CF\\* 的同样两个数，/50。")
    w()


def sec_t2(w: W, N: dict) -> bool:
    """T2 (GOAL.md 4.3): the 22 perturbation cells for run2 and run3, side by side with run1."""
    A, C, CMP = N["agg"], N["cells"], N["compare"]
    srcs = [("official", "run1"), ("official_run2", "run2"), ("official_run3", "run3")]
    if not all(f"{s}/{p}/{k}" in C for s, _ in srcs for k in R.HELD + R.TRAIN for p in R.perturbs_of(k)):
        return False
    w("## 7. T2：另外两个 run 的改动位置")
    w()
    w("run2、run3 各跑一遍第 3 节的 22 个扰动格子，协议、扰动和核对都和 run1 相同（结果在 `outputs/eval/official_run2/`、`official_run3/`，核对 `outputs/report/checks_run2_run3.json`）。")
    w()
    w("**成功次数**（/50；合计 /200，交换的合计是 O1+O2 /100）")
    w()
    rows = []
    for p in R.PERTURBS:
        for s, run in srcs:
            r = [p, run]
            for k in R.HELD + R.TRAIN:
                c = C.get(f"{s}/{p}/{k}")
                r.append(c["success"] if c and p in R.perturbs_of(k) else "—")
            a = A.get(f"{s}/{p}/held") if p != "swap" else A.get(f"{s}/{p}/held_object")
            at = A.get(f"{s}/{p}/train")
            r.append(f"{a['success']}/{a['n']} {ci(a['wilson'])}" if a else "—")
            r.append(f"{at['success']}/{at['n']}" if at else "—")
            rows.append(r)
    w.table(["扰动", "run"] + R.HELD + R.TRAIN + ["留出合计 [Wilson 95%]", "训练合计"], rows)
    w("**第一次合上离老 / 新位置更近**（留出；交换是 O1+O2）和**不动时成功的试验扰动后怎样了**（分母是同一个 run 不动时成功的次数）")
    w()
    rows = []
    for p in ["shift5", "shift10", "swap"]:
        for s, run in srcs:
            g = "held_object" if p == "swap" else "held"
            a = A[f"{s}/{p}/{g}"]
            fc, f, b = a["first_close"], a["none_success_fate"], a["none_success"]
            ao = A.get(f"{s}/{p}/held_object")
            rows.append([p, run, f"{fc.get('old', 0)} / {fc.get('new', 0)}", b, frac(f.get("success", 0), b), frac(f.get("fail_old", 0), b),
                         frac(f.get("fail_new", 0), b),
                         frac(ao["none_success_fate"].get("fail_old", 0), ao["none_success"]) if ao else "—"])
    w.table(["扰动", "run", "老 / 新", "不动时成功", "仍成功", "去老位置而失败", "离新位置更近却失败", "其中 Object：去老位置而失败"], rows)
    w("**交换时换到老位置的物体**：被抬起 / 被放进篮子（/50）")
    w()
    rows = []
    for k in ("O1", "O2", "TO1", "TO2"):
        r = [k]
        for s, run in srcs:
            c = C[f"{s}/swap/{k}"]
            r.append(f"{c['success']}；{R.OBJ_DESC.get(c['partner'], c['partner'])} {c['partner_lifted']} / {c['partner_in_basket']}；离老位置更近 {c['first_close']['old']}")
        rows.append(r)
    w.table(["任务", "run1：成功；换过去的物体 抬起 / 进篮子；第一次合上离老位置更近", "run2", "run3"], rows)
    w("**run2、run3 对 run1 的配对检验**（只有 run1 成功 / 只有对方成功，McNemar p；留出，交换是 O1+O2）")
    w()
    rows = []
    for p in R.PERTURBS:
        g = "held_object" if p == "swap" else "held"
        r = [p]
        for s in ("official_run2", "official_run3"):
            c = CMP.get(f"{s}/{p}/{g}")
            r.append(f"{c['a']} 对 {c['b']}：{ptest(c)}" if c else "—")
        rows.append(r)
    w.table(["扰动", "run1 对 run2", "run1 对 run3"], rows)
    return True


def write_report(N: dict) -> None:
    chk = json.loads((R.REP / "checks.json").read_text())
    w = W()
    w("# 官方 ContextFlow 是不是也在重放示范轨迹？——官方权重的评测（cf_official）")
    w()
    w(f"生成：{time.strftime('%F %T', time.gmtime())} UTC，{socket.gethostname()}，`python -m official_report report`（`$CO` 仓库 {N['co_version']}）。"
      "本报告的所有数都由 `lib/official_report.py` 从结果文件算出，汇总在 `outputs/report/numbers.json`（每格附结果文件路径），核对在 `outputs/report/checks.json`。")
    w()
    w("数据：M2a `outputs/eval/m2a/<run>_<渲染>/<suite>.json`（官方客户端的结果）、`<suite>.episodes.json`（逐次成败）、`server_<suite>.log`（官方服务端日志）、`videos/`；"
      "M2b `outputs/eval/official/<条件>/<suite>/task_XX.json` 和 `task_XX.layout.json`；T2 `outputs/eval/official_<run>/`。")
    w()
    sec_setup(w, N, chk)
    sec_m2a(w, N)
    sec_protocol(w, N)
    w("## 3. 改动位置（run1，我们的协议）")
    w()
    w("扰动和记录全部来自 `layout_eval`（tag `layout_m1`），和 layout_test 逐次相同：`shift5` / `shift10` 把目标物体（Spatial 连同参照物）水平挪 5 / 10 cm，`swap` 让 Object 任务的目标物体和指定物体交换位置（O1 牛奶↔番茄酱罐，O2 番茄酱罐↔牛奶，TO1 橙汁↔番茄酱瓶，TO2 番茄酱瓶↔牛奶）。")
    w()
    sec_layout(w, N)
    sec_compare(w, N)
    sec_parts(w, N)
    from official_conclusions import conclusions, t2_text

    w.lines += conclusions(N, chk)
    if sec_t2(w, N):
        w.lines += t2_text(N)
    (R.REP / "REPORT.md").write_text("\n".join(w.lines) + "\n")
    print("outputs/report/REPORT.md written")

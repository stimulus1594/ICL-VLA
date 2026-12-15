"""REPORT_A.md and DONE_A.json (pi0_check GOAL.md 7, 8 A-M4), from outputs/report/numbers.json and checks.json
(lib/pc_numbers.py) and the other files under outputs/. Plain Python.

  python -m pc_report report   -> outputs/report/REPORT_A.md
  python -m pc_report done     -> outputs/DONE_A.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import socket

import pc_numbers as N

PA, OUT, REPORT = N.PA, N.OUT, N.REPORT
NAMES = {"S1": "S1（libero_spatial 3）", "S2": "S2（libero_spatial 8）", "O1": "O1（libero_object 7，牛奶）",
         "O2": "O2（libero_object 5，番茄酱罐）", "TS1": "TS1（libero_spatial 6）", "TS2": "TS2（libero_spatial 4）",
         "TO1": "TO1（libero_object 9，橙汁）", "TO2": "TO2（libero_object 4，番茄酱瓶）"}
OBJ_CN = {"milk_1": "牛奶", "tomato_sauce_1": "番茄酱罐", "butter_1": "黄油", "cream_cheese_1": "奶油奶酪",
          "orange_juice_1": "橙汁", "chocolate_pudding_1": "巧克力布丁", "bbq_sauce_1": "烧烤酱", "ketchup_1": "番茄酱瓶",
          "alphabet_soup_1": "字母汤", "salad_dressing_1": "沙拉酱", "no_close": "没合上"}


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def ci(w: list[float]) -> str:
    return f"[{100 * w[0]:.0f}, {100 * w[1]:.0f}]"


def fmt_p(p: float) -> str:
    return f"{p:.2g}" if p >= 0.001 else f"{p:.1e}"


def kn(c: dict | None) -> str:
    if not c:
        return "—"
    return f"{c['k']}/{c['n']} ({pct(c['rate'])}, {ci(c['wilson'])})"


def obj(o: str) -> str:
    return f"{OBJ_CN.get(o, o)}（`{o}`）" if o in OBJ_CN and o != "no_close" else OBJ_CN.get(o, o)


def load(name: str):
    p = REPORT / name
    return json.loads(p.read_text()) if p.exists() else None


def section_setup(nb: dict, L: list[str]) -> None:
    cd = load("config_diff.json") or {}
    ns = load("norm_stats_compare.json") or {}
    L += ["## 0. 设置", ""]
    tr = nb.get("train", {})
    info = {}
    for cfg in ("pc_a32", "pc_a40"):
        p = OUT / "train" / cfg / "run" / "info.json"
        if p.exists():
            info[cfg] = json.loads(p.read_text())
    if info:
        i = info.get("pc_a32") or next(iter(info.values()))
        L += [f"- 官方代码：`$CO/code_official` 提交 `{i['official_commit']}`，只读，没有改动；外挂模块在 `$PA/lib`。"
              f"训练环境 `$CO/tools/fallback_env`（`{i['python']}`），`env_train.sh`。",
              f"- 训练开始时 `$PA` 的版本：" + "、".join(f"{c} `{info[c]['pa_version']}`" for c in info) + "。"]
    L += ["- 两个配置都从官方 `pi0_libero_without_delta` 用 `dataclasses.replace` 派生（`lib/pc_configs.py`），和它相比只改了"
          "下面这些字段（`outputs/report/config_diff.json`）：", ""]
    for key, title in (("pc_a40_vs_pi0_libero_without_delta", "pc_a40 对 pi0_libero_without_delta"),
                       ("pc_a32_vs_pi0_libero_without_delta", "pc_a32 对 pi0_libero_without_delta"),
                       ("pc_a32_vs_pi0_libero_heldout", "pc_a32 对官方 pi0_libero_heldout"),
                       ("pc_a32_vs_pc_a40", "pc_a40 对 pc_a32（a = pc_a40，b = pc_a32）")):
        rows = cd.get(key) or []
        L += [f"**{title}**", "", "| 字段 | 前者 | 后者 |", "|---|---|---|"]
        for r in rows:
            a, b = r["a"].replace("|", "\\|"), r["b"].replace("|", "\\|")
            if len(a) > 90:
                a = a[:90] + "…"
            if len(b) > 90:
                b = b[:90] + "…"
            L.append(f"| `{r['field']}` | `{a}` | `{b}` |")
        L.append("")
    L += ["`pi0_libero_heldout` 和 pc_a32 的数据配置完全相同（同样去掉 8 个任务、`local_files_only=True`），差别只在 20k 步和 "
          "EMA 0.99（本任务按论文 S1.2 用 30k 步、不用 EMA）。", ""]
    # norm stats
    sub = json.loads((OUT / "norm_stats" / "subset_check.json").read_text()) if (OUT / "norm_stats" / "subset_check.json").exists() else None
    L += ["**归一化统计量**", ""]
    L += ["- 训练用的统计量是官方 `scripts/compute_norm_stats.py` 的 `main(config_name)` 在默认参数（`use_delta_joint_actions=True`）"
          "下的输出：派生配置在进程里注册后直接调用它（老路径，逐帧解码图像），写到 `$PA/assets/<配置>/physical-intelligence/libero/"
          "norm_stats.json`（训练时读这里，并存进每个检查点的 `assets/`）。"]
    if sub:
        diffd = {k: v["max_abs_diff"] for k, v in sub["arrays"].items() if not v["bitwise_equal"]}
        L += [f"- 快速路径 `openpi.training.libero_norm_stats` 和老路径在一个 {len(sub['episodes'])} 条示范（{sub['frames']} 帧）的子集上"
              f"不是逐位相同（`outputs/norm_stats/subset_check.json`）：不同的只有 {', '.join(f'{k}（最大差 {v:.2g}）' for k, v in diffd.items())}。"
              "两条路径取到的样本逐位相同，差别在累加器：`SparseRunningStats` 把 float32 的值和 float64 标量 `edges[-1]` 比较，"
              "NumPy 1.26 按 float32 比较，于是每一维第一个值被放进最后一个直方图格（`RunningStats` 的 `np.histogram` 放在中间格），"
              "之后最小值变小时这个计数被丢掉。所以按第 3.4 节没有用快速路径。"]
    for cfg in ("pc_a32", "pc_a40"):
        p = OUT / "norm_stats" / f"full_check_{cfg}.json"
        if p.exists():
            f = json.loads(p.read_text())
            diffd = {k: v["max_abs_diff"] for k, v in f["arrays"].items() if not v["bitwise_equal"]}
            L.append(f"- {cfg}：老路径 {f['legacy_seconds'] / 60:.0f} 分钟；快速路径 {f['fast_seconds']:.0f} 秒；全量数据上两者"
                     + ("逐位相同" if not diffd else "不同的数组：" + ", ".join(f"{k}（最大差 {v:.2g}）" for k, v in diffd.items()))
                     + f"（`outputs/norm_stats/full_check_{cfg}.json`）。")
    if ns.get("pc_a32"):
        a = ns["pc_a32"]
        L += [f"- A32 的统计量和 ContextFlow_run1（`19999/assets/physical-intelligence/libero/norm_stats.json`，训练任务相同）"
              f"逐项比：最大差 {a['max_abs_diff']:.3g}（`outputs/report/norm_stats_compare.json`）。各数组的最大差："
              + "，".join(f"{k} {v['max_abs_diff']:.3g}" for k, v in a["arrays"].items()) + "。"]
        st, ac = a["arrays"]["state.mean"], a["arrays"]["actions.mean"]
        L.append(f"- 第 4 维（下标 3）均值：A32 state {st['mine_first8'][3]:.4f}、actions {ac['mine_first8'][3]:.4f}；"
                 f"run1 state {st['run1_first8'][3]:.4f}、actions {ac['run1_first8'][3]:.4f}（动作统计量按 delta 算，"
                 "训练却用绝对动作，和论文作者的流程相同）。")
    if ns.get("pc_a40"):
        a40 = ns["pc_a40"]["arrays"]
        same = [k for k, v in a40.items() if v["bitwise_equal"]]
        diff = {k: v["max_abs_diff"] for k, v in a40.items() if not v["bitwise_equal"]}
        L.append(f"- A40（全部 40 个任务）对 run1：{', '.join(same)} 逐位相同；"
                 + ("，".join(f"{k} 最大差 {v:.2g}" for k, v in diff.items()) if diff else "其余也相同")
                 + "。run1 的统计量和 A40 的几乎一样、和 A32 的不一样，说明官方 run1 的统计量是用包括 8 个留出任务在内的全部"
                 " 1693 条示范算的（第 7 节）。")
    L.append("")
    # training
    if tr:
        L += ["**训练**", "", "| 模型 | 开始（UTC） | 第 0 步 loss | 最后记录的步 | 第 0 步到最后记录的时长 | s/步（1000 步以后） | 每卡显存峰值 | 保存的检查点 |",
              "|---|---|---|---|---|---|---|---|"]
        for cfg, t in tr.items():
            L.append(f"| {cfg} | {t['start_utc']} | {t['loss_step0']:.4f} | {t['last_logged_step']} | "
                     f"{t['hours_step0_to_last_log']:.1f} h | {t['s_per_step_1000_to_last']} | "
                     f"{t['peak_bytes_in_use_max'] / 2**30:.1f} GiB | {', '.join(map(str, t['checkpoints']))} |")
        L += ["", "每 1000 步的 loss（官方日志在该步打印的值 = 最近 100 步的平均；`outputs/train/<配置>/run/metrics.jsonl`）：", "",
              "| 步 | " + " | ".join(tr) + " |", "|---|" + "---|" * len(tr)]
        steps = sorted({r["step"] for t in tr.values() for r in t["loss_1000"]})
        for s in steps:
            vals = []
            for t in tr.values():
                r = [x for x in t["loss_1000"] if x["step"] == s]
                vals.append(f"{r[0]['loss']:.4f}" if r else "—")
            L.append(f"| {s} | " + " | ".join(vals) + " |")
        L.append("")
    sp = OUT / "train" / "speed_speed.json"
    if sp.exists():
        s = json.loads(sp.read_text())
        L.append("测速（两个训练同时跑，各 200 步，`outputs/train/speed_speed.json`）：" + "；".join(
            f"{c} {v['s_per_step_mean']} s/步（第 {v['from_step']}–{v['to_step']} 步），显存峰值 "
            f"{v['peak_bytes_in_use_max'] / 2**30:.1f} GiB" for c, v in s["configs"].items()) + "。")
        L.append("")
    rc = load("render_check.json")
    lr = sorted(REPORT.glob("lerobot_check_*.json"))
    if rc or lr:
        L += ["**环境核对**", ""]
    if rc:
        sums = {(g["top_sum"], g["wrist_sum"]) for g in rc["gpus"].values() if "top_sum" in g}
        L.append(f"- 渲染自检（`outputs/report/render_check.json`）：{len(rc['gpus'])} 张卡的像素和都是 "
                 + "、".join(f"{a} / {b}" for a, b in sums) + f"，`all_identical` = {rc['all_identical']}。")
    for p in lr:
        x = json.loads(p.read_text())
        L.append(f"- LeRobot 数据集只读（`{N.rel(p)}`，{x['time_utc']}）：`meta/`、`data/` 下比 {x['reference_time']} 新的文件 "
                 f"{len(x['newer_than_reference'])} 个；{x['entries']} 个条目的列表（大小、修改时间）和第一次读数据之前的列表"
                 f"{'相同' if x['identical_to_reference'] else '不同'}。")
    if rc or lr:
        L.append("")


def section_success(nb: dict, L: list[str]) -> None:
    C = nb["cells"]
    L += ["## 1. 成功率（每格 50 次，括号里是 Wilson 95% 区间）", ""]
    L += ["| 模型 | 检查点 | " + " | ".join(N.HELD) + " | Spatial | Object | 4 个留出任务 |", "|---|---|" + "---|" * 7]
    for m in N.MODELS:
        for s in N.STEPS:
            g = nb["groups"][f"{m}/{s}"]
            L.append(f"| {m.upper()} | {s} | " + " | ".join(kn(C.get(f"{m}/{s}/true/{k}")) for k in N.HELD)
                     + f" | {kn(g['Spatial'])} | {kn(g['Object'])} | {kn(g['held4'])} |")
    pv = nb["paper"]["successes_of_50"]
    L.append(f"| 论文 π0 | 30k | " + " | ".join(f"{pv[k]}/50" for k in N.HELD)
             + f" | {pv['S1'] + pv['S2']}/100 | {pv['O1'] + pv['O2']}/100 | {sum(pv.values())}/200 |")
    L += ["", f"论文的数来自 `{nb['paper']['source']}` 第 {nb['paper']['line']} 行（百分比乘 50，副本 `outputs/report/paper_values.json`）。", ""]
    L += ["**训练任务（第 29999 步，门槛 TS1 + TS2 + TO1 + TO2 ≥ 140/200）**", "",
          "| 模型 | " + " | ".join(N.TRAIN) + " | 合计 | 门槛 |", "|---|" + "---|" * 6]
    for m in N.MODELS:
        g = nb["gate"].get(m)
        L.append(f"| {m.upper()} | " + " | ".join(kn(C.get(f"{m}/{N.FINAL}/true/{k}")) for k in N.TRAIN)
                 + (f" | {g['k']}/{g['n']} | {'通过' if g['pass'] else '未通过'} |" if g else " | — | — |"))
    L.append("")


def section_compare(nb: dict, L: list[str]) -> None:
    L += ["## 2. 和论文比（第 29999 步；论文值落在 Wilson 95% 区间里算一致）", "",
          "| 模型 | " + " | ".join(N.HELD) + " | Spatial | Object |", "|---|" + "---|" * 6]
    for m in N.MODELS:
        vp = nb["vs_paper"].get(m, {})
        L.append(f"| {m.upper()} | " + " | ".join(
            f"{vp[k]['k']}/{vp[k]['n']} 对 {vp[k]['paper_k']}：{vp[k]['result']}" if k in vp else "—"
            for k in N.HELD + ["Spatial", "Object"]) + " |")
    L += ["", "## 3. A40 对 A32（按（任务，初始状态）配对，双侧精确 McNemar；判定规则见任务书第 6 节）", "",
          "| 检查点 | 范围 | A40 | A32 | 差 | A40 成 A32 败 | A32 成 A40 败 | p | 判定 |", "|---|---|---|---|---|---|---|---|---|"]
    for s in map(str, N.STEPS):
        d = nb["a40_vs_a32"].get(s)
        if not d:
            continue
        for name in ("Object", "Spatial", "held4"):
            r = d.get(name)
            if r:
                L.append(f"| {s} | {name} | {r['a']}/{r['n']} | {r['b']}/{r['n']} | {r['diff']:+d} | {r['n10']} | {r['n01']} | "
                         f"{fmt_p(r['p'])} | {r['verdict']} |")
    L += ["", "主指标是第 29999 步 Object（O1 + O2，100 对）；Spatial、4 个任务合计和中间检查点只作补充。", ""]


def section_official(nb: dict, L: list[str]) -> None:
    o = nb.get("official") or {}
    if not o.get("jobs"):
        return
    L += ["## 4. 官方客户端对我们的客户端（A32，第 29999 步，都开颜色修正）", "",
          "官方客户端：`code_official/examples/libero/main.py` 不改，在我们的环境里用 runpy 运行（`lib/pc_official_client.py`），"
          "每个套件一个服务端进程跑完 10 个任务 × 50 次；我们的客户端：每格一个新服务端，`libero_icl.eval_libero.run_task` 加 "
          "`layout_eval --perturb none`。两边的请求对同一观测逐位相同（`tests/test_client.py`），差别在一个进程里连续测多个任务时"
          "随机数序列接着往下走。", "",
          "| 任务 | 官方客户端 | 我们的客户端 | 官方成我们败 | 我们成官方败 | p |", "|---|---|---|---|---|---|"]
    for k in N.HELD + N.TRAIN:
        r = o["vs_ours"].get(k)
        if r:
            L.append(f"| {NAMES[k]} | {r['official_k']}/50 | {r['ours_k']}/50 | {r['n10']} | {r['n01']} | {fmt_p(r['p'])} |")
    for name in ("held4", "train4", "Object", "Spatial"):
        r = o.get(f"vs_ours_{name}")
        if r:
            L.append(f"| {name} | {r['a']}/{r['n']} | {r['b']}/{r['n']} | {r['n10']} | {r['n01']} | {fmt_p(r['p'])} |")
    L += ["", "按第 6 节两个模型比较的阈值读（这里是同一个模型的两种客户端；差 = 官方减我们）："
          + "，".join(f"{name} {o[f'vs_ours_{name}']['verdict']}（差 {o[f'vs_ours_{name}']['diff']:+d}）"
                     for name in ("held4", "train4", "Object", "Spatial") if o.get(f"vs_ours_{name}")) + "。"]
    L += ["", "| 套件 | 全部 10 个任务 | 8 个训练任务 | 2 个留出任务 | 文件 |", "|---|---|---|---|---|"]
    for s, j in o["jobs"].items():
        L.append(f"| {s} | {j['total']}/{j['episodes']} | {j.get('train_tasks_k')}/{j.get('train_tasks_n')} | "
                 f"{j.get('held_tasks_k')}/100 | `{j['path']}` |")
    L += ["", "官方客户端每个任务的成功次数：", "", "| 套件 | task_id | 任务 | 成功 |", "|---|---|---|---|"]
    for s, j in o["jobs"].items():
        for t, x in sorted(j["tasks"].items(), key=lambda kv: int(kv[0])):
            L.append(f"| {s} | {t} | {x['task']} | {x['k']}/{x['n']} |")
    L.append("")


def section_where(nb: dict, L: list[str]) -> None:
    L += ["## 5. 去向（第 29999 步，O1、O2，三种指令）", "",
          "第一次合夹爪时离夹爪最近的物体（`first_close.dist_objects_now` 里最小的，不算篮子；没合上单独一类）、抓起过的物体（`lifted`）、"
          "最后在篮子里的物体（`goal_predicates.at_end`），每格 50 次。", ""]
    for m in N.MODELS:
        for key in N.OBJ:
            w = nb["where"].get(f"{m}/{key}")
            if not w:
                continue
            L += [f"**{m.upper()}，{NAMES[key]}**（目标 {obj(N.TARGET[key])}）", "",
                  "| 指令 | 第一次合夹爪时最近 | 抓起过 | 进了篮子 |", "|---|---|---|---|"]
            for i in ("true", "butter", "empty"):
                x = w["by_instruction"].get(i)
                if not x:
                    continue
                f = lambda d: "，".join(f"{OBJ_CN.get(o, o)} {v}" for o, v in sorted(d.items(), key=lambda kv: -kv[1])) or "—"
                L.append(f"| {i} | {f(x['nearest'])} | {f(x['lifted'])} | {f(x['in_basket'])} |")
            r = w["rule"]
            extra = ""
            if "mode_fraction" in r:
                extra = (f"；三种指令下最常去的：" + "，".join(f"{i} {OBJ_CN.get(v[0], v[0])} {v[1]}" for i, v in r["modes"].items())
                         + f"，{OBJ_CN.get(r['mode_object'], r['mode_object'])} 的比例两两最大相差 {r['max_pairwise_diff_pp']} 个百分点")
            L += ["", f"判定：**{r['conclusion']}**（true 时离目标最近 {w['by_instruction']['true']['nearest_target']}/50，"
                  f"butter 时离黄油最近 {w['by_instruction']['butter']['nearest_butter']}/50{extra}）。", ""]


def section_checks(L: list[str]) -> None:
    ck = load("checks.json")
    if not ck:
        return
    L += ["## 6. 核对", "",
          f"- 第 5 节 A 的 {ck['n_cells']} 个格子：{ck['n_ok']} 个通过（每格 50 次、初始状态 0–49、seed 7、replan 5、扰动 none、"
          "layout_m1、颜色修正（结果文件和 layout.json 的纹理颜色空间）、模型、配置、步数、检查点路径、官方提交号、`$PA`、layout_lib、"
          "code_cf 的版本；`butter`、`empty` 和 `true` 时客户端发出的指令、服务端每次推理收到的指令和检查点步数都和设定相同；"
          "layout.json 和 task_XX.json 逐次对应）（`outputs/report/checks.json`）。",
          "- 官方客户端两个套件：" + "，".join(f"{s} {'通过' if v['ok'] else '未通过'}" for s, v in ck["official_client"].items())
          + "（每个套件 10 个任务 × 50 次，seed 7；逐次记录的成功数和官方结果文件相同；服务端是 A32 第 29999 步；每次请求只有 4 个字段）。",
          "- 评测代码的版本：" + "，".join(f"`{v}`（和 tag pc_a_m1 的评测代码{'相同' if ok else '不同'}）" for v, ok in ck["pa_versions"].items())
          + "。", ""]


def section_notes(nb: dict, L: list[str]) -> None:
    """Decisions, fixes and limits (GOAL.md 2: everything fixed after seeing results is listed; here no result-driven
    change was made, the fixes below were all made before or during M1)."""
    ns = load("norm_stats_compare.json") or {}
    sp = OUT / "train" / "speed_speed.json"
    L += ["## 7. 决定、修过的问题和局限", "",
          "以下改动都在 M1（训练和评测之前）做完，没有按评测结果调过任何东西。官方代码一个文件没改，改动都是 `$PA/lib` 里的外挂。", "",
          "- **统计量用老路径**：快速路径在子集上和老路径不逐位相同（第 0 节），所以训练用的统计量是官方 `main()` 的老路径算的。"
          "全量数据上两条路径的结果逐位相同（`outputs/norm_stats/full_check_*.json`）。",
          "- **检查点目录的竞争**：这个环境的 orbax-checkpoint 0.11.13 默认在后台线程里建临时目录，而 openpi 的 assets 回调会"
          "立刻写 `norm_stats.json`。M1 的试跑里 pc_a40 的检查点因此没有 `assets/norm_stats.json`（orbax 把已存在的临时目录删了），"
          "pc_a32 报 `FileExistsError` 后卡住。训练入口 `lib/pc_train.py` 在进程里把 `ocp.AsyncOptions` 的默认值改成"
          "`create_directories_asynchronously=False`（先建目录再写），存下的内容和官方相同。之后的试跑、测速和正式训练的每个检查点"
          "都带 `assets/physical-intelligence/libero/norm_stats.json`。",
          "- **编译缓存**：官方 `scripts/train.py` 把 JAX 编译缓存设到 `~/.cache/jax`（本任务只读），训练入口把这一次调用改到 "
          "`$PA/.cache/jax/<主机名>`。",
          "- **conda 环境只读**：`openpi.shared.normalize` 导入 numpydantic 时会改写 conda 环境里的 `numpydantic/ndarray.pyi`；"
          "`$PA/lib/sitecustomize.py`（照 cappro 的做法）挡掉这次改写。",
          "- **服务端**：`lib/pc_serve.py` 用官方 `create_trained_policy`（参数按 bf16 加载）和官方 `WebsocketPolicyServer`，"
          "只绑 127.0.0.1，并在返回里多写 `server_prompt`、`server_step` 两个字段（官方客户端不读）。环境照 `$CO/env_server.sh`，"
          "保留 `JAX_DEFAULT_MATMUL_PRECISION=float32`。",
          "- **官方客户端的录像**：`main.py` 的录像文件名没有试验编号，同一任务后面的试验会覆盖前面的；外挂只保留每个任务前 5 次，"
          "文件名加上 `_epNNN`。逐次成败从录像文件名记下（`<suite>.episodes.json`）。",
          "- **统计量的来源**：ContextFlow_run1 带的统计量和 A40（全部 40 个任务）的 mean、std 逐位相同，和 A32（32 个训练任务）"
          + (f"最大差 {ns['pc_a32']['max_abs_diff']:.3g}" if ns.get("pc_a32") else "不同")
          + "；也就是说官方 run1 的统计量是用包括留出任务在内的全部 1693 条示范算的。A32 照官方默认流程只用自己的 32 个任务。",
          "- **局限**：每个模型只训了一次；评测用 MuJoCo 3.8.1 加颜色修正，不是官方客户端要求的 Python 3.8 / MuJoCo 3.2.3 环境；"
          "论文没有逐次结果，和论文只能按区间比。"]
    if sp.exists():
        s = json.loads(sp.read_text())
        L.append("- 两个训练同时跑（各 4 卡），测速 " + "、".join(f"{c} {v['s_per_step_mean']} s/步" for c, v in s["configs"].items())
                 + f"，预计各 {max(v['eta_30k_hours'] for v in s['configs'].values())} 小时，低于 30 小时，所以没有改成先后各用 8 卡。")
    L.append("")


def section_summary(nb: dict, L: list[str]) -> None:
    """Key numbers (all from numbers.json); the questions of GOAL.md 0 are answered in the merged report (B)."""
    C, vp, g = nb["cells"], nb["vs_paper"], nb["groups"]
    L += ["## 要点", ""]
    a32, a40 = vp.get("a32", {}), vp.get("a40", {})
    if "Object" in a32:
        o = a32["Object"]
        L.append(f"- **A32**（32 个训练任务，论文 S1.2 的配方）第 29999 步 Object {o['k']}/100（Wilson 95% {ci(o['wilson'])}），"
                 f"论文 {o['paper_k']}/100：{o['result']}。逐个任务：" + "，".join(
                     f"{k} {a32[k]['k']}/50 对 {a32[k]['paper_k']}（{a32[k]['result']}）" for k in N.HELD if k in a32) + "。")
    if "Object" in a40:
        o = a40["Object"]
        d = nb["a40_vs_a32"].get(str(N.FINAL), {}).get("Object")
        L.append(f"- **A40**（全部 40 个任务，训练里见过留出任务）Object {o['k']}/100（{ci(o['wilson'])}），论文 {o['paper_k']}/100：{o['result']}"
                 + (f"；对 A32 差 {d['diff']:+d}，不一致的对 {d['n10']} / {d['n01']}，p = {fmt_p(d['p'])}，判定 **{d['verdict']}**" if d else "")
                 + "。")
    gate = nb.get("gate", {})
    if gate:
        L.append("- 训练门槛（TS1 + TS2 + TO1 + TO2 ≥ 140/200）：" + "，".join(
            f"{m.upper()} {x['k']}/{x['n']}（{'通过' if x['pass'] else '未通过'}）" for m, x in gate.items()) + "。")
    obj = [f"{s} 步 {g[f'a32/{s}']['Object']['k']}" for s in N.STEPS if g.get(f"a32/{s}", {}).get("Object")]
    if obj:
        L.append("- 中间检查点（只作补充）：A32 的 Object 随训练下降，" + "、".join(obj) + "（/100）；A40 "
                 + "、".join(f"{s} 步 {g[f'a40/{s}']['Object']['k']}" for s in N.STEPS if g.get(f"a40/{s}", {}).get("Object")) + "。")
    parts = []
    for m in N.MODELS:
        for key in N.OBJ:
            w = nb["where"].get(f"{m}/{key}")
            if not w:
                continue
            bi = w["by_instruction"]
            top = {i: max(x["nearest"].items(), key=lambda kv: kv[1]) for i, x in bi.items()}
            parts.append(f"{m.upper()} {key}：" + "，".join(f"{i} {OBJ_CN.get(t[0], t[0])} {t[1]}" for i, t in top.items())
                         + f"（butter 时离黄油最近 {bi['butter']['nearest_butter']}/50）")
    if parts:
        L.append("- 去向（第一次合夹爪时离谁最近，最常见的一类，/50）：" + "；".join(parts) + "。第 6 节两条规则（按物体名找目标、"
                 "不看物体名）在这四格都不成立，照实写在第 5 节。")
    o = nb.get("official", {}).get("vs_ours_Object")
    h = nb.get("official", {}).get("vs_ours_held4")
    if o and h:
        L.append(f"- 官方客户端对我们的客户端（A32）：Object {o['a']} 对 {o['b']}/100（p = {fmt_p(o['p'])}，{o['verdict']}），"
                 f"4 个留出任务 {h['a']} 对 {h['b']}/200（p = {fmt_p(h['p'])}，{h['verdict']}；按第 6 节的阈值读）。")
    L.append("")


def cmd_report(args) -> None:
    nb = json.loads((REPORT / "numbers.json").read_text())
    L = ["# pi0_check A：官方代码训的两个只给指令的 π0（A32、A40）", "",
         f"生成：{N.utc()} UTC，{socket.gethostname()}，`python -m pc_report report`（`$PA` 版本 `{nb['pa_version']}`）。"
         "所有数字都由 `lib/pc_numbers.py` 从 `outputs/` 下的结果文件算出，汇总在 `outputs/report/numbers.json`（每格附结果文件路径），"
         "核对在 `outputs/report/checks.json`。执行记录见 `PROGRESS.md`。", ""]
    section_summary(nb, L)
    section_setup(nb, L)
    section_success(nb, L)
    section_compare(nb, L)
    section_official(nb, L)
    section_where(nb, L)
    section_checks(L)
    section_notes(nb, L)
    (REPORT / "REPORT_A.md").write_text("\n".join(L) + "\n")
    print("->", REPORT / "REPORT_A.md")


def cmd_done(args) -> None:
    nb = json.loads((REPORT / "numbers.json").read_text())
    ck = json.loads((REPORT / "checks.json").read_text())
    cells = []
    for c in N.m3_cells():
        m, s, i, k = c
        p = N.cell_path(*c)
        r = json.loads(p.read_text())
        cells.append({"model": m, "step": s, "instruction": i, "task": k, "suite": N.TASKS[k][0],
                      "task_id": N.TASKS[k][1], "path": N.rel(p), "layout_path": N.rel(p.with_suffix(".layout.json")),
                      "checkpoint": r["args"]["checkpoint"], "config": r["args"]["config"],
                      "num_success": r["num_success"], "num_trials": r["num_trials"],
                      "pa_version": r["args"]["pa_version"], "official_commit": r["args"]["official_commit"],
                      "layout_lib_version": r["args"]["layout_lib_version"], "code_cf_version": r["args"]["code_cf_version"],
                      "finished_utc": N.utc_mtime(p), "check_ok": ck["cells"]["/".join(map(str, c))]["ok"]})
    oc = []
    for s in N.SUITES:
        p, ep = N.official_job_paths(s)
        e = json.loads(ep.read_text())
        md = e["server"]["metadata"]
        oc.append({"model": "a32", "step": N.FINAL, "suite": s, "path": N.rel(p), "episodes_path": N.rel(ep),
                   "checkpoint": md["checkpoint"], "pa_version": md["pa_version"], "official_commit": md["official_commit"],
                   "client": e["client"], "finished_utc": N.utc_mtime(p), "check_ok": ck["official_client"][s]["ok"]})
    done = {"task": "pi0_check A", "root": str(PA), "paths": "relative to root", "host": socket.gethostname(),
            "time_utc": N.utc(), "pa_version": N.git("describe", "--tags", "--always", "--dirty"),
            "official_commit": N.OFFICIAL_COMMIT, "models": {
                m: {"config": f"pc_{m}", "checkpoints": {str(s): str(PA / "checkpoints" / f"pc_{m}" / "run" / str(s)) for s in N.STEPS}}
                for m in N.MODELS},
            "report": N.rel(REPORT / "REPORT_A.md"), "numbers": N.rel(REPORT / "numbers.json"),
            "checks": N.rel(REPORT / "checks.json"), "checks_all_ok": ck["all_ok"], "cells": cells,
            "official_client": oc}
    (OUT / "DONE_A.json").write_text(json.dumps(done, indent=1, ensure_ascii=False))
    print("->", OUT / "DONE_A.json", len(cells), "cells,", len(oc), "official-client jobs")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pc_report")
    p.add_argument("cmd", choices=["report", "done"])
    args = p.parse_args(argv)
    {"report": cmd_report, "done": cmd_done}[args.cmd](args)


if __name__ == "__main__":
    main()

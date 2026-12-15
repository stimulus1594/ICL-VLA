"""Build the subtask-label report: figures, tables, numbers.json, REPORT.md and a self-contained index.html.

  cd /high_perf_store3/users/fuhu/zero-wam/reports/libero_subtask_labels_20261203
  # once, CPU only (they read the raw HDF5 and re-run the labeler on 14 demos):
  #   source ../../embodied_icl/env.sh && MUJOCO_GL=osmesa PYTHONDONTWRITEBYTECODE=1 $PY src/rerun_signals.py --extra ...
  #   PYTHONDONTWRITEBYTECODE=1 $PY src/gripper_check.py
  PYTHONDONTWRITEBYTECODE=1 /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make_report.py

Reads the label files, the raw HDF5 (frames only), cache/*.json and the CapPro check file; writes only into this
report directory.
"""

from __future__ import annotations

import base64
import collections
import datetime as dt
import json
import re
import shutil

import numpy as np

import common as C
import figs_method as FM
import figs_results as FR
import stats
from style import subtask_zh

CAUSE_ZH = {"top": "最常见的序列", "order_temporary_loss": "顺序翻转：谓词达成后中途断开，稳定时刻变晚",
            "order_first_true": "顺序不同：按谓词第一次成立的时间也是这个顺序",
            "grasp_missing": "漏了“抓 X”", "grasp_extra": "检测到了“抓 X”（和最常见序列打平）",
            "implicit_missing": "漏了隐含步骤"}
# Checked by hand from the re-run signals (cache/signals/libero_goal__put_the_wine_bottle_on_the_rack__demo_0.npz): the
# bottle is released at step 150 and stays on the rack 26 cm up; the gripper closes on nothing at 182 (fingers reach
# 0.3 cm) and the "lifted, gripper closed, < 25 cm" fallback marks a grasp from step 185. Not caught by the open-gripper
# rule because the gripper command is closed there.
MANUAL_FALSE_GRASP = [("libero_goal", "put_the_wine_bottle_on_the_rack", "demo_0")]


def pct(k, n, d=1):
    return f"{100 * k / n:.{d}f}%"


def fmt_seq(seq) -> str:
    return " → ".join(subtask_zh(n) for n in seq) if seq else "（无）"


def load_inputs():
    st = stats.compute()
    gpath = C.CACHE / "gripper_check.json"
    rpath = C.CACHE / "rerun_check.json"
    assert gpath.exists() and rpath.exists(), "run src/gripper_check.py and src/rerun_signals.py first"
    gc = json.loads(gpath.read_text())
    rr_all = json.loads(rpath.read_text())
    rr = {"n": len(rr_all), "same": sum(all(v.values()) for v in (r["same_as_stored"] for r in rr_all.values())),
          "demos": rr_all}
    ego_rows = json.loads(C.EGO_SUMMARY.read_text())
    ego = {"tasks": len(ego_rows), "demos": sum(r["demos"] for r in ego_rows), "matched": sum(r["matched"] for r in ego_rows),
           "approx": sum(r["approx"] for r in ego_rows),
           "by_suite": {s: {"tasks": sum(r["suite"] == s for r in ego_rows),
                            "demos": sum(r["demos"] for r in ego_rows if r["suite"] == s),
                            "matched": sum(r["matched"] for r in ego_rows if r["suite"] == s)}
                        for s in C.SUITES if any(r["suite"] == s for r in ego_rows)},
           "unmatched_tasks": [{"suite": r["suite"], "task_id": r["task_id"], "task": r["task"], "demos": r["demos"],
                                "matched": r["matched"], "cycle_counts": r["cycle_counts"]}
                               for r in ego_rows if r["matched"] < r["demos"]]}
    cap = json.loads(C.CAPPRO_PHASES_CHECK.read_text())
    g = cap["grasp_check"]
    capn = {"episodes": cap["num_episodes"], "grasp_episodes": g["episodes_with_a_grasp_subtask"],
            "vs_close": g["b_first_close_after_grasp_start"], "vs_stop": g["libero4_fingers_closed_after_close_command"],
            "steps_close_to_grasp": g["raw_steps_from_close_command_to_grasp"],
            "categories": g["why_not_within_tolerance"]["counts"], "corrected": g["corrected_episodes"]}
    order = {(d["task"], d["demo"]) for d in st["variant_demos"] if d["cause"].startswith("order")}
    split = {(r[1], r[2]) for r in gc["rows"] if r[6] != r[7]}
    missed = {(d["task"], d["demo"]) for d in st["missed_grasp_demos"]}
    impl = {(d["task"], d["demo"]) for d in st["variant_demos"] if d["cause"] == "implicit_missing"}
    audit = json.loads((C.CACHE / "regrasp_audit.json").read_text())
    false_grasp = {(t, d) for _, t, d in audit["open_at_boundary"]["demos"]} | {(t, d) for _, t, d in MANUAL_FALSE_GRASP}
    union = order | split | missed | impl | false_grasp
    phases = json.loads((C.ZW / "cappro/data/phases/phases.json").read_text())["episodes"]
    cap_keys = {(v["hdf5_file"].removesuffix("_demo.hdf5"), v["demo_key"]) for v in phases.values()}
    cap_noncanon = {(phases[k]["hdf5_file"].removesuffix("_demo.hdf5"), phases[k]["demo_key"]) for k in cap["not_in_canonical_order"]}
    issues = {"order": len(order), "split": len(split), "missed_grasp": len(missed), "implicit": len(impl),
              "false_grasp": len(false_grasp), "demos": len(union),
              "overlap": len(order) + len(split) + len(missed) + len(impl) + len(false_grasp) - len(union),
              "in_cappro": {"order": len(order & cap_keys), "split": len(split & cap_keys),
                            "missed_grasp": len(missed & cap_keys), "implicit": len(impl & cap_keys),
                            "false_grasp": len(false_grasp & cap_keys),
                            "cappro_not_in_canonical_order_equals_order_plus_implicit":
                                cap_noncanon == ((order | impl) & cap_keys)},
              "lists": {"order": sorted(order), "split": sorted(split), "missed_grasp": sorted(missed),
                        "implicit": sorted(impl), "false_grasp": sorted(false_grasp)}}
    sets = {"order": order, "split": split, "false_grasp": false_grasp}
    return st, gc, rr, ego, capn, issues, sets, audit


# ------------------------------------------------------------------------------------------------ tables
def table_suites(st) -> str:
    out = ["| suite | 任务 | 示范 | 某一步达成目标 | 最后一步仍满足 | 子任务数：1 / 2 / 3 / 4（任务数） | 50 条序列完全一致的任务 | 没用示范自己 XML 重置的任务 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in C.SUITES:
        v = st["suites"][s]
        m = v["m"]
        out.append(f"| {FR.SUITE_LABEL[s]} | {v['tasks']} | {v['demos']:,} | {v['success_any']:,}（{pct(v['success_any'], v['demos'])}） | "
                   f"{v['success_last']:,}（{pct(v['success_last'], v['demos'])}） | "
                   f"{' / '.join(str(m.get(k, 0)) for k in (1, 2, 3, 4))} | {v['share_1']}/{v['tasks']} | {v['xml_reset_false']} |")
    mt = st["m_tasks"]
    out.append(f"| **合计** | **{st['tasks']}** | **{st['demos']:,}** | **{st['success_any']:,}（{pct(st['success_any'], st['demos'])}）** | "
               f"**{st['success_last']:,}（{pct(st['success_last'], st['demos'])}）** | "
               f"**{' / '.join(str(mt.get(k, 0)) for k in (1, 2, 3, 4))}** | **{st['share_1_tasks']}/{st['tasks']}** | "
               f"**{len(st['xml_reset_false'])}** |")
    return "\n".join(out)


def table_variants(st) -> str:
    groups = collections.defaultdict(collections.Counter)
    for d in st["variant_demos"]:
        groups[d["task"]][(tuple(d["sequence"]), d["cause"])] += 1
    out = ["| 任务 | 子任务序列 | 条数 | 原因 |", "| --- | --- | --- | --- |"]
    for task in sorted(groups, key=lambda t: st["variant_by_task"][t].get("top", 0)):
        tie = any(c == "grasp_extra" for _, c in groups[task])
        first = True
        for (seq, cause), n in sorted(groups[task].items(), key=lambda x: -x[1]):
            why = CAUSE_ZH[cause]
            if tie:
                why = {"top": "漏了“抓 X”（和另一半打平，按出现先后被当成最常见序列）",
                       "grasp_extra": "有“抓 X”，这才是这个任务的结构"}[cause]
            out.append(f"| {FR.SHORT_TASK.get(task, task) if first else ''} | {fmt_seq(seq)} | {n} | {why} |")
            first = False
    return "\n".join(out)


def table_rerun(rr) -> str:
    out = ["| 示范 | 步数 | 事件、子任务、抓取段、谓词时刻 | 抓取规则重新实现 |", "| --- | --- | --- | --- |"]
    for k, r in rr["demos"].items():
        s = r["same_as_stored"]
        same = all(v for kk, v in s.items() if kk != "grasp_flag_reimplemented")
        out.append(f"| {r['suite']} / {r['task'][:60]}{'…' if len(r['task']) > 60 else ''} / {r['demo']} | {r['T']} | "
                   f"{'全部相同' if same else '不同'} | {'每一步相同' if s['grasp_flag_reimplemented'] else '不同'} |")
    return "\n".join(out)


def table_gripper(gc, capn) -> str:
    c = gc["categories_all"]
    tot = sum(c.values())
    cc = capn["categories"]
    ctot = sum(cc.values())
    late_key = next(k for k in cc if k.startswith("fingers stop on the object"))
    reg_key = next(k for k in cc if k.startswith("regrasp"))
    closed_key = next(k for k in cc if k.startswith("fingers fully closed"))
    rows = [
        ("范围", f"CapPro 训练用的 36 个任务、{capn['episodes']:,} 条 LeRobot 示范里，每条的第一个“抓 X”",
         f"全部 130 个任务、{gc['demos_with_grasp']:,} 条原始示范里的每个“抓 X”"),
        ("抓取子任务数", f"{capn['grasp_episodes']:,}", f"{gc['grasp_subtasks']:,}"),
        ("闭合指令 → 标签，原始步中位数（5–95%）",
         f"{capn['steps_close_to_grasp']['median']:.0f}（{capn['steps_close_to_grasp']['p5']:.0f}–{capn['steps_close_to_grasp']['p95']:.0f}）",
         f"{gc['steps_close_first_to_label']['median']:.0f}（{gc['steps_close_first_to_label']['p5']:.0f}–"
         f"{gc['steps_close_first_to_label']['p95']:.0f}）"),
        ("对闭合指令：差值中位数 / 差值 < 0.05 的比例", f"{capn['vs_close']['median']:.3f} / {pct(capn['vs_close']['share_below_tol'], 1)}",
         f"{gc['norm_vs_close_first']['median']:.3f} / {pct(gc['norm_vs_close_first']['share_below_tol'], 1)}"),
        ("对手指停止合拢：差值中位数 / 差值 < 0.05 的比例", f"{capn['vs_stop']['median']:.3f} / {pct(capn['vs_stop']['share_below_tol'], 1)}",
         f"{gc['norm_vs_stop']['median']:.3f} / {pct(gc['norm_vs_stop']['share_below_tol'], 1)}"),
        ("手指停在物体上，标签判定更晚", f"{cc[late_key]}（{pct(cc[late_key], ctot)}）", f"{c.get('late_contact', 0)}（{pct(c.get('late_contact', 0), tot)}）"),
        ("子任务里闭合不止一次（CapPro 叫重新抓取）", f"{cc[reg_key]}（{pct(cc[reg_key], ctot)}）", f"{c.get('regrasp', 0)}（{pct(c.get('regrasp', 0), tot)}）"),
        ("手指在标签之前已完全合拢", f"{cc[closed_key]}（{pct(cc[closed_key], ctot)}）", f"{c.get('closed_empty', 0)}（{pct(c.get('closed_empty', 0), tot)}）"),
        ("抓取段被拆开（CapPro 的合并规则）", f"{capn['corrected']} 条，已在 CapPro 的阶段里修正",
         f"{gc['split_hold']['demos']} 条（{gc['split_hold']['tasks']} 个任务），其中 {gc['split_hold']['in_cappro_episodes']} 条"
         f"就是 CapPro 修正的那 {gc['split_hold']['cappro_corrections_found_here']} 条"),
    ]
    out = ["| | CapPro M2（`cappro/outputs/report/phases_check.json`） | 本报告（`cache/gripper_check.json`） |", "| --- | --- | --- |"]
    out += [f"| {a} | {b} | {c_} |" for a, b, c_ in rows]
    return "\n".join(out)


def table_ego(ego) -> str:
    out = ["| suite | 任务 | 人手示范 | 对上 |", "| --- | --- | --- | --- |"]
    for s, v in ego["by_suite"].items():
        out.append(f"| {FR.SUITE_LABEL[s]} | {v['tasks']} | {v['demos']:,} | {v['matched']:,}（{pct(v['matched'], v['demos'])}） |")
    out.append(f"| **合计** | **{ego['tasks']}** | **{ego['demos']:,}** | **{ego['matched']:,}（{pct(ego['matched'], ego['demos'])}）** |")
    return "\n".join(out)


def table_unmatched(ego) -> str:
    out = ["| suite | LIBERO-Ego 任务号 | 任务 | 对上 | 捏合次数分布（次数: 条数） |", "| --- | --- | --- | --- | --- |"]
    for r in ego["unmatched_tasks"]:
        cyc = "，".join(f"{k}: {v}" for k, v in sorted(r["cycle_counts"].items()))
        out.append(f"| {FR.SUITE_LABEL[r['suite']]} | {r['task_id']} | {r['task'].replace('_', ' ')} | {r['matched']}/{r['demos']} | {cyc} |")
    return "\n".join(out)


def table_tasks(st, issues) -> str:
    per = {k: collections.Counter(t for t, _ in v) for k, v in issues["lists"].items()}
    label = {"split": "抓取段拆开", "false_grasp": "误判抓取"}
    out = ["| # | suite | 指令 | 子任务数 | 序列一致 | 最常见的子任务序列 | 最后一步仍满足 | 备注 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for i, t in enumerate(st["per_task"], 1):
        notes = []
        if not t["xml_reset"]:
            notes.append("没用 XML 重置")
        if t["implicit"]:
            notes.append("含隐含步骤")
        if t["task"] in st["variant_by_task"]:
            v = st["variant_by_task"][t["task"]]
            notes += [f"{CAUSE_ZH[k].split('：')[0]} {n}" for k, n in v.items() if k != "top"]
        notes += [f"{label[k]} {per[k][t['task']]}" for k in ("split", "false_grasp") if per[k][t["task"]]]
        out.append(f"| {i} | {FR.SUITE_LABEL[t['suite']]} | {t['language']} | {t['m']} | {round(t['share'] * t['n'])}/{t['n']} | "
                   f"{' → '.join(f'`{n}`' for n in t['top'])} | {t['success_last']}/{t['n']} | {'；'.join(notes)} |")
    return "\n".join(out)


def json_example() -> str:
    lab = C.label(*FM.MAIN[:2])
    d = lab["demos"][FM.MAIN[2]]
    lines = [f'"{FM.MAIN[2]}": {{',
             f'  "T": {d["T"]}, "success": {json.dumps(d["success"])}, "success_any": {json.dumps(d["success_any"])},',
             f'  "pred_first_true": {json.dumps(d["pred_first_true"])}, "pred_done": {json.dumps(d["pred_done"])},',
             f'  "grasps": {json.dumps(d["grasps"])},',
             '  "events": [']
    lines += [f"    {json.dumps(e)}," for e in d["events"]]
    lines[-1] = lines[-1].rstrip(",")
    lines += ["  ],", '  "subtasks": [']
    lines += [f"    {json.dumps(s)}," for s in d["subtasks"]]
    lines[-1] = lines[-1].rstrip(",")
    lines += ["  ]", "}"]
    head = {k: lab[k] for k in ("task", "suite", "language", "goal_predicates", "moved_objects", "canonical_implicit", "xml_reset")}
    return json.dumps(head, ensure_ascii=False) + "\n\n" + "\n".join(lines)


# ------------------------------------------------------------------------------------------------ html
def build_html(md_text: str) -> str:
    from markdown_it import MarkdownIt

    body = MarkdownIt("commonmark", {"html": True}).enable("table").render(md_text)

    def embed(m):
        data = base64.b64encode((C.HERE / m.group(1)).read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'

    body = re.sub(r'src="(figures/[^"]+\.png)"', embed, body)
    css = """
body{font-family:-apple-system,"Segoe UI","PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif;max-width:1180px;
margin:2em auto;padding:0 1.2em;line-height:1.65;color:#222}
h1{border-bottom:2px solid #333;padding-bottom:.3em}h2{border-bottom:1px solid #ccc;padding-bottom:.2em;margin-top:2em}
table{border-collapse:collapse;margin:1em 0;font-size:.9em;display:block;overflow-x:auto}
th,td{border:1px solid #d0d0d0;padding:.35em .7em;vertical-align:top}th{background:#f3f3f3}
tr:nth-child(even) td{background:#fafafa}img{max-width:100%;border:1px solid #eee;margin:.6em 0}
code{background:#f3f3f3;padding:.1em .3em;border-radius:3px;font-size:.9em}pre{background:#f6f6f6;padding:.8em;overflow-x:auto}
pre code{background:none;padding:0}blockquote{color:#555;border-left:4px solid #ddd;margin:0;padding:.2em 1em}
"""
    return (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>LIBERO 子任务标签报告</title>'
            f"<style>{css}</style></head><body>{body}</body></html>")


def main():
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, second=0, microsecond=0)
    st, gc, rr, ego, capn, issues, sets, audit = load_inputs()
    figs = [FR.fig_key_numbers(st, gc, ego, rr, issues), FM.fig_pipeline(st), FM.fig_main_example(), FM.fig_more_examples(),
            FR.fig_dataset(st), FR.fig_consistency(st), FR.fig_timing(st), FR.fig_progress(), FR.fig_gallery(),
            FM.fig_edge_cases(st, gc, audit), FR.fig_gripper(gc)]
    shutil.copy2(C.EICL / "figures/a3_human_robot_alignment.png", C.FIG / "ref_a3_human_robot_alignment.png")
    figs.append("figures/ref_a3_human_robot_alignment.png")
    print("figures:", *figs, sep="\n  ")

    numbers = {
        "generated_at_utc": f"{now:%Y-%m-%d %H:%M}",
        "sources": {"labels": str(C.LABELS), "summary": str(C.SUMMARY), "labeler": str(C.LABELER), "raw_hdf5": str(C.RAW),
                    "ego_summary": str(C.EGO_SUMMARY), "cappro_phases_check": str(C.CAPPRO_PHASES_CHECK),
                    "labeler_log": str(C.LABEL_LOG)},
        "stats": {k: v for k, v in st.items() if k not in ("per_task", "variant_demos", "missed_grasp_demos")},
        "issues": issues,
        "gripper_check": {k: v for k, v in gc.items() if k not in ("rows", "row_fields")},
        "rerun": {"n": rr["n"], "same": rr["same"], "demos": list(rr["demos"])},
        "regrasp_audit": {k: v for k, v in audit.items() if k != "rows"},
        "manual_false_grasp": MANUAL_FALSE_GRASP,
        "libero_ego": ego, "cappro_m2": capn,
    }
    (C.HERE / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False, default=str))
    with open(C.HERE / "per_task.csv", "w") as f:
        f.write("suite,task,language,n,success_any,success_last,m,share,n_sequences,xml_reset,implicit,top\n")
        for t in st["per_task"]:
            f.write(",".join([t["suite"], t["task"], f'"{t["language"]}"', str(t["n"]), str(t["success_any"]),
                              str(t["success_last"]), str(t["m"]), f"{t['share']:.2f}", str(t["n_sequences"]),
                              str(t["xml_reset"]), "|".join(t["implicit"]), f'"{" > ".join(t["top"])}"']) + "\n")

    d = st["duration_steps"]
    sec = lambda f: f"{d[f]['median'] / C.HZ:.1f}"  # noqa: E731
    vc = st["variant_causes"]
    lt = st["late_settle"]
    pan = st["variant_by_task"]["KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf"]
    impl_task = "open_the_top_drawer_and_put_the_bowl_inside"
    impl_n = st["suites"]["libero_goal"]["families"].get("implicit", 0)
    sh = gc["split_hold"]
    rr_audit = json.loads((C.CACHE / "rerun_check_audit.json").read_text())
    rows = [dict(zip(gc["row_fields"], r)) for r in gc["rows"]]
    late_lag = np.array([r["end_fixed"] - r["stop"] for r in rows if r["cat"] == "late_contact"])
    noclose = [r for r in rows if r["close_first"] is None]
    loss_by_task = collections.Counter(d["task"] for d in st["variant_demos"] if d["cause"] == "order_temporary_loss")
    short = st["short_subtasks"]["list"]
    s_order = sum((s["task"], s["demo"]) in sets["order"] for s in short)
    s_split = sum((s["task"], s["demo"]) in sets["split"] and (s["task"], s["demo"]) not in sets["order"] for s in short)
    s_fg = sum((s["task"], s["demo"]) in sets["false_grasp"] and (s["task"], s["demo"]) not in sets["order"] | sets["split"]
               for s in short)
    # grasp labels whose object was already picked up in an earlier subtask (outside the audit of section 4.3)
    audited = {(r["task"], r["demo"], r["k"]) for r in audit["rows"]}
    prev_sub = []
    for r in rows:
        dm = C.label(r["suite"], r["task"])["demos"][r["demo"]]
        sub = dm["subtasks"][r["k"]]
        before = [x for x in dm["grasps"].get(sub["name"].split()[1], []) if x[0] < sub["start"] and x[0] < r["end_fixed"]]
        if before and (r["task"], r["demo"], r["k"]) not in audited:
            prev_sub.append((r["task"], r["demo"]))
    assert all(p in sets["order"] for p in prev_sub), "text says these are all order variants"
    # every unmatched LIBERO-Ego demo has more pinches than grasp subtasks, in tasks without articulated subtasks
    for t in json.loads(C.EGO_SUMMARY.read_text()):
        if t["matched"] < t["demos"]:
            need = sum(n.startswith("grasp") for n in t["sequence"])
            assert not any(n.split()[0] in ("open", "close", "turnon", "turnoff") for n in t["sequence"])
            extra = sum(v for k, v in t["cycle_counts"].items() if int(k) > need)
            assert extra == t["demos"] - t["matched"] and max(int(k) for k in t["cycle_counts"]) - need <= 2, t["task"]
    ic = issues["in_cappro"]
    assert ic["cappro_not_in_canonical_order_equals_order_plus_implicit"], "CapPro's non-canonical list changed; fix the text"
    fill_extra = {
        "CAP_SPLIT": str(ic["split"]), "CAP_ORDER": str(ic["order"]), "CAP_IMPL": str(ic["implicit"]),
        "CAP_ORDER_IMPL": str(ic["order"] + ic["implicit"]),
        "V_STACK": str(sum(v for t, v in loss_by_task.items() if "stack" in t)),
        "V_MUG": str(loss_by_task["LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate"]),
        "V_MOKA": str(loss_by_task["KITCHEN_SCENE8_put_both_moka_pots_on_the_stove"]),
        "V_DRAWER": str(loss_by_task["KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it"]),
        "SHORT_SPLIT": str(s_split), "SHORT_FG": str(s_fg), "SHORT_OTHER": str(len(short) - s_order - s_split - s_fg),
        "PREV_SUB": str(len(prev_sub)),
        "G_LATE_P5": f"{np.percentile(late_lag, 5):.0f}", "G_LATE_P95": f"{np.percentile(late_lag, 95):.0f}",
        "G_NOCLOSE_BEFORE": str(sum(r["close_last"] is not None and r["close_last"] < r["start"] for r in noclose)),
        "LATE_GAP_S": f"{st['late_settle']['gap_steps']['median'] / C.HZ:.1f}",
        "AUDIT_N": str(audit["subtasks"]), "AUDIT_REAL": str(audit["by_class"].get("real_second_grasp", 0)),
        "AUDIT_FALLBACK": str(audit["by_class"].get("fallback_rule_after_release", 0)),
        "AUDIT_NOPAD": str(audit["by_class"].get("object_never_reports_pad_contact", 0)),
        "FG_OPEN": str(audit["open_at_boundary"]["subtasks"]), "FG_N": str(issues["false_grasp"]),
        "FG_LATE_MIN": str(min(audit["open_at_boundary"]["label_late_by_steps"])),
        "FG_LATE_MAX": str(max(audit["open_at_boundary"]["label_late_by_steps"])),
        "FG_UNVERIFIED": str(sum(r["class"] == "fallback_rule_after_release" and r["cmd_closed_at_boundary"]
                                 for r in audit["rows"]) - len(MANUAL_FALSE_GRASP)),
        "CAP_FG": str(issues["in_cappro"]["false_grasp"]),
        "AUDIT_RR_N": str(len(rr_audit)),
        "G_COMPARABLE": f"{gc['norm_vs_stop']['n']:,}",
        "AUDIT_RR_SAME": str(sum(all(r["same_as_stored"].values()) for r in rr_audit.values())),
    }
    assert sum(loss_by_task.values()) == sum(int(fill_extra[k]) for k in ("V_STACK", "V_MUG", "V_MOKA", "V_DRAWER"))
    # the text says every grasp boundary without a new close command closed before the subtask start, all in the
    # stacking and two-moka-pot tasks
    assert fill_extra["G_NOCLOSE_BEFORE"] == str(len(noclose))
    assert all("stack" in r["task"] or r["task"] == "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove" for r in noclose)
    fill = {
        "NOW": f"{now:%Y-%m-%d %H:%M}",
        "TASKS": str(st["tasks"]), "DEMOS": f"{st['demos']:,}", "STATES": f"{st['states']:,}",
        "SUCC_ANY": f"{st['success_any']:,}", "SUCC_LAST": f"{st['success_last']:,}",
        "SUCC_LAST_PCT": pct(st["success_last"], st["demos"]), "LOST": str(st["success_any"] - st["success_last"]),
        "M1": str(st["m_tasks"].get(1, 0)), "M2": str(st["m_tasks"].get(2, 0)), "M3": str(st["m_tasks"].get(3, 0)),
        "M4": str(st["m_tasks"].get(4, 0)),
        "MD1": f"{st['m_demos'].get(1, 0):,}", "MD2": f"{st['m_demos'].get(2, 0):,}", "MD3": f"{st['m_demos'].get(3, 0):,}",
        "MD4": f"{st['m_demos'].get(4, 0):,}",
        "SHARE1": str(st["share_1_tasks"]), "NVAR_TASKS": str(len(st["variant_by_task"])),
        "NVAR_DEMOS": str(sum(v for k, v in vc.items() if k != "top")),
        "SUBTASKS": f"{st['subtasks_total']:,}", "F_GRASP": f"{st['families']['grasp']:,}",
        "F_PLACE": f"{st['families']['place']:,}", "F_ART": f"{st['families']['articulation']:,}",
        "F_IMPL": str(st["families"].get("implicit", 0)),
        "PRED_TOTAL": str(st["pred_total"]), "PRED_TYPES": "、".join(f"{k} {v}" for k, v in
                                                                      sorted(st["pred_types"].items(), key=lambda x: -x[1])),
        "D_GRASP": sec("grasp"), "D_PLACE": sec("place"), "D_ART": sec("articulation"), "D_IMPL": sec("implicit"),
        "GFRAC": f"{st['grasp_end_frac_2step']['median']:.2f}", "GFRAC_N": f"{st['grasp_end_frac_2step']['n']:,}",
        "GFRAC_P5": f"{st['grasp_end_frac_2step']['p5']:.2f}", "GFRAC_P95": f"{st['grasp_end_frac_2step']['p95']:.2f}",
        "LFRAC": f"{st['last_end_frac']['median']:.2f}",
        "TAIL": f"{st['tail_steps']['median']:.0f}", "TAIL_P5": f"{st['tail_steps']['p5']:.0f}",
        "TAIL_P95": f"{st['tail_steps']['p95']:.0f}", "TAIL_MAX": f"{st['tail_steps']['max']:.0f}",
        "T_MED": f"{st['T']['median']:.0f}", "T_MIN": f"{st['T']['min']:.0f}", "T_MAX": f"{st['T']['max']:.0f}",
        "T_MED_S": f"{st['T']['median'] / C.HZ:.1f}",
        "SHORT_N": str(st["short_subtasks"]["count"]), "SHORT_ORDER": str(s_order),
        "LATE_PRED": f"{lt['predicates']:,}", "LATE_DEMOS": f"{lt['demos']:,}", "LATE_PCT": pct(lt["demos"], st["demos"]),
        "LATE_GAP": f"{lt['gap_steps']['median']:.0f}",
        "V_ORDER_LOSS": str(vc.get("order_temporary_loss", 0)), "V_ORDER_FIRST": str(vc.get("order_first_true", 0)),
        "V_ORDER": str(issues["order"]), "V_IMPL": str(vc.get("implicit_missing", 0)),
        "MISSED": str(issues["missed_grasp"]), "PAN_MISSED": str(sum(pan.values()) - pan.get("grasp_extra", 0)),
        "PAN_N": str(sum(pan.values())), "KETCHUP": str(vc.get("grasp_missing", 0)),
        "SPLIT": str(sh["demos"]), "SPLIT_TASKS": str(sh["tasks"]), "SPLIT_MED": f"{sh['shift_steps']['median']:.0f}",
        "SPLIT_MIN": f"{sh['shift_steps']['min']:.0f}", "SPLIT_MAX": f"{sh['shift_steps']['max']:.0f}",
        "SPLIT_CAP": str(sh["in_cappro_episodes"]), "SPLIT_REST": str(sh["demos"] - sh["in_cappro_episodes"]),
        "SPLIT_SUITES": "、".join(f"{FR.SUITE_LABEL[k]} {v}" for k, v in sh["by_suite"].items()),
        "ISSUES": str(issues["demos"]), "ISSUES_PCT": pct(issues["demos"], st["demos"]), "ISSUES_OVERLAP": str(issues["overlap"]),
        "G_N": f"{gc['grasp_subtasks']:,}", "G_DEMOS": f"{gc['demos_with_grasp']:,}",
        "G_CLOSE_MED": f"{gc['steps_close_first_to_label']['median']:.0f}",
        "G_STOP_MED": f"{gc['steps_stop_to_label']['median']:.0f}",
        "G_STOP_SHARE": pct(gc["norm_vs_stop"]["share_below_tol"], 1), "G_CLOSE_SHARE": pct(gc["norm_vs_close_first"]["share_below_tol"], 1),
        "G_REGRASP": str(gc["categories_all"].get("regrasp", 0)), "G_LATE": str(gc["categories_all"].get("late_contact", 0)),
        "G_NOCLOSE": str(gc["no_close_after_start"]), "G_BEFORE": str(gc["label_before_close_first"]),
        "RR_N": str(rr["n"]), "RR_SAME": str(rr["same"]),
        "EGO_M": f"{ego['matched']:,}", "EGO_N": f"{ego['demos']:,}", "EGO_PCT": pct(ego["matched"], ego["demos"]),
        "EGO_TASKS": str(ego["tasks"]), "EGO_BAD_TASKS": str(len(ego["unmatched_tasks"])),
        "EGO_BAD": str(ego["demos"] - ego["matched"]),
        "XML_FALSE": str(len(st["xml_reset_false"])), "XML_FALSE_LIST": "、".join(f"`{t}`" for t in st["xml_reset_false"]),
        "IMPL_TASK": impl_task, "IMPL_N": str(impl_n),
        "RUN_WORKERS": str(st["labeler_run"]["workers"]), "RUN_SECONDS": str(st["labeler_run"]["seconds"]),
        "CAP_CORR": str(capn["corrected"]), "CAP_EPISODES": f"{capn['episodes']:,}",
        "TABLE_SUITES": table_suites(st), "TABLE_VARIANTS": table_variants(st), "TABLE_RERUN": table_rerun(rr),
        "TABLE_GRIPPER": table_gripper(gc, capn), "TABLE_EGO": table_ego(ego), "TABLE_UNMATCHED": table_unmatched(ego),
        "TABLE_TASKS": table_tasks(st, issues), "JSON_EXAMPLE": json_example(),
        **fill_extra,
    }
    tpl = (C.HERE / "src" / "report_template.md").read_text()
    md = re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m.group(1)], tpl)
    left = re.findall(r"\{\{\w+\}\}", md)
    assert not left, left
    for img in re.findall(r"\]\((figures/[^)]+)\)", md):
        assert (C.HERE / img).exists(), img
    (C.HERE / "REPORT.md").write_text(md)
    (C.HERE / "index.html").write_text(build_html(md))
    print("wrote REPORT.md, index.html, numbers.json, per_task.csv")


if __name__ == "__main__":
    main()

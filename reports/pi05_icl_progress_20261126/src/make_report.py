"""Build the pi0.5 ICL progress report: figures, tables, numbers.json, PROGRESS_REPORT.md and a self-contained index.html.

  cd /high_perf_store3/users/fuhu/zero-wam/reports/pi05_icl_progress_20261126
  /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make_report.py [--figures-only]

Only reads the icl and contextflow_pi05 project directories; writes only into this report directory.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import re
import shutil

import common as C
import figs_context
import figs_results
import figs_schematic
import figs_v3

REF_FIGS = ["tasks_eval.png", "context_example.png", "attention_mask.png", "rollouts_task44.png"]


def pct(k, n):
    return f"{100 * k / n:.1f}%"


def ci(k, n):
    lo, hi = C.wilson(k, n)
    return f"{100 * lo:.1f}–{100 * hi:.1f}"


def table_main() -> str:
    out = ["| 方法 | 成功次数 | 成功率（95% CI） | 至少成功一次的任务 | 对同系基线：只该方法成功 / 只基线成功，p |",
           "| --- | --- | --- | --- | --- |"]
    for gname, names in figs_results.GROUPS:
        out.append(f"| **{gname}** | | | | |")
        for n in names:
            k, N = C.succ(n), C.trials(n)
            base = C.BASELINE[C.FAMILY[n]]
            if n == base:
                cmp = "（基线）"
            else:
                x, y, p = C.paired(n, base)
                cmp = f"{x} / {y}，p = {C.fmt_p(p)}" + ("（对 π0.5 基线）" if C.FAMILY[n] == "copy" else "")
            name = f"**{C.LABEL[n]}**" if n in ("pi0_fast_libero", "pi05_libero", "knn_copy_task") else C.LABEL[n]
            out.append(f"| {name} | {k}/{N} | {pct(k, N)}（{ci(k, N)}） | {C.tasks_with_success(n)} | {cmp} |")
    return "\n".join(out)


def table_paired() -> str:
    out = ["| 比较（A 对 B） | 只 A 成功 | 只 B 成功 | p |", "| --- | --- | --- | --- |"]
    for a, b in figs_results.PAIRS_MODEL + figs_results.PAIRS_COPY:
        x, y, p = C.paired(a, b)
        out.append(f"| {C.SHORT[a]} 对 {C.SHORT[b]} | {x} | {y} | {C.fmt_p(p)} |")
    return "\n".join(out)


def table_probe() -> str:
    out = ["| 模型 | kNN 上下文 | 本任务随机帧 | 相邻任务号的示范 | kNN 比随机帧好的任务（p） | kNN 比别的任务好的任务（p） |",
           "| --- | --- | --- | --- | --- | --- |"]
    for lab, run in C.PROBE_NOCTX:
        out.append(f"| {lab} | {C.probe(run)['mean']:.4f} | – | – | – | – |")
    for r in C.PROBE_ROWS:
        out.append(f"| {r['label']} | {r['knn']:.4f} | {r['random']:.4f} | {r['other']:.4f} | "
                   f"{r['knn_lt_random']}/{r['n']}（{C.fmt_p(r['p_random'])}） | "
                   f"{r['knn_lt_other']}/{r['n']}（{C.fmt_p(r['p_other'])}） |")
    return "\n".join(out)


def table_retrieval() -> str:
    rows = [("RICL，任务库 kNN + 插值", "ricl_run1_task"), ("RICL，共享库 kNN", "ricl_run1_shared"),
            ("RICL，共享库随机检索", "ricl_run1_shared_random"), ("v1，任务库 kNN", "pi05_ricl_mix_run1_task"),
            ("v1，共享库 kNN", "pi05_ricl_mix_run1_shared"), ("kNN 动作复制，任务库", "knn_copy_task"),
            ("kNN 动作复制，共享库", "knn_copy_shared")]
    out = ["| 评测 | 检索到的帧 | 来自本任务 | 闭环成功率 |", "| --- | --- | --- | --- |"]
    for lab, run in rows:
        f, tot = C.same_task_fraction(run)
        out.append(f"| {lab} | {tot} | {100 * f:.1f}% | {pct(C.succ(run), C.trials(run))} |")
    return "\n".join(out)


def table_ricl_paper() -> str:
    sub = [t for t in C.TASKS if C.R["ricl_run1_shared"][t]["num_success"] > 0]
    rows = [("π0-FAST 基线（不做 RICL 训练）", "pi0_fast_libero", "未报告"),
            ("RICL-Image：共享库 kNN，不插值", "ricl_run1_shared", "40.0%"),
            ("RICL-Random：共享库随机检索，不插值", "ricl_run1_shared_random", "26.0%")]
    out = [f"| 方法 | 我们：49 个任务 | 我们：论文口径的 {len(sub)} 个任务 | arXiv:2610.05492（25 个任务） |",
           "| --- | --- | --- | --- |"]
    for lab, run, paper in rows:
        out.append(f"| {lab} | {pct(C.succ(run), C.trials(run))} | {pct(C.succ(run, sub), C.trials(run, sub))} | {paper} |")
    return "\n".join(out), sub


def table_zero() -> str:
    zs = figs_v3.zero_tasks()
    out = [f"| 方法 | 成功次数（{len(zs)} 个任务 × 10 次） |", "| --- | --- |"]
    for n in figs_v3.ZERO_RUNS:
        out.append(f"| {C.LABEL[n]} | {C.succ(n, zs)}/{C.trials(n, zs)} |")
    return "\n".join(out)


def table_cf_check(check) -> str:
    out = ["| 训练任务 | 指令 | B0 第 2000 步 |", "| --- | --- | --- |"]
    for c in check:
        out.append(f"| {c['name']} | {c['prompt']} | {c['succ']}/{c['n']} |")
    tot = sum(c["succ"] for c in check)
    out.append(f"| 合计 | | {tot}/{sum(c['n'] for c in check)} |")
    return "\n".join(out)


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
table{border-collapse:collapse;margin:1em 0;font-size:.92em;display:block;overflow-x:auto}
th,td{border:1px solid #d0d0d0;padding:.35em .7em;vertical-align:top}th{background:#f3f3f3}
tr:nth-child(even) td{background:#fafafa}img{max-width:100%;border:1px solid #eee;margin:.6em 0}
code{background:#f3f3f3;padding:.1em .3em;border-radius:3px;font-size:.92em}blockquote{color:#555;border-left:4px solid #ddd;
margin:0;padding:.2em 1em}
"""
    return (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>π0.5 上下文学习（ICL）实验进度</title>'
            f"<style>{css}</style></head><body>{body}</body></html>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, second=0, microsecond=0)
    b0 = C.cf_b0_progress()
    check = C.cf_step2000_check()

    figs = [figs_schematic.fig_versions(), figs_results.fig_overview(), figs_schematic.fig_timeline(now, b0["eta"]),
            figs_results.fig_ricl_vs_paper(), figs_results.fig_paired(), figs_results.fig_heatmap(),
            figs_context.fig_probe(), figs_context.fig_context_vs_steps(), figs_v3.fig_noprompt(), figs_v3.fig_scenes(),
            figs_context.fig_losses(), figs_context.fig_retrieval(), figs_v3.fig_rollouts(),
            figs_schematic.fig_cf_b0(b0, check), figs_schematic.fig_cf_pipeline(b0)]
    for f in REF_FIGS:
        shutil.copy2(C.ICL / "report" / "figures" / f, C.FIG / f"ref_{f}")
        figs.append(f"figures/ref_{f}")
    print("figures:", *figs, sep="\n  ")
    if args.figures_only:
        return

    ricl_table, sub = table_ricl_paper()
    numbers = {
        "generated_at_utc": f"{now:%Y-%m-%d %H:%M}",
        "closed_loop": {n: {"success": C.succ(n), "trials": C.trials(n), "tasks_with_success": C.tasks_with_success(n),
                            "wilson95": C.wilson(C.succ(n), C.trials(n))} for n in C.RUNS},
        "paired": {f"{a} vs {b}": dict(zip(("only_a", "only_b", "p"), C.paired(a, b)))
                   for a, b in figs_results.PAIRS_MODEL + figs_results.PAIRS_COPY},
        "ricl_paper_subset": {"tasks": sub, "paired_image_vs_random_subset":
                              dict(zip(("only_image", "only_random", "p"),
                                       C.paired("ricl_run1_shared", "ricl_run1_shared_random", set(sub))))},
        "probe": C.PROBE_ROWS,
        "same_task_retrieval": {n: C.same_task_fraction(n)[0] for n in
                                ["ricl_run1_shared", "pi05_ricl_mix_run1_shared", "knn_copy_shared",
                                 "ricl_run1_shared_random"]},
        "zero_tasks": {"tasks": figs_v3.zero_tasks(),
                       **{n: C.succ(n, figs_v3.zero_tasks()) for n in figs_v3.ZERO_RUNS}},
        "contextflow_b0": {k: (str(v) if isinstance(v, dt.datetime) else v) for k, v in b0.items()
                           if k not in ("steps", "losses")},
        "contextflow_step2000_check": check,
    }
    (C.HERE / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False, default=str))

    sub_x, sub_y, sub_p = C.paired("ricl_run1_shared", "ricl_run1_shared_random", set(sub))
    all_x, all_y, all_p = C.paired("ricl_run1_shared", "ricl_run1_shared_random")
    fill = {
        "NOW": f"{now:%Y-%m-%d %H:%M}",
        "TABLE_MAIN": table_main(), "TABLE_PAIRED": table_paired(), "TABLE_PROBE": table_probe(),
        "TABLE_RETRIEVAL": table_retrieval(), "TABLE_RICL_PAPER": ricl_table, "TABLE_ZERO": table_zero(),
        "TABLE_CF_CHECK": table_cf_check(check),
        "RICL_SUB_N": str(len(sub)), "RICL_SUB_PAIRED": f"{sub_x} / {sub_y}（p = {C.fmt_p(sub_p)}）",
        "RICL_ALL_PAIRED": f"{all_x} / {all_y}（p = {C.fmt_p(all_p)}）",
        "B0_STEP": str(b0["progress_step"]), "B0_TOTAL": str(b0["total"]),
        "B0_PCT": f"{100 * b0['progress_step'] / b0['total']:.0f}", "B0_LOSS0": f"{b0['losses'][0]:.3f}",
        "B0_LOSS": f"{b0['last_loss']:.3f}", "B0_LOSS_STEP": str(b0["last_step"]), "B0_RATE": f"{b0['rate']:.1f}",
        "B0_LAST": f"{b0['last']:%m-%d %H:%M}", "B0_ETA": f"{b0['eta']:%m-%d %H:%M}",
    }
    tpl = (C.HERE / "src" / "report_template.md").read_text()
    md = re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m.group(1)], tpl)
    left = re.findall(r"\{\{\w+\}\}", md)
    assert not left, left
    for img in re.findall(r"\]\((figures/[^)]+)\)", md):
        assert (C.HERE / img).exists(), img
    (C.HERE / "PROGRESS_REPORT.md").write_text(md)
    (C.HERE / "index.html").write_text(build_html(md))
    print("wrote PROGRESS_REPORT.md, index.html, numbers.json")


if __name__ == "__main__":
    main()

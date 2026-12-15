"""Machine D, D-M7: build outputs/report/REPORT_D.md (GOAL_D.md 8) and REPORT_D.json.

Sources (all read-only):
  D       outputs/eval/vid_{a,b}_ds/s42/{held,train}/..., probe.json; logs/D/train_vid_{a,b}_ds_s42.log
  A, B    outputs/eval/vid_{a,b}/s{42,43}/{held,train}/..., probe.json (the layout of state/M2_DONE; the result
          directories named in state/A_DONE, state/B_DONE take precedence when they exist); training logs
          logs/vid_{a,b}/train_s{42,43}.log
  robot   contextflow_pi05/outputs/eval/cf_a2_19999/task (CF-A' c1) and cf_a2_demo_siglip_19999/{task,none,mismatch},
          contextflow_pi05/outputs/report/demo_probe_cf_a2_demo_siglip.txt; CF-A' probe numbers from
          contextflow_pi05/outputs/report/CFA2.md
Every closed-loop file is classified by its own content (dstats.load_dir). The written conclusions are
outputs/report/REPORT_D_conclusions.md, included verbatim.

  source $VID/env_D.sh; python $VID/logs/D/scripts/report_D.py
"""

from __future__ import annotations

import json
import os
import pathlib
import random
import re
import socket
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import dstats as S  # noqa: E402

VID = S.VID
ZW = VID.parent
CF = ZW / "contextflow_pi05"
REP = VID / "outputs" / "report"
ROWS = [("vid_a_ds", 42), ("vid_a", 42), ("vid_a", 43), ("vid_b_ds", 42), ("vid_b", 42), ("vid_b", 43)]
TRAIN_LOGS = {("vid_a_ds", 42): VID / "logs/D/train_vid_a_ds_s42.log", ("vid_b_ds", 42): VID / "logs/D/train_vid_b_ds_s42.log",
              ("vid_a", 42): VID / "logs/vid_a/s42/train.log", ("vid_a", 43): VID / "logs/vid_a/s43/train.log",
              ("vid_b", 42): VID / "logs/vid_b/train_s42.log", ("vid_b", 43): VID / "logs/vid_b/train_s43.log"}
CONDS = ["h1", "h2", "h3", "h4", "h5", "h6", "h7_d1", "h7_d2"]
GATE = ["h1", "h4", "h6"]


def name(m, s):
    return f"{m} s{s}" if not m.endswith("_ds") else m


def done_dirs() -> dict:
    """Result directories named in state/A_DONE and state/B_DONE (lines containing outputs/eval/<model>/s<seed>)."""
    out = {}
    for f in ("A_DONE", "B_DONE"):
        p = VID / "state" / f
        if not p.exists():
            continue
        for m in re.finditer(r"(\S*outputs/eval/(vid_[ab])/s(4[23]))(/(held|train))?", p.read_text()):
            out.setdefault((m.group(2), int(m.group(3))), m.group(1))
    return out


def root_of(m, s, dd) -> pathlib.Path:
    r = dd.get((m, s)) or f"outputs/eval/{m}/s{s}"
    r = pathlib.Path(r)
    return r if r.is_absolute() else VID / r


def bootstrap_gap_diff(rd, rc, ca, cb, tasks=S.HELD, n=10000, seed=0):
    """Paired bootstrap over the (task, init state) pairs of (gap_D - gap_control), gap = rate(ca) - rate(cb)."""
    rows = []
    for t in tasks:
        if any((c, t) not in r for r in (rd, rc) for c in (ca, cb)):
            return None
        sd = [S.successes(rd[(c, t)]) for c in (ca, cb)]
        sc = [S.successes(rc[(c, t)]) for c in (ca, cb)]
        for i in sd[0]:
            rows.append((sd[0][i] - sd[1][i]) - (sc[0][i] - sc[1][i]))
    rng = random.Random(seed)
    m = len(rows)
    est = sum(rows) / m
    bs = sorted(sum(rows[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return {"diff": est, "ci95": (bs[int(0.025 * n)], bs[int(0.975 * n) - 1]), "pairs": m, "resamples": n}


def main() -> None:
    dd = done_dirs()
    data = {"time_utc": time.strftime("%F %T", time.gmtime()), "host": socket.gethostname(), "roots": {}, "results": {}}
    res, probes, problems = {}, {}, []
    for m, s in ROWS:
        root = root_of(m, s, dd)
        data["roots"][name(m, s)] = str(root)
        held, p1 = S.load_dir(root / "held")
        train, p2 = S.load_dir(root / "train")
        res[(m, s)] = {"held": held, "train": train}
        problems += p1 + p2
        f = root / "probe.json"
        probes[(m, s)] = json.load(open(f)) if f.exists() else None

    md = ["# REPORT_D: a separate demo SigLIP for the human-video models (machine D)", "",
          f"Generated {data['time_utc']} UTC on {socket.gethostname()} by `logs/D/scripts/report_D.py`. Task book "
          "`GOAL_D.md`; execution record `PROGRESS_D.md`; D's own tables `outputs/report/summary_D.md`. Numbers are "
          "successes / trials [Wilson 95% interval, %]; paired tests are two-sided exact McNemar over the (task, init "
          "state) pairs. Every number below is read from the files listed in section 8.", ""]
    concl = REP / "REPORT_D_conclusions.md"
    md += [concl.read_text().rstrip() if concl.exists() else "## Conclusions\n\n(pending)", ""]

    # -- 1. main table -----------------------------------------------------------------------------------------------
    md += ["## 1. Results: held-out tasks (h1-h7) and training-task gate", "",
           "**Overview** (totals over the 4 tasks; per-task numbers with intervals follow)", "",
           "| model | " + " | ".join(CONDS) + " | gate h1 (train tasks) |", "| --- |" + " --- |" * (len(CONDS) + 1)]
    for m, s in ROWS:
        r, tr = res[(m, s)]["held"], res[(m, s)]["train"]
        cells = [f"{sum(r[(c, t)]['num_success'] for t in S.HELD)}/200" if all((c, t) in r for t in S.HELD) else "-" for c in CONDS]
        g = f"{sum(tr[('h1', t)]['num_success'] for t in S.TRAIN)}/200" if all(("h1", t) in tr for t in S.TRAIN) else "-"
        md.append(f"| {name(m, s)} | " + " | ".join(cells) + f" | {g} |")
    md.append("")
    for c in CONDS:
        md += [f"**{c}** ({S.COND_TEXT[c]})", "", "| model | " + " | ".join(S.HELD) + " | total |", "| --- |" + " --- |" * 5]
        for m, s in ROWS:
            r = res[(m, s)]["held"]
            cells = [S.cell(r[(c, t)]["num_success"], r[(c, t)]["num_trials"]) if (c, t) in r else "-" for t in S.HELD]
            ok = all((c, t) in r for t in S.HELD)
            k, n = (sum(r[(c, t)]["num_success"] for t in S.HELD), sum(r[(c, t)]["num_trials"] for t in S.HELD)) if ok else (None, None)
            data["results"].setdefault(name(m, s), {})[f"held_{c}"] = {"k": k, "n": n, **{t: r[(c, t)]["num_success"] for t in S.HELD if (c, t) in r}}
            md.append(f"| {name(m, s)} | " + " | ".join(cells) + f" | {S.cell(k, n, pct=True)} |")
        md.append("")
    md += ["**Training-task gate** (TS1 TS2 TO1 TO2, 50 trials each; the gate is h1 total >= 70%)", "",
           "| model | cond | " + " | ".join(S.TRAIN) + " | total |", "| --- | --- |" + " --- |" * 5]
    for m, s in ROWS:
        r = res[(m, s)]["train"]
        for c in GATE:
            ok = all((c, t) in r for t in S.TRAIN)
            k, n = (sum(r[(c, t)]["num_success"] for t in S.TRAIN), sum(r[(c, t)]["num_trials"] for t in S.TRAIN)) if ok else (None, None)
            data["results"].setdefault(name(m, s), {})[f"train_{c}"] = {"k": k, "n": n}
            md.append(f"| {name(m, s)} | {c} | " + " | ".join(
                S.cell(r[(c, t)]["num_success"], r[(c, t)]["num_trials"]) if (c, t) in r else "-" for t in S.TRAIN)
                + f" | {S.cell(k, n, pct=True)} |")
    md.append("")

    # -- 2. paired tests ---------------------------------------------------------------------------------------------
    md += ["## 2. Paired tests: separate demo SigLIP against the shared one", "",
           "Same condition, D model first: only first = pairs where only the D model succeeded.", "",
           "| D model | control | cond | D | control | only D | only control | p |", "| --- |" + " --- |" * 7]
    data["paired"] = {}
    for dm, cm in (("vid_a_ds", "vid_a"), ("vid_b_ds", "vid_b")):
        for s in (42, 43):
            for c in ("h1", "h4", "h5", "h6"):
                pr = S.paired(res[(dm, 42)]["held"], res[(cm, s)]["held"], c, c)
                data["paired"][f"{dm}_vs_{cm}_s{s}_{c}"] = pr
                md.append(f"| {dm} | {cm} s{s} | {c} | " + (f"{pr['first']}/200 | {pr['second']}/200 | {pr['only_first']} | "
                                                          f"{pr['only_second']} | {S.fmt_p(pr['p'])} |" if pr else "- | - | - | - | - |"))
    md += ["", "Run-to-run spread for scale: the same CF-B configuration trained twice gave 17/200 and 31/200 (GOAL_D.md 8). "
           "D has one seed, so a difference counts only if it is clearly larger than that and the test is significant.", ""]
    md += ["**Spread between the controls' two seeds** (same configuration, seeds 42 and 43; held-out totals, McNemar s42 "
           "vs s43 over the 200 pairs)", "", "| control | " + " | ".join(CONDS) + " |", "| --- |" + " --- |" * len(CONDS)]
    data["seed_spread"] = {}
    for cm in ("vid_a", "vid_b"):
        cells = []
        for c in CONDS:
            pr = S.paired(res[(cm, 42)]["held"], res[(cm, 43)]["held"], c, c)
            data["seed_spread"][f"{cm}_{c}"] = pr
            cells.append(f"{pr['first']} vs {pr['second']} (p {S.fmt_p(pr['p'])})" if pr else "-")
        md.append(f"| {cm} | " + " | ".join(cells) + " |")
    md += ["", "**Training-task gate, D against the controls** (h1 and h4 on TS1 TS2 TO1 TO2, 200 pairs)", "",
           "| D model | control | cond | D | control | only D | only control | p |", "| --- |" + " --- |" * 7]
    for dm, cm in (("vid_a_ds", "vid_a"), ("vid_b_ds", "vid_b")):
        for s in (42, 43):
            for c in ("h1", "h4"):
                pr = S.paired(res[(dm, 42)]["train"], res[(cm, s)]["train"], c, c, tasks=S.TRAIN)
                data["paired"][f"{dm}_vs_{cm}_s{s}_train_{c}"] = pr
                md.append(f"| {dm} | {cm} s{s} | {c} | " + (f"{pr['first']}/200 | {pr['second']}/200 | {pr['only_first']} | "
                                                          f"{pr['only_second']} | {S.fmt_p(pr['p'])} |" if pr else "- | - | - | - | - |"))
    md.append("")
    md += ["**Gap h4 - h5 and h4 - h6 (no instruction: task's video against the paired task's video / no demo)**", "",
           "| model | h4 | h5 | h6 | h4 - h5 (pts) | p (h4 vs h5) | h4 - h6 (pts) | p (h4 vs h6) |", "| --- |" + " --- |" * 7]
    data["gaps"] = {}
    for m, s in ROWS:
        r = res[(m, s)]["held"]
        tot = {c: sum(r[(c, t)]["num_success"] for t in S.HELD) if all((c, t) in r for t in S.HELD) else None for c in ("h4", "h5", "h6")}
        p45, p46 = S.paired(r, r, "h4", "h5"), S.paired(r, r, "h4", "h6")
        g45 = (tot["h4"] - tot["h5"]) / 2 if tot["h4"] is not None and tot["h5"] is not None else None
        g46 = (tot["h4"] - tot["h6"]) / 2 if tot["h4"] is not None and tot["h6"] is not None else None
        data["gaps"][name(m, s)] = {"h4": tot["h4"], "h5": tot["h5"], "h6": tot["h6"], "h4_h5_pts": g45, "h4_h6_pts": g46,
                                    "p_h4_h5": p45 and p45["p"], "p_h4_h6": p46 and p46["p"]}
        f = lambda x: "-" if x is None else f"{x}/200"  # noqa: E731
        md.append(f"| {name(m, s)} | {f(tot['h4'])} | {f(tot['h5'])} | {f(tot['h6'])} | "
                  f"{'-' if g45 is None else f'{g45:+.1f}'} | {S.fmt_p(p45['p']) if p45 else '-'} | "
                  f"{'-' if g46 is None else f'{g46:+.1f}'} | {S.fmt_p(p46['p']) if p46 else '-'} |")
    md += ["", "Difference of the gaps (D minus control), paired bootstrap over the 200 (task, init state) pairs, 10,000 "
           "resamples, 95% interval, in percentage points:", "",
           "| D model | control | (h4 - h5) D - control | (h4 - h6) D - control |", "| --- | --- | --- | --- |"]
    data["gap_diff"] = {}
    for dm, cm in (("vid_a_ds", "vid_a"), ("vid_b_ds", "vid_b")):
        for s in (42, 43):
            b45 = bootstrap_gap_diff(res[(dm, 42)]["held"], res[(cm, s)]["held"], "h4", "h5")
            b46 = bootstrap_gap_diff(res[(dm, 42)]["held"], res[(cm, s)]["held"], "h4", "h6")
            data["gap_diff"][f"{dm}_vs_{cm}_s{s}"] = {"h4_h5": b45, "h4_h6": b46}
            g = lambda b: "-" if b is None else f"{100 * b['diff']:+.1f} [{100 * b['ci95'][0]:+.1f}, {100 * b['ci95'][1]:+.1f}]"  # noqa: E731
            md.append(f"| {dm} | {cm} s{s} | {g(b45)} | {g(b46)} |")
    md.append("")

    # -- 3. probe ----------------------------------------------------------------------------------------------------
    md += ["## 3. Offline probe: does the model read the video? (GOAL.md 8.6, no instruction)", "",
           "Mean over S1 S2 O1 O2 (24 query frames each). change = mean |a - a_true| of the first 5 predicted actions "
           "(7 dims, env units) against the prediction with the task's true video; MAE = against the recorded actions.", "",
           "| model | MAE true | other_task: change | other_task: MAE - MAE true | masked: change | masked: MAE - MAE true | "
           "shuffled: change | same_task_other: change | with instruction, other_task: change |", "| --- |" + " --- |" * 8]
    data["probe"] = {}
    for m, s in ROWS:
        p = probes[(m, s)]
        if not p:
            md.append(f"| {name(m, s)} |" + " - |" * 8)
            continue
        w, wi = p["mean_over_tasks"]["without"], p["mean_over_tasks"]["with"]
        data["probe"][name(m, s)] = {"without": w, "with": wi}
        md.append(f"| {name(m, s)} | {w['true']['mae']:.4f} | {w['other_task']['change']:.4f} | "
                  f"{w['other_task']['mae'] - w['true']['mae']:+.4f} | {w['masked']['change']:.4f} | "
                  f"{w['masked']['mae'] - w['true']['mae']:+.4f} | {w['shuffled']['change']:.4f} | "
                  f"{w['same_task_other']['change']:.4f} | {wi['other_task']['change']:.4f} |")
    md += ["", "Per task, no instruction, other_task change / MAE increase:", ""]
    for m, s in ROWS:
        p = probes[(m, s)]
        if p:
            md.append(f"- {name(m, s)}: " + "; ".join(
                f"{t} {p['results'][t]['without']['other_task']['change']:.4f} / "
                f"{p['results'][t]['without']['other_task']['mae'] - p['results'][t]['without']['true']['mae']:+.4f}"
                for t in p["results"]))
    md.append("")

    # -- 4. training -------------------------------------------------------------------------------------------------
    md += ["## 4. Training cost", "",
           "| model | last step | loss at 0 / 10k / last | s/step median [p10, p90] | wall hours | JAX peak GB / GPU | log |",
           "| --- |" + " --- |" * 6]
    data["training"] = {}
    curves = {}
    for m, s in ROWS:
        f = TRAIN_LOGS[(m, s)]
        if not f.exists():
            md.append(f"| {name(m, s)} | - | - | - | - | - | missing: {f.relative_to(VID)} |")
            continue
        lg = S.parse_trainlog(f)
        rows = lg["rows"]
        if not rows:
            md.append(f"| {name(m, s)} | - | - | - | - | - | {f.relative_to(VID)} |")
            continue
        by = {r["step"]: r for r in rows}
        wall = sum(r.get("step_time", 0) * 50 for r in rows[1:]) / 3600
        curves[name(m, s)] = rows
        data["training"][name(m, s)] = {"last_step": rows[-1]["step"], "loss0": rows[0]["loss"],
                                        "loss10k": by.get(10000, {}).get("loss"), "loss_last": rows[-1]["loss"],
                                        "step_time_median": lg["step_time_median"], "wall_hours": wall,
                                        "peak_mem_gb": lg["peak_mem_gb_max"]}
        l10 = by.get(10000, {}).get("loss")
        md.append(f"| {name(m, s)} | {rows[-1]['step']} | {rows[0]['loss']:.4f} / {'-' if l10 is None else f'{l10:.4f}'} / "
                  f"{rows[-1]['loss']:.4f} | {lg['step_time_median']:.2f} [{lg['step_time_p10']:.2f}, {lg['step_time_p90']:.2f}] | "
                  f"{wall:.1f} | {lg['peak_mem_gb_max']:.1f} | {f.relative_to(VID)} |")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        for k, rows in curves.items():
            ax.plot([r["step"] for r in rows], [r["loss"] for r in rows], label=k, lw=0.8)
        ax.set_yscale("log"), ax.set_xlabel("step"), ax.set_ylabel("training loss"), ax.legend()
        fig.tight_layout()
        png = (pathlib.Path("/tmp") if "--dry" in sys.argv else REP) / "train_curves_REPORT_D.png"
        fig.savefig(png, dpi=110)
        md += ["", "Curves: `outputs/report/train_curves_REPORT_D.png`."]
    except ImportError:
        pass
    md += ["", "s/step: wall seconds per step between log lines (data loading and checkpointing included, first line of "
           "each start left out). All six run on 4 H20 GPUs with batch 32; D's machine also ran D's mid-training checks "
           "on GPUs 2-3 for a short time (PROGRESS_D.md).", ""]

    # -- 5. robot demos ----------------------------------------------------------------------------------------------
    md += ["## 5. Robot demonstrations: cf_a2_demo_siglip against CF-A' (cf_a2)", ""]
    rob = {}
    for key, d in (("cf_a2 c1", CF / "outputs/eval/cf_a2_19999/task"), ("cf_a2_demo_siglip c1", CF / "outputs/eval/cf_a2_demo_siglip_19999/task"),
                   ("cf_a2_demo_siglip c2", CF / "outputs/eval/cf_a2_demo_siglip_19999/none"),
                   ("cf_a2_demo_siglip c3", CF / "outputs/eval/cf_a2_demo_siglip_19999/mismatch")):
        out = {}
        for f in sorted(d.glob("*/task_*.json")) if d.exists() else []:
            j = json.load(open(f))
            t = S.TASKS.get((j["suite"], j["task_id"]))
            if t in S.HELD:
                out[t] = j
        rob[key] = out
    md += ["| model / condition | " + " | ".join(S.HELD) + " | total |", "| --- |" + " --- |" * 5]
    data["robot"] = {}
    for key, out in rob.items():
        ok = all(t in out for t in S.HELD)
        k = sum(out[t]["num_success"] for t in S.HELD) if ok else None
        n = sum(out[t]["num_trials"] for t in S.HELD) if ok else None
        data["robot"][key] = {"k": k, "n": n, **{t: out[t]["num_success"] for t in out}}
        md.append(f"| {key} | " + " | ".join(S.cell(out[t]["num_success"], out[t]["num_trials"]) if t in out else "-" for t in S.HELD)
                  + f" | {S.cell(k, n, pct=True) if ok else 'missing'} |")
    a, b = rob["cf_a2_demo_siglip c1"], rob["cf_a2 c1"]
    if all(t in a and t in b for t in S.HELD):
        pr = S.paired({("h1", t): a[t] for t in S.HELD}, {("h1", t): b[t] for t in S.HELD}, "h1", "h1")
        data["robot"]["c1_paired"] = pr
        if pr:
            md += ["", f"Paired c1, cf_a2_demo_siglip vs cf_a2: only cf_a2_demo_siglip {pr['only_first']}, only cf_a2 "
                       f"{pr['only_second']}, p = {S.fmt_p(pr['p'])}."]
    probe_txt = CF / "outputs/report/demo_probe_cf_a2_demo_siglip.txt"
    md += ["", "Demo probe (embodied_icl's demo_probe_a2.py with the cf_a2_demo_siglip checkpoint; `change` of the "
           "first 5 actions when the demo images come from the other task). CF-A': 0.0003-0.0006 "
           "(`contextflow_pi05/outputs/report/CFA2.md`).", ""]
    if probe_txt.exists():
        md += ["```"] + [l.rstrip() for l in probe_txt.read_text().splitlines() if l.strip()] + ["```"]
        data["robot"]["probe_txt"] = probe_txt.read_text()
    else:
        md.append("- missing: `contextflow_pi05/outputs/report/demo_probe_cf_a2_demo_siglip.txt` does not exist yet.")
    prog = CF / "PROGRESS.md"
    if prog.exists():
        sec = [s for s in prog.read_text().split("\n## ") if "cf_a2_demo_siglip" in s and "evaluated" in s.splitlines()[0]]
        md += ["", "contextflow_pi05/PROGRESS.md, automatic entry: " + ("present" if sec else "not written yet")]
        if sec:
            md += ["", "> " + "\n> ".join(("## " + sec[-1]).splitlines())]
    md.append("")

    # -- 6. settings -------------------------------------------------------------------------------------------------
    md += ["## 6. Settings of the compared models", ""]
    for f in ("M3_SETTINGS", "M3_SETTINGS_B", "M3_SETTINGS_C", "A_DONE", "B_DONE", "D_DONE"):
        p = VID / "state" / f
        md.append(f"- state/{f}: " + (p.read_text().strip().splitlines()[0][:200] + " ..." if p.exists() else "absent"))
    for m, s in ROWS:
        cfgf = VID / "outputs/checkpoints" / m / f"s{s}" / "train_config.json"
        if cfgf.exists():
            c = json.loads(cfgf.read_text().splitlines()[-1])
            mc = c["model"]
            md.append(f"- {name(m, s)}: demo_frames {mc['demo_frames']}, demo_siglip {mc.get('demo_siglip', False)}, "
                      f"demo_siglip_grad {mc['demo_siglip_grad']}, freeze_siglip {mc['freeze_siglip']}, fsdp {c['fsdp_devices']}, "
                      f"batch {c['batch_size']}, steps {c['num_train_steps']}, seed {c['seed']}, prompt_dropout {c['prompt_dropout']}, "
                      f"host {c.get('host')} (`{cfgf.relative_to(VID)}`, last of {len(cfgf.read_text().splitlines())} lines)")
        else:
            md.append(f"- {name(m, s)}: `{cfgf.relative_to(VID)}` missing")
    md.append("")

    # -- 7. problems / 8. files --------------------------------------------------------------------------------------
    md += ["## 7. Loader problems", ""] + ([f"- {p}" for p in problems] or ["- none"]) + [""]
    md += ["## 8. Files", ""]
    for k, v in data["roots"].items():
        md.append(f"- {k}: `{pathlib.Path(v).relative_to(VID) if pathlib.Path(v).is_relative_to(VID) else v}/{{held,train}}`, probe `.../probe.json`")
    md += ["- robot demos: `contextflow_pi05/outputs/eval/{cf_a2_19999,cf_a2_demo_siglip_19999}/...`, "
           "`contextflow_pi05/outputs/report/demo_probe_cf_a2_demo_siglip.txt`, `contextflow_pi05/outputs/report/CFA2.md`, "
           "`contextflow_pi05/PROGRESS.md`",
           "- numbers of this report: `outputs/report/REPORT_D.json`; conclusions: `outputs/report/REPORT_D_conclusions.md`", ""]
    dest = pathlib.Path("/tmp") if "--dry" in sys.argv else REP
    (dest / "REPORT_D.md").write_text("\n".join(md) + "\n")
    (dest / "REPORT_D.json").write_text(json.dumps(data, indent=1, default=str))
    print(f"wrote {dest / 'REPORT_D.md'}; {len(problems)} loader problems")


if __name__ == "__main__":
    main()

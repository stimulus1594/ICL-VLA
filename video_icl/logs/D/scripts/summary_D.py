"""Machine D: build outputs/report/summary_D.md (GOAL_D.md 8) and summary_D.json from the files of vid_a_ds / vid_b_ds:
closed-loop results under outputs/eval/<model>/s42/{held,train,mid_10000}, the probe outputs/eval/<model>/s42/probe.json,
the protocol checks check_{held,train}.json, the training logs logs/D/train_<model>_s42.log (curves:
outputs/report/train_curves_D.png), the GPU snapshots of logs/D/monitor.log, the checkpoints' train_config.json and the
demo_img checks outputs/report/demo_img_check_<model>_{smoke,s42}_D.json. Hand-written notes, if any, come from
outputs/report/summary_D_notes.md and are included verbatim. Missing results are shown as "-".

  source $VID/env_D.sh; python $VID/logs/D/scripts/summary_D.py
"""

from __future__ import annotations

import json
import pathlib
import re
import socket
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import dstats as S  # noqa: E402

VID = S.VID
REP = VID / "outputs" / "report"
MODELS = {"vid_a_ds": {"gpus": [0, 1, 2, 3], "control": "vid_a"}, "vid_b_ds": {"gpus": [4, 5, 6, 7], "control": "vid_b"}}
PAIRS = [("h4", "h5"), ("h4", "h6"), ("h1", "h2"), ("h1", "h3")]
REL = lambda p: str(pathlib.Path(p).resolve().relative_to(VID))  # noqa: E731


def table(res: dict, conds, tasks, n_trials: int) -> list[str]:
    lines = ["| cond | " + " | ".join(tasks) + f" | total ({len(tasks) * n_trials}) |",
             "| --- |" + " --- |" * (len(tasks) + 1)]
    for c in conds:
        cells, k_all, n_all = [], 0, 0
        for t in tasks:
            r = res.get((c, t))
            if r is None:
                cells.append("-")
                continue
            cells.append(S.cell(r["num_success"], r["num_trials"]))
            k_all, n_all = k_all + r["num_success"], n_all + r["num_trials"]
        full = n_all == len(tasks) * n_trials
        lines.append(f"| {c} ({S.COND_TEXT[c]}) | " + " | ".join(cells) + f" | {S.cell(k_all, n_all, pct=True) if full else '-'} |")
    return lines


def totals(res: dict, conds, tasks) -> dict:
    out = {}
    for c in conds:
        rs = [res.get((c, t)) for t in tasks]
        if all(rs):
            k, n = sum(r["num_success"] for r in rs), sum(r["num_trials"] for r in rs)
            out[c] = {"k": k, "n": n, "per_task": {t: r["num_success"] for t, r in zip(tasks, rs)}, "wilson": S.wilson(k, n)}
    return out


def gpu_snapshots(models) -> dict:
    """Max / median nvidia-smi memory (MiB) per model's GPUs over the monitor snapshots taken while it trained (GPUs that
    never ran an evaluation during training: 0, 1 for vid_a_ds, 4-7 for vid_b_ds)."""
    p = VID / "logs" / "D" / "monitor.log"
    if not p.exists():
        return {}
    snaps, cur = [], None
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith("== "):
            cur = {"time": line[3:22], "gpus": {}, "steps": {}}
            snaps.append(cur)
        elif cur is not None and re.match(r"^\d, \d+ MiB", line):
            for part in line.split("|"):
                g, mem, _ = (x.strip() for x in part.split(","))
                cur["gpus"][int(g)] = int(mem.split()[0])
        elif cur is not None and re.match(r"^vid_[ab]_ds: Step (\d+)", line):
            m = re.match(r"^(vid_[ab]_ds): Step (\d+)", line)
            cur["steps"][m.group(1)] = int(m.group(2))
    out = {}
    clean = {"vid_a_ds": [0, 1], "vid_b_ds": [4, 5, 6, 7]}
    for m in models:
        vals, seen = [], {}
        for s in snaps:
            st = s["steps"].get(m)
            if st is None or st >= 19950 or st == seen.get("last"):
                if st is not None:
                    seen["last"] = st
                continue
            seen["last"] = st
            vals += [s["gpus"][g] for g in clean[m] if g in s["gpus"]]
        if vals:
            vals.sort()
            out[m] = {"snapshots": len(vals) // len(clean[m]), "max_mib": vals[-1], "median_mib": vals[len(vals) // 2],
                      "gpus": clean[m]}
    return out


def curves_png(logs: dict) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for m, lg in logs.items():
        rows = lg["rows"]
        if not rows:
            continue
        ax[0].plot([r["step"] for r in rows], [r["loss"] for r in rows], label=m, lw=0.8)
        rs = [r for r in rows if r["step"] > 0 and r.get("step_time", 99) < 30]
        ax[1].plot([r["step"] for r in rs], [r["step_time"] for r in rs], label=m, lw=0.8)
    ax[0].set_yscale("log"), ax[0].set_xlabel("step"), ax[0].set_ylabel("training loss (mean of 50 steps)"), ax[0].legend()
    ax[1].set_xlabel("step"), ax[1].set_ylabel("s / step (wall, incl. data)"), ax[1].legend()
    fig.suptitle("machine D: vid_a_ds / vid_b_ds, seed 42 (4 GPUs each, batch 32)")
    fig.tight_layout()
    path = REP / "train_curves_D.png"
    fig.savefig(path, dpi=110)
    return str(path)


def protocol(res: dict, model: str, n_trials: int, step: int) -> list[str]:
    """Independent re-check of every result file (not vid_eval's code): trials, init states, env seed, replan, config,
    checkpoint step, colour fix, demo / instruction of the condition, and the success count."""
    want_demo = {"h1": ("human", 0, 0, "task"), "h2": ("none", 0, 0, None), "h3": ("human_mismatch", 0, 0, "pair"),
                 "h4": ("human", 0, 1, "task"), "h5": ("human_mismatch", 0, 1, "pair"), "h6": ("none", 0, 1, None),
                 "h7_d1": ("human", 1, 1, "task"), "h7_d2": ("human", 2, 1, "task")}
    pair = {"S1": "libero_spatial/task08", "S2": "libero_spatial/task03", "O1": "libero_object/task05",
            "O2": "libero_object/task07"}
    own = {"S1": "libero_spatial/task03", "S2": "libero_spatial/task08", "O1": "libero_object/task07",
           "O2": "libero_object/task05", "TS1": "libero_spatial/task06", "TS2": "libero_spatial/task04",
           "TO1": "libero_object/task09", "TO2": "libero_object/task04"}
    bad = []
    for (c, t), r in sorted(res.items()):
        a, dm = r["args"], r.get("demo") or {}
        demo, k, np_, src = want_demo[c]
        checks = {
            "trials": r["num_trials"] == n_trials == len(r["trials"]) == a["num_trials"],
            "init states": [x["init_state"] for x in r["trials"]] == list(range(n_trials)) and a["init_offset"] == 0,
            "seed 7": a["seed"] == 7, "replan 5": a["replan_steps"] == 5, "config": a["config"] == model,
            "checkpoint": a["checkpoint"].rstrip("/").endswith(f"/{model}/s42/{step}"),
            "colour fix": (r.get("argv") or [""])[0] == "cf_colorspace_eval",
            "demo args": (a["demo"], int(a.get("demo_index", 0)), int(a["no_prompt"])) == (demo, k, np_),
            "demo used": dm.get("mode") == demo and bool(dm.get("no_prompt")) == bool(np_) and (
                dm.get("ego_video") == (None if src is None else f"{own[t] if src == 'task' else pair[t]}/demo_{k:02d}")),
            "successes": r["num_success"] == sum(bool(x["success"]) for x in r["trials"]),
        }
        bad += [f"{c} {t}: {name}" for name, ok in checks.items() if not ok]
    return bad


def main() -> None:
    data = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "models": {}}
    md = [f"# summary_D: vid_a_ds / vid_b_ds (human-video demos, separate demo SigLIP), seed 42",
          "",
          f"Machine D ({socket.gethostname()}). Generated {data['time_utc']} UTC by `logs/D/scripts/summary_D.py` from the "
          "files listed in the last section; numbers are \"successes / trials [Wilson 95% interval, %]\". Code: branch "
          "`video_icl_D`, tag `video_icl_D_m2` (922336b). Execution record: `PROGRESS_D.md`.", ""]
    notes = REP / "summary_D_notes.md"
    if notes.exists():
        md += [notes.read_text().rstrip(), ""]
    logs = {}
    for m, info in MODELS.items():
        d = data["models"][m] = {}
        base = VID / "outputs" / "eval" / m / "s42"
        for part in ("held", "train", "mid_10000"):
            res, probs = S.load_dir(base / part)
            d[part] = {"results": res, "problems": probs}
        tl = VID / "logs" / "D" / f"train_{m}_s42.log"
        logs[m] = S.parse_trainlog(tl) if tl.exists() else {"rows": [], "launches": []}
        cfgf = VID / "outputs" / "checkpoints" / m / "s42" / "train_config.json"
        d["train_config"] = [json.loads(x) for x in cfgf.read_text().splitlines()] if cfgf.exists() else []
        for k in ("smoke", "s42"):
            f = REP / f"demo_img_check_{m}_{k}_D.json"
            d[f"demo_img_{k}"] = json.load(open(f)) if f.exists() else None
        f = base / "probe.json"
        d["probe"] = json.load(open(f)) if f.exists() else None
        for k in ("held", "train"):
            f = base / f"check_{k}.json"
            d[f"check_{k}"] = json.load(open(f)) if f.exists() else None
        f = base / "mid_10000" / "check.json"
        d["check_mid"] = json.load(open(f)) if f.exists() else None
    gpu = gpu_snapshots(MODELS)
    png = curves_png(logs)

    # -- settings and training ---------------------------------------------------------------------------------------
    md += ["## 1. Settings actually used", ""]
    md += ["| model | control | demo frames | demo SigLIP | demo path gradient | GPUs (FSDP) | batch | steps | lr | seed | "
           "instruction dropout | code |", "| --- |" + " --- |" * 11]
    for m, info in MODELS.items():
        tc = data["models"][m]["train_config"]
        if not tc:
            md.append(f"| {m} | {info['control']} |" + " - |" * 10)
            continue
        c = tc[-1]
        mc, lr = c["model"], c["lr_schedule"]
        launches = logs[m]["launches"]
        code = re.search(r"code (\S+ \S+)", launches[-1]).group(1) if launches else "-"
        md.append(f"| {m} | {info['control']} | {mc['demo_frames']} | {'separate (demo_img)' if mc['demo_siglip'] else 'shared'} | "
                  f"{'yes (demo_img trained)' if mc['demo_siglip'] else mc['demo_siglip_grad']} | {c['env']['CUDA_VISIBLE_DEVICES']} "
                  f"({c['fsdp_devices']}) | {c['batch_size']} | {c['num_train_steps']} | cosine, warmup {lr.get('warmup_steps')}, "
                  f"peak {lr.get('peak_lr')}, end {lr.get('decay_lr')} | {c['seed']} | {c['prompt_dropout']} | {code} |")
    md += ["", "All from `outputs/checkpoints/<model>/s42/train_config.json` (one line per start; the last line is shown) and "
           "the launch lines of the training logs. state/M3_SETTINGS: 16 frames, demo path with gradient, no fallback of "
           "GOAL.md 7; no M3_SETTINGS_B / M3_SETTINGS_C existed when D started.", ""]

    md += ["## 2. Training", ""]
    md += ["| model | launches | last step | loss at 0 / 1k / 5k / 10k / 15k / last | s/step median [p10, p90] | wall hours | "
           "JAX peak GB / GPU | nvidia-smi GB / GPU (max, median) |", "| --- |" + " --- |" * 7]
    for m in MODELS:
        lg, rows = logs[m], logs[m]["rows"]
        if not rows:
            md.append(f"| {m} |" + " - |" * 7)
            continue
        by = {r["step"]: r for r in rows}

        def at(s):
            r = by.get(s) or min(rows, key=lambda x: abs(x["step"] - s))
            return f"{r['loss']:.4f}" if abs(r["step"] - s) <= 50 else "-"

        last = rows[-1]
        wall = sum(r.get("step_time", 0) * 50 for r in rows[1:]) / 3600
        g = gpu.get(m)
        md.append(f"| {m} | {len(lg['launches'])} | {last['step']} | {at(0)} / {at(1000)} / {at(5000)} / {at(10000)} / "
                  f"{at(15000)} / {last['loss']:.4f} | {lg['step_time_median']:.2f} [{lg['step_time_p10']:.2f}, "
                  f"{lg['step_time_p90']:.2f}] | {wall:.1f} | {lg['peak_mem_gb_max']:.1f} | "
                  + (f"{g['max_mib'] / 1024:.1f}, {g['median_mib'] / 1024:.1f} (GPUs {g['gpus']}, {g['snapshots']} snapshots) |" if g else "- |"))
        data["models"][m]["training"] = {"last_step": last["step"], "loss_last": last["loss"],
                                         "loss": {s: by[s]["loss"] for s in (0, 1000, 5000, 10000, 15000) if s in by},
                                         "step_time_median": lg["step_time_median"], "step_time_p10": lg["step_time_p10"],
                                         "step_time_p90": lg["step_time_p90"], "wall_hours": wall,
                                         "peak_mem_gb": lg["peak_mem_gb_max"], "nvidia_smi": g, "launches": lg["launches"]}
    md += ["", "Loss: mean training loss of the 50 steps before each log line (the logged \"last\" is the step shown). "
           "s/step: wall seconds per step between log lines (includes data loading and checkpoint saving), the first "
           "logged step of each start (compilation) left out; wall hours = sum over the log lines. JAX peak: "
           "`peak_mem_gb` of the log (largest peak_bytes_in_use over the process's GPUs). nvidia-smi: memory in use on "
           "the model's GPUs that ran no evaluation process during training (0-1 for vid_a_ds, 4-7 for vid_b_ds), every "
           "10 minutes (`logs/D/monitor.log`); it includes what the XLA allocator keeps reserved. The vid_b_ds maximum "
           "includes the EGL render contexts of D's mid-checks and of the vid_a_ds evaluation, which landed on GPUs 4-7 "
           "(EGL device order, PROGRESS_D.md 11-30 08:50); the median is the training alone."
           + (f" Curves: `{REL(png)}`." if png else ""), ""]

    # -- demo_img ----------------------------------------------------------------------------------------------------
    md += ["## 3. demo_img against pi05_base's SigLIP", ""]
    md += ["| model | checkpoint | tower | tensors changed | relative L2 change min / median / max | smallest fraction of "
           "changed elements |", "| --- |" + " --- |" * 5]
    for m in MODELS:
        for k in ("smoke", "s42"):
            d = data["models"][m][f"demo_img_{k}"]
            if not d:
                md.append(f"| {m} | {k} | - | - | - | - |")
                continue
            for tower, s in d["towers"].items():
                fr = min(r["frac_elements_changed"] for r in s["per_tensor"].values())
                md.append(f"| {m} | {REL(d['checkpoint'])} | {tower} | {s['changed']}/{s['tensors']} | "
                          f"{s['rel_l2_change_min']:.2e} / {s['rel_l2_change_median']:.2e} / {s['rel_l2_change_max']:.2e} | {fr:.3f} |")
    md += ["", "relative L2 change = |W - W_pi05base| / |W_pi05base| per tensor (`logs/D/scripts/demo_img_check.py`; "
           "files `outputs/report/demo_img_check_<model>_{smoke,s42}_D.json`). Both towers start from pi05_base's "
           "PaliGemma/img (unit test 3 of D-M2).", ""]
    traj = []
    for m in MODELS:
        for st in (2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 19999):
            f = REP / (f"demo_img_check_{m}_s42_D.json" if st == 19999 else f"demo_img_check_{m}_s42_{st}_D.json")
            if f.exists():
                d = json.load(open(f))
                traj.append((m, st, d["towers"]["demo_img"], d["towers"]["PaliGemma/img"]))
    if traj:
        steps = sorted({t[1] for t in traj})
        md += ["During training (every saved checkpoint, `outputs/report/demo_img_check_<model>_s42_<step>_D.json`; step "
               "19999 is the final file above): median relative L2 change from pi05_base's SigLIP, demo_img / "
               "PaliGemma/img. All 23 tensors of both towers had changed at every step unless noted.", "",
               "| model | " + " | ".join(str(s) for s in steps) + " |", "| --- |" + " --- |" * len(steps)]
        for m in MODELS:
            cells = {st: f"{a['rel_l2_change_median']:.1e} / {b['rel_l2_change_median']:.1e}"
                     + ("" if a["changed"] == b["changed"] == 23 else f" ({a['changed']}, {b['changed']} changed)")
                     for mm, st, a, b in traj if mm == m}
            md.append(f"| {m} | " + " | ".join(cells.get(s, "-") for s in steps) + " |")
        md.append("")

    # -- closed loop -------------------------------------------------------------------------------------------------
    md += ["## 4. Mid-training check (step 10000, 10 trials each, GOAL.md 8.7; not a result)", ""]
    for m in MODELS:
        res = data["models"][m]["mid_10000"]["results"]
        md += [f"**{m}**", ""] + table(res, ["h4", "h6"], ["TS1", "TO1", "S1", "O1"], 10) + [""]
    md += ["## 5. Training-task gate (GOAL.md 8.4; h1 total must be at least 70%)", ""]
    for m in MODELS:
        res = data["models"][m]["train"]["results"]
        tot = totals(res, ["h1", "h4", "h6"], S.TRAIN)
        data["models"][m]["train_totals"] = tot
        gate = (f"h1 total {tot['h1']['k']}/{tot['h1']['n']} = {100 * tot['h1']['k'] / tot['h1']['n']:.1f}%: gate "
                f"{'PASSED' if tot['h1']['k'] >= 0.7 * tot['h1']['n'] else 'NOT passed'}") if "h1" in tot else "gate: pending"
        md += [f"**{m}** ({gate})", ""] + table(res, ["h1", "h4", "h6"], S.TRAIN, 50) + [""]
    md += ["## 6. Held-out tasks (GOAL.md 8.2; 50 trials, init states 0-49, seed 7, replan 5, colour fix)", ""]
    for m in MODELS:
        res = data["models"][m]["held"]["results"]
        data["models"][m]["held_totals"] = totals(res, S.H_CONDS, S.HELD)
        md += [f"**{m}**", ""] + table(res, S.H_CONDS, S.HELD, 50)
        h7 = [res.get((c, t)) for c in ("h7_d1", "h7_d2") for t in S.HELD]
        if all(h7):
            k = sum(r["num_success"] for r in h7)
            md.append(f"| h7 (demo_01 + demo_02 together) | " + " | ".join(
                S.cell(res[("h7_d1", t)]["num_success"] + res[("h7_d2", t)]["num_success"], 100) for t in S.HELD)
                + f" | {S.cell(k, 400, pct=True)} |")
        md.append("")

    md += ["## 7. Paired tests inside D (two-sided exact McNemar, 200 (task, init state) pairs of the held-out tasks)", ""]
    md += ["| model | comparison | first | second | only first | only second | p |", "| --- |" + " --- |" * 6]
    for m in MODELS:
        res = data["models"][m]["held"]["results"]
        data["models"][m]["paired"] = {}
        for c1, c2 in PAIRS:
            pr = S.paired(res, res, c1, c2)
            data["models"][m]["paired"][f"{c1}_vs_{c2}"] = pr
            md.append(f"| {m} | {c1} vs {c2} | " + (f"{pr['first']}/200 | {pr['second']}/200 | {pr['only_first']} | "
                                                    f"{pr['only_second']} | {S.fmt_p(pr['p'])} |" if pr else "- | - | - | - | - |"))
    md += ["", "only first / only second: pairs where only the first / only the second condition succeeded.", ""]

    md += ["## 8. Offline probe (GOAL.md 8.6; mean over S1 S2 O1 O2, 24 query frames per task)", ""]
    md += ["MAE: mean absolute error of the first 5 predicted actions (7 dims, unnormalised) against the recorded "
           "actions; change: mean absolute difference to the prediction with the task's true video under the same "
           "instruction setting.", ""]
    for m in MODELS:
        p = data["models"][m]["probe"]
        md += [f"**{m}**" + (f" (`{REL(VID / 'outputs' / 'eval' / m / 's42' / 'probe.json')}`)" if p else ": pending"), ""]
        if not p:
            continue
        md += ["| instruction | demo | MAE | change | MAE - MAE(true) |", "| --- | --- | --- | --- | --- |"]
        for pm in ("without", "with"):
            mt = p["mean_over_tasks"][pm]
            for k in p["variants"]:
                md.append(f"| {pm} | {k} | {mt[k]['mae']:.4f} | {mt[k]['change']:.4f} | {mt[k]['mae'] - mt['true']['mae']:+.4f} |")
        md += ["", "Per task, without instruction, other_task: " + "; ".join(
            f"{t} change {p['results'][t]['without']['other_task']['change']:.4f}, MAE {p['results'][t]['without']['true']['mae']:.4f}"
            f" -> {p['results'][t]['without']['other_task']['mae']:.4f}" for t in p["results"]), ""]

    md += ["## 9. Protocol checks", ""]
    for m in MODELS:
        for k, key in (("held", "check_held"), ("train", "check_train"), ("mid_10000", "check_mid")):
            c = data["models"][m][key]
            probs = data["models"][m][k]["problems"]
            res = data["models"][m][k]["results"]
            n_exp = {"held": 32, "train": 12, "mid_10000": 8}[k]
            own = protocol(res, m, 10 if k == "mid_10000" else 50, 10000 if k == "mid_10000" else 19999) if res else None
            data["models"][m][f"own_check_{k}"] = {"files": len(res), "expected": n_exp, "problems": own}
            md.append(f"- {m} {k}: " + (f"`contextflow.vid_eval check`: {c['files']} files, {len(c['problems'])} problems"
                                        + (f" ({'; '.join(c['problems'][:3])})" if c["problems"] else "") if c else "check pending")
                      + (f"; independent re-check (`summary_D.py`): {len(res)}/{n_exp} files, {len(own)} problems"
                         + (f" ({'; '.join(own[:3])})" if own else "") if own is not None else "")
                      + (f"; loader problems: {probs}" if probs else ""))
    md += ["", "vid_eval check verifies for every file: suite and task, number of trials, init states 0..n-1, seed 7, "
           "replan 5, demo arguments and the demo actually used (LIBERO-Ego video or none) against the condition, "
           "config, checkpoint, the colour fix (argv[0] = cf_colorspace_eval) and the success count. The independent "
           "re-check repeats this with its own code, including the expected LIBERO-Ego video of every condition "
           "(own task's demo_00 / demo_01 / demo_02, the paired task's demo_00, or none) and the checkpoint step.", ""]

    md += ["## 10. Files", ""]
    for m in MODELS:
        md += [f"- {m}: checkpoints `outputs/checkpoints/{m}/s42/{{10000,19999}}`; results `outputs/eval/{m}/s42/"
               f"{{held,train,mid_10000}}/<cond>/<suite>/task_XX.json` (videos next to them), probe "
               f"`outputs/eval/{m}/s42/probe.json`, checks `outputs/eval/{m}/s42/check_{{held,train}}.json`; training log "
               f"`logs/D/train_{m}_s42.log`; evaluation logs `logs/D/eval_{m}/` and `logs/D/after_train_{m}.log`."]
    md += ["- smoke runs (D-M3): `outputs/checkpoints/<model>/smoke/299`, `outputs/eval/<model>/smoke/`, `logs/D/smoke_<model>.log`.",
           "- this summary: `outputs/report/summary_D.md`, numbers `outputs/report/summary_D.json`, curves "
           "`outputs/report/train_curves_D.png`; scripts `logs/D/scripts/`.", ""]

    (REP / "summary_D.md").write_text("\n".join(md) + "\n")

    def strip(x):
        if isinstance(x, dict):
            return {(k if isinstance(k, str) else "|".join(map(str, k)) if isinstance(k, tuple) else str(k)): strip(v)
                    for k, v in x.items() if k not in ("trials", "per_tensor", "per_query_mae", "per_query_change")}
        if isinstance(x, (list, tuple)):
            return [strip(v) for v in x]
        return x

    (REP / "summary_D.json").write_text(json.dumps(strip(data), indent=1, default=str))
    print(f"wrote {REP / 'summary_D.md'}")


if __name__ == "__main__":
    main()

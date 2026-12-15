"""M5 report (GOAL.md 12 M5): outputs/report/REPORT.md, REPORT_inline.md (images inlined), numbers.json, checks.json.

  source env.sh && python scripts/report/make_report.py

Every number in the text comes from numbers.json (computed here from the result files); the interpretive notes that
need a human reading are in scripts/report/notes.md (included verbatim, written after the results were read).
"""
from __future__ import annotations

import base64
import collections
import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402
import load  # noqa: E402
import results as RS  # noqa: E402

PSR = "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval"
OUT = f"{PSR}/outputs/report"
FIG = f"{OUT}/figures"
PL = RS.PLAB
CLS = {"更高": "更高", "更低": "更低", "没有明显差别": "未测出明显差别", "不确定": "不确定", None: "不确定"}


def jl(p):
    return json.load(open(p))


def pct(v, nd=1):
    return "—" if v is None else f"{v:.{nd}f}%"


def frac(r):
    return "—" if not r or not r.get("n") else f"{r['k']}/{r['n']}（{r['pct']:.1f}%）"


def cmp_cell(c):
    if not c or "diff_pp" not in c:
        return "—"
    return (f"{c['diff_pp']:+.2f} [{c['ci_pp'][0]:+.1f}, {c['ci_pp'][1]:+.1f}]，p={c['p']:.3g}，"
            f"只K {c['only_a']} / 只对方 {c['only_b']}，{CLS.get(c.get('class'), c.get('class'))}")


def training_curves(fig_dir):
    import style  # noqa: F401
    import matplotlib.pyplot as plt

    out = {}
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for f in sorted(glob.glob(f"{PSR}/logs/train/psr_*_run.log") + glob.glob(f"{PSR}/logs/train/psr_*_s43.log")):
        name = os.path.basename(f)[:-4]
        v = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"Step (\d+): grad_norm=[^,]+, loss=([0-9.]+)", open(f, errors="replace").read())]
        if not v:
            continue
        s, l = np.array(v).T
        k = 10 if len(l) >= 10 else 1
        sm = np.convolve(l, np.ones(k) / k, mode="valid")
        ax.plot(s[k - 1:], sm, lw=0.9, label=name.replace("psr_", "").upper())
        out[name] = {"logged": len(v), "first": float(l[0]), "last_1000_mean": float(l[s >= s.max() - 1000].mean()),
                     "last_step": int(s.max())}
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (10-point moving average)")
    ax.legend(ncol=4, fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/loss.png", dpi=120)
    plt.close(fig)
    return out


def train_times():
    out = {}
    for f in sorted(glob.glob(f"{PSR}/logs/train/psr_*_run.log") + glob.glob(f"{PSR}/logs/train/psr_*_s43.log")):
        name = os.path.basename(f)[:-4]
        txt = open(f, errors="replace").read()
        st = re.findall(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) .* start training", txt, re.M)
        en = re.findall(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) training .* exited (\d+)", txt, re.M)
        sys.path.insert(0, f"{PSR}/scripts")
        from step_time import parse, window

        prog, _ = parse(f)
        w = window(prog, 1000, 19999)
        out[name] = {"start": st[0] if st else None, "end": en[-1][0] if en else None, "exit": en[-1][1] if en else None,
                     "s_per_step_1000_19999": None if w is None else round(w[0], 3), "starts": len(st)}
        if st and en:
            t0 = time.mktime(time.strptime(st[0], "%Y-%m-%d %H:%M:%S"))
            t1 = time.mktime(time.strptime(en[-1][0], "%Y-%m-%d %H:%M:%S"))
            out[name]["hours"] = round((t1 - t0) / 3600, 2)
    return out


def gpu_memory():
    f = f"{PSR}/logs/eval_gpu.csv"
    if not os.path.exists(f):
        return None
    used = collections.defaultdict(list)
    apps = []
    for line in open(f):
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5 and p[1] == "gpu":
            used[p[2]].append(float(p[3].split()[0]))
        elif len(p) >= 5 and p[1] == "app":
            apps.append(float(p[4].split()[0]))
    return {"gpu_used_max_mib": {g: max(v) for g, v in used.items()}, "gpu_used_median_mib": {g: float(np.median(v)) for g, v in used.items()},
            "process_mib_median": float(np.median(apps)) if apps else None, "process_mib_max": max(apps) if apps else None,
            "samples": sum(len(v) for v in used.values())}


def closed_loop_stage(rows):
    """Simulator-assisted stage records of the closed loop (Q7): grasp confirmation time, fallbacks, final stage."""
    out = {}
    for m in "BGRK":
        rr = [r for r in RS.main_rows(rows, m) if r.get("stage_events") is not None]
        if not rr:
            continue
        g = [next((e["t"] for e in r["stage_events"] if e["event"] == "grasp"), None) for r in rr]
        fb = [sum(e["event"] == "fallback" for e in r["stage_events"]) for r in rr]
        fail_final = collections.Counter(r["stage_final"] for r in rr if not r["success"])
        out[m] = {"trials": len(rr), "grasp_confirmed": sum(x is not None for x in g),
                  "grasp_frame_median": float(np.median([x for x in g if x is not None])) if any(x is not None for x in g) else None,
                  "trials_with_fallback": sum(x > 0 for x in fb), "fallbacks": int(sum(fb)),
                  "failure_final_stage": dict(fail_final),
                  "success_but_not_done": sum(r["success"] and r["stage_final"] != "DONE" for r in rr)}
    return out


def cell_checks(rows, val_rows, fp):
    """Every final trial was produced by the frozen code / layout_eval, every planned cell is complete (final cells in
    outputs/eval, val cells in outputs/val; the root is part of the key because the val and the spot checks share
    cell names)."""
    sys.path.insert(0, f"{PSR}/scripts")
    import cells as CL

    L = CL.lists()
    want = collections.Counter()
    for root, lst in (("eval", L["all"]), ("val", L["val"])):
        for c in lst:
            cell, p, s, t, i, n = c.split(":")
            want[(root, cell, p, s, int(t))] += int(n)
    have = collections.Counter([("eval", r["cell"], r["perturb"], r["suite"], r["task_id"]) for r in rows if r.get("step") is None] +
                               [("val", r["cell"], r["perturb"], r["suite"], r["task_id"]) for r in val_rows])
    rows = list(rows) + list(val_rows)
    missing = {f"{k}": v - have.get(k, 0) for k, v in want.items() if have.get(k, 0) < v}
    versions = collections.Counter(r["code_version"] for r in rows if r.get("step") is None)
    lay = collections.Counter(r["layout_eval"] for r in rows if r.get("step") is None)
    return {"planned_trials": sum(want.values()), "found_trials": sum(have.values()), "missing": missing,
            "code_versions": dict(versions), "frozen_code": fp["code"]["code_describe"], "layout_eval": dict(lay),
            "extra_cells": sorted({f"{k}" for k in have if k not in want})}


def inline(md: str) -> str:
    def rep(m):
        p = os.path.join(OUT, m.group(2))
        if not os.path.exists(p):
            return m.group(0)
        b = base64.b64encode(open(p, "rb").read()).decode()
        return f"![{m.group(1)}](data:image/png;base64,{b})"

    return re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", rep, md)


def main():
    os.makedirs(FIG, exist_ok=True)
    import shutil

    # fixed M1 examples (first figure episode of the Object suite: TO1 = task 20, library position 0, and libero_10 task 0)
    shutil.copy(f"{PSR}/outputs/m1/figures/stage_libero_object_0807.png", f"{FIG}/stage_example.png")
    shutil.copy(f"{PSR}/outputs/m1/figures/boundary_libero_object_0807.png", f"{FIG}/boundary_example.png")
    shutil.copy(f"{PSR}/outputs/m1/figures/stage_libero_10_0000.png", f"{FIG}/stage_example_multi.png")
    fp = jl(f"{PSR}/outputs/frozen_plan.json")
    roots = sys.argv[1:] or [f"{PSR}/outputs/eval"]
    rows = [r for root in roots for r in load.load(root)]
    if os.environ.get("PSR_REPORT_TEST"):  # code-path test on the smoke cells only
        for r in rows:
            r["step"] = None
    val_rows = load.load(f"{PSR}/outputs/val")
    R = RS.compute(rows, FIG, val_rows)
    # fixed refresh example: K seed 42, L1, O1 original layout, init state 0 (videos exist for init 0 only)
    rq = [r for root in roots for r in load.load(root, with_queries=True)
          if r["cell"] == "psr_k_s42_L1" and r["perturb"] == "none" and r["task"] == "O1" and r["init_state"] == 0]
    R["refresh_example"] = RS.refresh_figure(rq, FIG)
    rq2 = [r for root in roots for r in load.load(root, with_queries=True)
           if r["cell"] == "psr_r_s42_L1" and r["perturb"] == "none" and r["task"] == "O1" and r["init_state"] == 0]
    R["refresh_example_R"] = RS.refresh_figure(rq2, FIG, "refresh_r.png")
    N = {"results": R, "frozen_plan": {k: fp[k] for k in ("frozen_utc", "measured_s_per_step_200", "estimates", "train", "eval", "code")},
         "training_curves": training_curves(FIG), "training_times": train_times(), "gpu_memory": gpu_memory(),
         "closed_loop_stage": closed_loop_stage(rows), "cell_checks": cell_checks(rows, val_rows, fp),
         "m1": jl(f"{PSR}/outputs/m1/stage_checks.json"), "counts": jl(f"{PSR}/data/counts.json")["splits"],
         "framemap": {k: v for k, v in jl(f"{PSR}/data/framemap_report.json").items() if k != "episodes"},
         "library": jl(f"{PSR}/data/library/entries.json")["meta"], "probe": jl(f"{PSR}/outputs/m2/probe_stats.json"),
         "policy_retrieval": jl(f"{PSR}/data/retrieval/policy_retrieval.json"), "param_diff": jl(f"{PSR}/outputs/m1/param_diff.json"),
         "training_check": jl(f"{PSR}/outputs/m3/training_check.json") if os.path.exists(f"{PSR}/outputs/m3/training_check.json") else None,
         "service_check": jl(f"{PSR}/outputs/m3/service_check.json"), "rd_single_vs_batch": jl(f"{PSR}/outputs/m3/rd_single_vs_batch.json"),
         "rd_check": jl(f"{PSR}/outputs/m2/rd_check.json"), "method": jl(f"{OUT}/figs_method.json"),
         "host": {k: jl(f"{PSR}/outputs/m0/host.json")[k] for k in ("hostname", "num_gpus", "cuda_driver", "versions_jax_env", "versions_rd_env")},
         "render": {g: (v.get("top_sum"), v.get("wrist_sum")) for g, v in jl(f"{PSR}/outputs/m0/render_check_1.json")["gpus"].items()}}
    json.dump(N, open(f"{OUT}/numbers.json", "w"), indent=1, default=str)
    from report_md import write

    md = write(N)
    open(f"{OUT}/REPORT.md", "w").write(md)
    open(f"{OUT}/REPORT_inline.md", "w").write(inline(md))
    # checks: linked figures exist, inline has no file links left, cells complete
    links = re.findall(r"\]\((figures/[^)]+)\)", md)
    chk = {"figure_links": len(links), "missing_figures": [l for l in links if not os.path.exists(f"{OUT}/{l}")],
           "inline_file_links_left": len(re.findall(r"\]\(figures/", open(f"{OUT}/REPORT_inline.md").read())),
           "cells": N["cell_checks"], "time_utc": time.strftime("%F %T", time.gmtime()),
           "numbers_sha256": hashlib.sha256(open(f"{OUT}/numbers.json", "rb").read()).hexdigest()}
    json.dump(chk, open(f"{OUT}/checks.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in chk.items() if k != "cells"}, indent=1), "\nmissing trials:", len(chk["cells"]["missing"]))


if __name__ == "__main__":
    main()

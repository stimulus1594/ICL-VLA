"""Visual atlas of the LIBERO subtask labels (embodied_icl/outputs/subtasks/libero_raw), built on the CPU.

  cd /high_perf_store3/users/fuhu/zero-wam/reports/libero_subtasks_viz_20261205
  mkdir -p tmp && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \
      /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make.py && rm -rf tmp

Reads the 130 label files, the raw LIBERO HDF5 files and the official task order (all read only).
Writes figures/, numbers.json, per_task.csv, REPORT.md and REPORT_inline.md in this directory only.
Set ONLY=fig1,fig3a,... to rebuild a subset of the figures (the report text is still written).
"""

from __future__ import annotations

import base64
import csv
import datetime as dt
import json
import os
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402
import data as D  # noqa: E402
import figs_data as FD  # noqa: E402
import figs_frames as FF  # noqa: E402
from report_text import report  # noqa: E402

HZ = C.HZ


def pick(recs, suite, idx):
    return next(r for r in recs if r["suite"] == suite and r["idx"] == idx)


def selections(recs):
    """Fixed selection rules, written down before looking at the frames."""
    anat = pick(recs, "libero_10", 0)  # first LIBERO-10 task in official order (4 subtasks)
    s1, s2, o1, o2 = pick(recs, "libero_spatial", 3), pick(recs, "libero_spatial", 8), pick(recs, "libero_object", 7), \
        pick(recs, "libero_object", 5)
    art = next(r for r in recs if r["suite"] == "libero_10"
               and any(C.family(n, r["sources"].get(n)) == "articulation" for n in r["mode"]))  # first LIBERO-10 task with a switch/door step
    return {"anatomy": (anat, "demo_0"), "heldout": [s1, s2, o1, o2], "heldout_demos": [f"demo_{i}" for i in range(8)],
            "paths": [s1, o1, anat, art]}


def task_numbers(r):
    md = r["durs"] / HZ
    return {
        "suite": r["suite"], "idx": r["idx"], "task": r["task"], "language": r["language"], "role": r["role"],
        "n_subtasks": len(r["mode"]), "mode": list(r["mode"]), "mode_zh": [C.subtask_zh(n) for n in r["mode"]],
        "consistent": f"{r['n_mode']}/{r['n']}", "tie": r["tie"], "variants": r["n_variants"],
        "mean_seconds": [round(float(x), 2) for x in md.mean(0)],
        "end_seconds_p10_p90": [[round(float(np.percentile(r["ends"][:, k] / HZ, 10)), 2),
                                 round(float(np.percentile(r["ends"][:, k] / HZ, 90)), 2)] for k in range(len(r["mode"]))],
        "end_fraction_median": [round(float(np.median(r["ends"][:, k] / r["T_mode"])), 3) for k in range(len(r["mode"]))],
        "tail_seconds_mean": round(float(r["tail"].mean() / HZ), 2),
        "T_seconds_median": round(float(np.median(r["T_all"]) / HZ), 2),
        "T_seconds_min_max": [round(float(r["T_all"].min() / HZ), 2), round(float(r["T_all"].max() / HZ), 2)],
        "demo_0_follows_mode": r["demos"][0]["seq"] == r["mode"],
    }


def inline_md(md: str, here: pathlib.Path) -> str:
    refs = {}

    def ref(mm):
        key = mm.group(2).rsplit("/", 1)[-1].rsplit(".", 1)[0]
        refs[key] = mm.group(2)
        return f"![{mm.group(1)}][{key}]"

    body = re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.(?:png|jpg))\)", ref, md)
    mime = {"png": "image/png", "jpg": "image/jpeg"}
    defs = [f"[{k}]: data:{mime[v.rsplit('.', 1)[1]]};base64,{base64.b64encode((here / v).read_bytes()).decode()}"
            for k, v in refs.items()]
    return body.rstrip() + "\n\n" + "\n\n".join(defs) + "\n"


def main():
    C.setup_mpl()
    only = set(filter(None, os.environ.get("ONLY", "").split(",")))
    want = lambda k: not only or k in only  # noqa: E731
    recs = D.load()
    sel = selections(recs)
    st = FD.stats(recs)
    l90 = FD.l90_order(recs)
    figs = {
        "fig1": lambda: FF.fig_anatomy(*sel["anatomy"], "fig1_one_demo.jpg"),
        "fig2a": lambda: FD.fig_atlas_main(recs, "fig2a_atlas_4suites.png"),
        "fig2b": lambda: FD.fig_atlas_l90(recs, "fig2b_atlas_libero90.png"),
        "fig3a": lambda: FD.fig_gantt_suites(recs, ["libero_spatial", "libero_object"], "fig3a_gantt_spatial_object.png"),
        "fig3b": lambda: FD.fig_gantt_suites(recs, ["libero_goal", "libero_10"], "fig3b_gantt_goal_10.png"),
        "fig4": lambda: FD.fig_wall_l90(recs, "fig4_gantt_libero90.png"),
        "fig5a": lambda: FF.fig_keyframes([[r for r in recs if r["suite"] == "libero_spatial"],
                                           [r for r in recs if r["suite"] == "libero_object"]], "fig5a_keyframes_spatial_object.jpg"),
        "fig5b": lambda: FF.fig_keyframes([[r for r in recs if r["suite"] == "libero_goal"],
                                           [r for r in recs if r["suite"] == "libero_10"]], "fig5b_keyframes_goal_10.jpg"),
        "fig5c": lambda: FF.fig_keyframes([l90[0:15], l90[15:30]], "fig5c_keyframes_libero90_1.jpg", dpi=105),
        "fig5d": lambda: FF.fig_keyframes([l90[30:45], l90[45:60]], "fig5d_keyframes_libero90_2.jpg", dpi=105),
        "fig5e": lambda: FF.fig_keyframes([l90[60:75], l90[75:90]], "fig5e_keyframes_libero90_3.jpg", dpi=105),
        "fig6": lambda: FF.fig_boundaries_across_demos(sel["heldout"], "fig6_heldout_boundaries.jpg", sel["heldout_demos"]),
        "fig7": lambda: FF.fig_paths(sel["paths"], "fig7_paths.png"),
        "fig8": lambda: FD.fig_stats(recs, st, "fig8_stats.png"),
        "fig9": lambda: FD.fig_names(recs, st, "fig9_names.png"),
    }
    for k, f in figs.items():
        if want(k):
            print("building", k, flush=True)
            f()
    per_task = [task_numbers(r) for r in recs]
    nums = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "sources": {"labels": str(C.LABELS), "raw_hdf5": str(C.RAW), "task_order": str(C.TASK_MAP),
                    "roles": "pi0_check/GOAL.md lines 78 and 85"},
        "step_convention": "label step e = recorded state e; the frame showing it is obs[e-1] (obs[t] is recorded after action t)",
        "selections": {"anatomy": [sel["anatomy"][0]["suite"], sel["anatomy"][0]["idx"], sel["anatomy"][1]],
                       "heldout": [[r["suite"], r["idx"], r["role"]] for r in sel["heldout"]],
                       "heldout_demos": sel["heldout_demos"],
                       "paths": [[r["suite"], r["idx"]] for r in sel["paths"]], "keyframes": "demo_0 of every task"},
        "stats": {k: v for k, v in st.items() if not k.startswith("_")},
        "tasks": per_task,
    }
    here = C.HERE
    (here / "numbers.json").write_text(json.dumps(nums, ensure_ascii=False, indent=1))
    with open(here / "per_task.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "idx", "task", "language", "role", "n_subtasks", "consistent", "mode_zh", "mode",
                    "mean_seconds", "T_seconds_median"])
        for t in per_task:
            w.writerow([t["suite"], t["idx"], t["task"], t["language"], t["role"] or "", t["n_subtasks"], t["consistent"],
                        " → ".join(t["mode_zh"]), " → ".join(t["mode"]), " / ".join(f"{x:.2f}" for x in t["mean_seconds"]),
                        t["T_seconds_median"]])
    md = report(recs, st, sel, nums)
    (here / "REPORT.md").write_text(md)
    (here / "REPORT_inline.md").write_text(inline_md(md, here))
    print("done", (here / "REPORT_inline.md").stat().st_size)


if __name__ == "__main__":
    main()

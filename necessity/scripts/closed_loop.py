"""M3: recount c1 and c3 of every model on the held-out tasks from the closed-loop result files (GOAL.md section 1)
-> outputs/report/closed_loop.json and closed_loop.md.

For each result directory and held-out task (S1 libero_spatial 3, S2 libero_spatial 8, O1 libero_object 7,
O2 libero_object 5) the successes are counted from the per-trial records of <dir>/<suite>/task_<NN>.json, and the
file is checked: 50 trials with init states 0..49, seed 7, the run's config and final checkpoint, and the demo mode /
instruction setting the condition stands for. The counts are compared with GOAL.md's table and with the table.md of
the video result directories.

  python necessity/scripts/closed_loop.py     (no jax; PYTHONPATH must contain necessity/lib)
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import socket
import time

from nec.registry import HELD, NE, RUNS, VID_ROOT

# GOAL.md section 1 (to compare with, not used for the numbers)
GOAL_TABLE = {"cf_a_s42": (34, 0), "cf_b_s42": (31, 27), "cf_a2_s42": (138, 0), "cf_a2_demo_siglip_s42": (145, 0),
              "cf_a2_full_s42": (91, None), "vid_a_s42": (2, 9), "vid_a_s43": (5, 9), "vid_a_ds_s42": (16, 5),
              "vid_a_robot_s42": (83, 2), "vid_b_s42": (22, 26), "vid_b_s43": (42, 39), "vid_b_ds_s42": (9, 36),
              "vid_b_robot_s42": (5, 4)}


def expected(r, which: str) -> dict:
    """Fields of the result files' args for condition c1 / c3 of run r."""
    if r.family == "CF":
        if r.config == "cf_a2":  # demo_swap: every demo part from the task's or the paired task's demonstration
            part = "task" if which == "c1" else "mismatch"
            return {"demo": "task", "no_prompt": 0, "demo_images": part, "demo_state": part, "demo_actions": part}
        return {"demo": "task" if which == "c1" else "mismatch", "no_prompt": 0}
    if r.kind == "human":
        return {"demo": "human" if which == "c1" else "human_mismatch", "no_prompt": 1, "demo_index": 0}
    return {"demo": "robot_video" if which == "c1" else "robot_video_mismatch", "no_prompt": 1}


def count_dir(r, d: str, which: str) -> dict:
    out = {"dir": d, "tasks": {}, "problems": []}
    exp = expected(r, which)
    for name, (suite, tid) in HELD.items():
        f = pathlib.Path(d, suite, f"task_{tid:02d}.json")
        res = json.loads(f.read_text())
        a = res["args"]
        trials = res["trials"]
        succ = sum(bool(t["success"]) for t in trials)
        rec = {"file": str(f), "success": succ, "trials": len(trials), "num_success_field": res["num_success"],
               "checkpoint": a["checkpoint"], "demo": res.get("demo"), "render": res.get("render"),
               "entry": (res.get("argv") or [None])[0], "host": res.get("host")}
        prob = []
        if len(trials) != 50 or sorted(t["init_state"] for t in trials) != list(range(50)):
            prob.append("not 50 trials with init states 0..49")
        if succ != res["num_success"]:
            prob.append("num_success field differs from the trial records")
        ck = a["checkpoint"]
        if not ck.startswith("/"):  # machine B ran from video_icl/code with relative paths (see argv)
            ck = os.path.normpath(os.path.join(VID_ROOT, "code", ck))
            rec["checkpoint_resolved"] = ck
        if a["seed"] != 7 or a["config"] != r.config or ck != f"{r.ckpt_dir}/{r.steps[-1]}":
            prob.append(f"seed/config/checkpoint {a['seed']} {a['config']} {a['checkpoint']}")
        for k, v in exp.items():
            if a.get(k) != v:
                prob.append(f"args.{k} = {a.get(k)!r}, expected {v!r}")
        rec["problems"] = prob
        out["problems"] += [f"{name}: {p}" for p in prob]
        out["tasks"][name] = rec
    out["total"] = sum(t["success"] for t in out["tasks"].values())
    out["n"] = sum(t["trials"] for t in out["tasks"].values())
    return out


def table_md_total(d: str) -> int | None:
    """Total successes of the condition's row in the video result tables: <seed>/held/table.md (machines A, C),
    <seed>/held_table.md (B) or <seed>/table_held.md (D)."""
    held = pathlib.Path(d).parent
    cands = [held / "table.md", held.parent / "held_table.md", held.parent / "table_held.md"]
    p = next((c for c in cands if c.exists()), None)
    if p is None:
        return None
    cond = pathlib.Path(d).name
    for line in p.read_text().splitlines():
        if line.startswith(f"| {cond} |"):
            m = re.search(r"\| (\d+)/200 =", line)
            return int(m.group(1)) if m else None
    return None


APPENDIX = "/high_perf_store3/users/fuhu/zero-wam/paper_icml2027/sections/appendix.tex"
APPENDIX_ROWS = {"vid_a_s42": (r"\vr{} s42", "human"), "vid_a_s43": (r"\vr{} s43", "human"), "vid_a_ds_s42": (r"\vr{}+DS", "human"),
                 "vid_a_robot_s42": (r"\vr{}", "robot"), "vid_b_s42": (r"\vp{} s42", "human"),
                 "vid_b_s43": (r"\vp{} s43", "human"), "vid_b_ds_s42": (r"\vp{}+DS", "human"), "vid_b_robot_s42": (r"\vp{}", "robot")}


def appendix_tab_video() -> dict:
    """run -> (V, P) of the paper's tab:video (held-out, no instruction: matching video, paired task's video)."""
    tex = pathlib.Path(APPENDIX).read_text()
    body = tex[tex.index("\\label{tab:video}"):]
    body = body[: body.index("\\end{tabular}")]
    out = {}
    for key, (name, video) in APPENDIX_ROWS.items():
        for line in body.splitlines():
            cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
            if len(cells) == 8 and cells[0] == name and cells[1] == video:
                num = [int(re.sub(r"[^0-9]", "", c)) for c in cells[2:]]
                out[key] = {"V+I": num[0], "V": num[1], "P": num[2], "none": num[3], "train_V": num[4], "train_none": num[5]}
    return out


def main() -> None:
    tab = appendix_tab_video()
    out = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "doc": __doc__, "runs": {}}
    lines = ["| run | paper | c1 | c3 | c1 - c3 | per task c1 (S1 S2 O1 O2) | per task c3 | GOAL.md | table.md | source / note |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, r in RUNS.items():
        if not r.c1:
            continue
        rec = {"paper": r.paper, "config": r.config, "seed": r.seed, "note": r.c_note}
        rec["c1"] = count_dir(r, r.c1[0], "c1")
        rec["c3"] = count_dir(r, r.c3[0], "c3") if r.c3 else None
        c1, c3 = rec["c1"]["total"], (rec["c3"]["total"] if rec["c3"] else None)
        rec["c1_total"], rec["c3_total"] = c1, c3
        rec["c1_minus_c3"] = None if c3 is None else c1 - c3
        rec["goal_table"] = GOAL_TABLE.get(key)
        rec["matches_goal_table"] = GOAL_TABLE.get(key) == (c1, c3)
        rec["table_md"] = (table_md_total(r.c1[0]), table_md_total(r.c3[0]) if r.c3 else None) if r.family == "V" else None
        rec["appendix_tab_video"] = tab.get(key)
        if key in tab:
            rec["matches_appendix"] = (tab[key]["V"], tab[key]["P"]) == (c1, c3)
        rec["problems"] = rec["c1"]["problems"] + (rec["c3"]["problems"] if rec["c3"] else [])
        out["runs"][key] = rec
        pt = lambda c: " ".join(str(c["tasks"][n]["success"]) for n in HELD) if c else "-"  # noqa: E731
        lines.append(f"| {key} | {r.paper} | {c1} | {'-' if c3 is None else c3} | "
                     f"{'-' if c3 is None else c1 - c3} | {pt(rec['c1'])} | {pt(rec['c3'])} | "
                     f"{'/'.join('-' if x is None else str(x) for x in GOAL_TABLE[key])} | "
                     f"{'/'.join('-' if x is None else str(x) for x in rec['table_md']) if rec['table_md'] else '-'} | "
                     f"{r.c1[0].split('zero-wam/')[1]}{' + ' + r.c3[0].split('zero-wam/')[1].split('/')[-1] if r.c3 else ''}; {r.c_note} |")
        print(f"{key}: c1 {c1} c3 {c3} goal {GOAL_TABLE[key]} table.md {rec['table_md']} appendix "
              f"{(tab[key]['V'], tab[key]['P']) if key in tab else '-'} problems {rec['problems']}")
    pathlib.Path(NE, "outputs/report/closed_loop.json").write_text(json.dumps(out, indent=1))
    pathlib.Path(NE, "outputs/report/closed_loop.md").write_text(
        "Held-out tasks, successes out of 200 (4 tasks x 50), recounted from the per-trial records "
        "(scripts/closed_loop.py, outputs/report/closed_loop.json)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

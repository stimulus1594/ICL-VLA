"""M0: every data source can be read and the counts match GOAL.md (130 x 50 hdf5 demos with subtask labels,
4 x 300 gxllll failures, 9,000 minhao continuations + 1,500 histories). Writes outputs/eval/m0_check.json."""

from __future__ import annotations

import collections
import json
import os
import sys
import time

import numpy as np

from crit import data as D


def main() -> None:
    t0 = time.time()
    out: dict = {"hdf5": {}, "subtasks": {}, "gxllll": {}, "minhao": {}}

    # hdf5 + subtask labels
    n_files, n_demos, n_frames, n_lab, len_mismatch = 0, 0, 0, 0, []
    per_suite = collections.Counter()
    for suite, task in D.hdf5_tasks():
        n_files += 1
        lens = D.hdf5_demo_lengths(suite, task)
        n_demos += len(lens)
        per_suite[suite] += len(lens)
        n_frames += sum(lens.values())
        lab = D.subtask_labels(suite, task)["demos"]
        n_lab += len(lab)
        for k, T in lens.items():
            if lab[f"demo_{k}"]["T"] != T:
                len_mismatch.append((suite, task, k, T, lab[f"demo_{k}"]["T"]))
    d = D.read_hdf5_demo("libero_spatial", D.task_map()["libero_spatial"][0], 0)
    out["hdf5"] = {"files": n_files, "demos": n_demos, "frames": n_frames, "per_suite": dict(per_suite),
                   "sample_shapes": {k: list(v.shape) for k, v in d.items()}}
    out["subtasks"] = {"demos": n_lab, "T_mismatch_vs_hdf5": len_mismatch[:20], "n_T_mismatch": len(len_mismatch)}

    # gxllll
    for suite in D.GX_SUITES:
        eps = D.gx_episodes(suite)
        tasks = collections.Counter(e["task"] for e in eps)
        g = D.read_gx_episode(suite, eps[0]["episode_index"])
        out["gxllll"][suite] = {"episodes": len(eps), "frames": sum(e["length"] for e in eps), "tasks": len(tasks),
                                "per_task": dict(tasks),
                                "sample_shapes": {k: list(v.shape) for k, v in g.items()}}
    out["gxllll"]["total_episodes"] = sum(out["gxllll"][s]["episodes"] for s in D.GX_SUITES)
    held = {name: sum(1 for e in D.gx_episodes(suite) if e["task"] == D.task_map()[suite][i])
            for name, (suite, i) in D.HELDOUT_IDX.items()}
    out["gxllll"]["heldout_task_failures"] = held

    # minhao
    n_cont, n_hist, n_res, bad, succ = 0, 0, 0, [], collections.Counter()
    for task in D.mh_tasks():
        for k in range(D.N_DEMOS):
            ddir = D.mh_demo_dir(task, k)
            r = D.mh_result(task, k)
            n_res += 1
            for t, rungs in r["branches"].items():
                if os.path.exists(f"{ddir}/history_{t}.npz"):
                    n_hist += 1
                else:
                    bad.append(f"{ddir}/history_{t}.npz")
                for rung in D.MH_RUNGS:
                    if os.path.exists(f"{ddir}/branch_{t}_{rung}.npz") and rungs[rung]["ok"]:
                        n_cont += 1
                        succ[(rung, rungs[rung]["success_any"])] += 1
                    else:
                        bad.append(f"{ddir}/branch_{t}_{rung}.npz")
    task0 = D.mh_tasks()[0]
    r0 = D.mh_result(task0, 0)
    t0b = int(r0["branch_indices"][0])
    h = D.read_mh_history(task0, 0, t0b)
    b = D.read_mh_branch(task0, 0, t0b, "anchor")
    out["minhao"] = {"tasks": len(D.mh_tasks()), "results": n_res, "continuations": n_cont, "histories": n_hist,
                     "missing_or_not_ok": bad[:20], "n_missing_or_not_ok": len(bad),
                     "success_any_by_rung": {f"{k[0]}:{k[1]}": v for k, v in sorted(succ.items())},
                     "sample_shapes": {**{f"history_{k}": list(v.shape) for k, v in h.items()},
                                       **{f"branch_{k}": list(v.shape) for k, v in b.items()}}}
    out["checks"] = {
        "hdf5_6500": n_demos == 6500 and n_files == 130,
        "subtasks_6500_T_match": n_lab == 6500 and not len_mismatch,
        "gxllll_1200": out["gxllll"]["total_episodes"] == 1200,
        "minhao_9000_1500": n_cont == 9000 and n_hist == 1500,
        "heldout_gx_ge_10": all(v >= 10 for v in held.values()),
    }
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(f"{D.CR}/outputs/eval", exist_ok=True)
    with open(f"{D.CR}/outputs/eval/m0_check.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["checks"]), json.dumps({k: out[k] for k in ("seconds",)}))
    print(json.dumps(out, indent=1)[:6000])
    sys.exit(0 if all(out["checks"].values()) else 1)


if __name__ == "__main__":
    main()

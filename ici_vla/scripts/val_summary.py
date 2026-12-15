"""Closed-loop val summary and the confidence threshold (GOAL.md 3.1, 4.3, 8 M3).

  python3 scripts/val_summary.py --models r3,r1,r2 --out outputs/m3/val_summary.json

Per model: successes over the 40 val trials (8 training tasks x init states 40-44), per task, and for R2 / R3 the
confidences of all queries. Threshold rule (GOAL.md 4.3, decided before M4): with the paper's 0.65 in force on the
val run, if 10%-90% of the queries are below 0.65 the threshold stays 0.65, otherwise it becomes the median of the
val confidences. The rule is applied to each ICL model on its own val run (R2, R3).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics

IV = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ici_vla")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="r3,r1,r2")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = {}
    for m in a.models.split(","):
        lib, pl = ("none", "none") if m == "r1" else ("train", "vlm")
        root = IV / "outputs" / "val" / m / lib / pl
        files = sorted(f for f in root.glob("*/task_*.json") if not f.name.endswith(".layout.json"))
        tasks, confs, n, s = {}, [], 0, 0
        repaired = queries = 0
        for f in files:
            r = json.load(open(f))
            tasks[f"{r['suite']}/{r['task_id']}"] = {"success": r["num_success"], "trials": r["num_trials"],
                                                     "init_states": [t["init_state"] for t in r["trials"]]}
            n += r["num_trials"]
            s += r["num_success"]
            for t in r["trials"]:
                for q in t["retrieval"] or []:
                    queries += 1
                    repaired += bool(q.get("repaired"))
                    if q.get("confidence") is not None and m != "r1":
                        confs.append(q["confidence"])
        out = {"files": len(files), "trials": n, "success": s, "rate": s / n if n else None, "tasks": tasks,
               "queries": queries, "repaired_queries": repaired}
        if m != "r1" and confs:
            below = sum(c < 0.65 for c in confs) / len(confs)
            thr = 0.65 if 0.10 <= below <= 0.90 else statistics.median(confs)
            out.update(n_confidences=len(confs), frac_below_0_65=below, median_confidence=statistics.median(confs),
                       threshold=thr, threshold_rule="0.65 if 10%-90% of the val queries are below 0.65, else the "
                                                     "median of the val confidences")
        res[m] = out
        print(m, {k: v for k, v in out.items() if k != "tasks"})
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

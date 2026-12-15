"""Side-by-side success table for the execution record (GOAL_offload.md 6, role B): cappro_l36_nocap 29999 (held h1,
h2, h3; train h1) next to B0's colour-fixed p1, cappro_l36 29999 (held h1-h6, train h1) and pi05lora_l36 29999 (p1),
counted from the result files $CP/outputs/eval/<config>/<step>/<held|train>/<cond>/<suite>/task_XX.json with the
task sets and the Wilson interval of contextflow.vid_eval. Rows whose files are not all there yet are marked.
Read-only.

  source $OF/env.sh; cd $OF/code; python $OF/eval_table.py
"""

from __future__ import annotations

import json
import os
import pathlib

from contextflow.vid_eval import result_path, task_set, wilson

CP = pathlib.Path(os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro"))
ROWS = {  # task set -> [(label, config, step, cond)]
    "held": [("B0 (colour fix)", "b0", 29999, "p1"), ("pi05lora_l36", "pi05lora_l36", 29999, "p1")]
    + [("cappro_l36", "cappro_l36", 29999, f"h{i}") for i in range(1, 7)]
    + [("**cappro_l36_nocap**", "cappro_l36_nocap", 29999, f"h{i}") for i in (1, 2, 3)],
    "train": [("B0 (colour fix)", "b0", 29999, "p1"), ("pi05lora_l36", "pi05lora_l36", 29999, "p1"),
              ("cappro_l36", "cappro_l36", 29999, "h1"), ("**cappro_l36_nocap**", "cappro_l36_nocap", 29999, "h1")],
}


def main() -> None:
    for ts, rows in ROWS.items():
        names = list(task_set(ts))
        print(f"\n{ts} tasks ({', '.join(f'{n} = {s} {t}' for n, (s, t) in task_set(ts).items())})\n")
        print("| model | cond | " + " | ".join(names) + " | total |")
        print("| --- | --- |" + " --- |" * (len(names) + 1))
        for label, config, step, cond in rows:
            root = CP / "outputs" / "eval" / config / str(step) / ts
            cells, k_all, n_all, missing = [], 0, 0, 0
            for suite, tid in task_set(ts).values():
                p = result_path(root, cond, suite, tid)
                if p.exists():
                    r = json.loads(p.read_text())
                    cells.append(f"{r['num_success']}/{r['num_trials']}")
                    k_all, n_all = k_all + r["num_success"], n_all + r["num_trials"]
                else:
                    cells.append("-")
                    missing += 1
            if missing == len(cells):
                continue  # not evaluated (yet)
            lo, hi = wilson(k_all, n_all)
            tot = f"{k_all}/{n_all} = {100 * k_all / n_all:.1f}% [{lo * 100:.1f}-{hi * 100:.1f}%]"
            if missing:
                tot += f" ({missing} task(s) missing)"
            print(f"| {label} | {cond} | " + " | ".join(cells) + f" | {tot} |")


if __name__ == "__main__":
    main()

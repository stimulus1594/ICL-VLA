"""Result tables and statistics (task book 6.4, M6/M7) from the evaluation files under outputs/eval:

  b0/<suite>/task_XX.json             B0, instruction only (held-out and training tasks)
  b1/<suite>/task_XX.json             B1, each held-out task by its own fine-tuned model
  <cf_a|cf_b>/<c1..c6>/<suite>/...    ContextFlow under the 6.3 conditions (training tasks under c1)

Every cell is successes/trials with a Wilson 95% interval. Paired comparisons use the two-sided exact McNemar test
on (task, init state) pairs, per task and pooled over the 4 held-out tasks (200 pairs). Missing results show as '-'.
Writes outputs/report/results.json and outputs/report/results.md.

  python -m contextflow.summarize
"""

from __future__ import annotations

import json
import math
import os
import pathlib

from libero_icl.summarize import mcnemar_exact

CF_ROOT = pathlib.Path(os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05"))
EVAL = CF_ROOT / "outputs" / "eval"
OUT_ROOT = pathlib.Path(os.environ.get("PB_ROOT", "/high_perf_store3/users/fuhu/zero-wam/pi0_check/B"))  # pi0_check: outputs here, CF_ROOT only read
REPORT = OUT_ROOT / "outputs" / "report"
HELD = ("S1", "S2", "O1", "O2")
TRAIN = ("TS1", "TS2", "TO1", "TO2")
CONDS = {"c1": "correct demo", "c2": "no demo (masked)", "c3": "mismatched demo", "c4": "demo only, no instruction",
         "c5": "full demo (no down-sampling)", "c6": "another demo of the task"}
MODELS = {"b0": "B0: pi0.5, instruction only", "b1": "B1: B0 + 100 steps on the demo",
          "cf_a/c1": "CF-A: ContextFlow-pi0.5, ctx expert random init", "cf_b/c1": "CF-B: ctx expert from pi05_base"}
# Project page main table, S1, S2, O1, O2 in %.
PAPER = {
    "OpenVLA-OFT": (94.0, 32.0, 0.0, 34.0),
    "pi0 (instruction only)": (52.0, 0.0, 46.0, 80.0),
    "pi0 FT (1 demo, 100 steps)": (94.0, 32.0, 80.0, 84.0),
    "ICRT": (54.0, 0.0, 4.0, 96.0),
    "ContextAR": (94.0, 12.0, 16.0, 92.0),
    "ContextFlow-Plain": (90.0, 20.0, 92.0, 54.0),
    "ContextFlow": (86.0, 42.0, 76.0, 90.0),
}
TESTS = [("cf_a/c1", "b0"), ("cf_b/c1", "b0"), ("cf_a/c1", "b1"), ("cf_b/c1", "b1"),
         ("cf_a/c1", "cf_a/c2"), ("cf_a/c1", "cf_a/c3"), ("cf_a/c1", "cf_a/c4"), ("cf_a/c1", "cf_a/c5"),
         ("cf_b/c1", "cf_b/c2"), ("cf_b/c1", "cf_b/c3"), ("cf_b/c1", "cf_b/c4"), ("cf_b/c1", "cf_b/c5"),
         ("cf_a/c1", "cf_b/c1"),
         # optional strict split (O2 leak check)
         ("b0", "b0_strict"), ("cf_b/c1", "cf_b_strict/c1"), ("cf_b_strict/c1", "b0_strict")]


def wilson(s: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _task(splits: dict, name: str) -> tuple[str, int]:
    d = splits["held_out"].get(name) or splits["train_eval_tasks"][name]
    return d["suite"], int(d["suite_task_id"])


def result(model: str, name: str, splits: dict) -> dict | None:
    suite, tid = _task(splits, name)
    f = EVAL / model / suite / f"task_{tid:02d}.json"
    return json.loads(f.read_text()) if f.exists() else None


def cell(r: dict | None) -> dict | None:
    if r is None:
        return None
    s, n = r["num_success"], r["num_trials"]
    lo, hi = wilson(s, n)
    return {"success": s, "trials": n, "rate": s / n, "wilson95": [lo, hi]}


def pooled(cells: list[dict | None]) -> dict | None:
    if any(c is None for c in cells):
        return None
    s, n = sum(c["success"] for c in cells), sum(c["trials"] for c in cells)
    lo, hi = wilson(s, n)
    return {"success": s, "trials": n, "rate": s / n, "wilson95": [lo, hi]}


def mcnemar(ra: list[dict | None], rb: list[dict | None]) -> dict | None:
    if any(r is None for r in ra + rb):
        return None
    n10 = n01 = n = 0
    for a, b in zip(ra, rb, strict=True):
        sa = {t["init_state"]: t["success"] for t in a["trials"]}
        sb = {t["init_state"]: t["success"] for t in b["trials"]}
        for i in sorted(set(sa) & set(sb)):
            n += 1
            n10 += sa[i] and not sb[i]
            n01 += sb[i] and not sa[i]
    return {"pairs": n, "only_a": n10, "only_b": n01, "p": mcnemar_exact(n10, n01)}


def _pct(c: dict | None) -> str:
    return "-" if c is None else f"{100 * c['rate']:.1f}"


def _frac(c: dict | None) -> str:
    return "-" if c is None else f"{c['success']}/{c['trials']} [{100 * c['wilson95'][0]:.0f}, {100 * c['wilson95'][1]:.0f}]"


def main():
    splits = json.loads((CF_ROOT / "data" / "splits.json").read_text())
    models = ["b0", "b1"] + [f"{m}/{c}" for m in ("cf_a", "cf_b") for c in CONDS] + ["b0_strict", "cf_b_strict/c1"]
    raw = {m: {t: result(m, t, splits) for t in HELD + TRAIN} for m in models}
    cells = {m: {t: cell(r) for t, r in v.items()} for m, v in raw.items()}
    for m in models:
        c = cells[m]
        c["Spatial"], c["Object"] = pooled([c["S1"], c["S2"]]), pooled([c["O1"], c["O2"]])
        c["held_out"], c["train"] = pooled([c[t] for t in HELD]), pooled([c[t] for t in TRAIN])
    tests = []
    for a, b in TESTS:
        row = {"a": a, "b": b, "per_task": {t: mcnemar([raw[a][t]], [raw[b][t]]) for t in HELD},
               "pooled": mcnemar([raw[a][t] for t in HELD], [raw[b][t] for t in HELD])}
        tests.append(row)

    md = ["# Results (generated by contextflow.summarize)", "",
          "## Main table (success %, 50 trials per task; Spatial/Object/Avg pool the tasks)", "",
          "| Model | S1 | S2 | Spatial | O1 | O2 | Object | Avg |", "|---|---|---|---|---|---|---|---|"]
    for m, label in MODELS.items():
        c = cells[m]
        md.append(f"| {label} | " + " | ".join(_pct(c[k]) for k in ("S1", "S2", "Spatial", "O1", "O2", "Object", "held_out")) + " |")
    for label, (s1, s2, o1, o2) in PAPER.items():
        md.append(f"| paper: {label} | {s1:.1f} | {s2:.1f} | {(s1 + s2) / 2:.1f} | {o1:.1f} | {o2:.1f} | {(o1 + o2) / 2:.1f} | "
                  f"{(s1 + s2 + o1 + o2) / 4:.1f} |")
    md += ["", "## Counts with Wilson 95% intervals (%)", "", "| Model | S1 | S2 | O1 | O2 | held-out (200) |", "|---|---|---|---|---|---|"]
    for m in models:
        c = cells[m]
        if all(c[t] is None for t in HELD):
            continue
        md.append(f"| {m} | " + " | ".join(_frac(c[k]) for k in (*HELD, "held_out")) + " |")
    md += ["", "## ContextFlow conditions (6.3), success %", ""]
    for m in ("cf_a", "cf_b"):
        md += [f"### {m}", "", "| Condition | S1 | S2 | O1 | O2 | Avg |", "|---|---|---|---|---|---|"]
        for cnd, label in CONDS.items():
            c = cells[f"{m}/{cnd}"]
            md.append(f"| {cnd} {label} | " + " | ".join(_pct(c[k]) for k in (*HELD, "held_out")) + " |")
        md.append("")
    md += ["## Training tasks (sanity check, gate >= 70%)", "", "| Model | TS1 | TS2 | TO1 | TO2 | mean |", "|---|---|---|---|---|---|"]
    for m in ("b0", "cf_a/c1", "cf_b/c1", "b0_strict", "cf_b_strict/c1"):
        c = cells[m]
        md.append(f"| {m} | " + " | ".join(_frac(c[k]) for k in (*TRAIN, "train")) + " |")
    md += ["", "## Paired tests (two-sided exact McNemar; only_a / only_b = pairs where only that side succeeds)", "",
           "| a vs b | S1 | S2 | O1 | O2 | pooled (200 pairs) |", "|---|---|---|---|---|---|"]

    def _t(x):
        return "-" if x is None else f"{x['only_a']}/{x['only_b']}, p={x['p']:.3g}"

    for row in tests:
        md.append(f"| {row['a']} vs {row['b']} | " + " | ".join(_t(row["per_task"][t]) for t in HELD) + f" | {_t(row['pooled'])} |")
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "results.json").write_text(json.dumps({"cells": cells, "tests": tests, "paper": PAPER}, indent=1))
    (REPORT / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""EMA experiment table (outputs/report/ema.md, ema.json) from the evaluation files under outputs/eval.

For each variant (cf_a, cf_b) three models under c1 (correct demo), 50 trials per task:
  <v>/c1           baseline run, no EMA (trained by the main pipeline)
  <v>_ema/c1       EMA run, EMA weights (decay 0.999)
  <v>_ema_raw/c1   EMA run, raw weights of the same run
Paired exact McNemar tests on (task, init state), pooled over the 4 held-out tasks and over the 4 training tasks.

  python -m contextflow.ema_report
"""

from __future__ import annotations

import json

from contextflow.summarize import HELD, REPORT, TRAIN, cell, mcnemar, pooled, result, _frac

LABEL = {"{v}/c1": "no EMA (baseline run)", "{v}_ema/c1": "EMA 0.999 weights", "{v}_ema_raw/c1": "raw weights of the EMA run"}


def main():
    splits = json.loads((REPORT.parent.parent / "data" / "splits.json").read_text())
    out, md = {}, ["# EMA experiment (ContextFlow-pi0.5, c1: correct demo, 50 trials per task, Wilson 95% in brackets)", ""]
    for v, name in (("cf_a", "CF-A"), ("cf_b", "CF-B")):
        models = {t.format(v=v): lab for t, lab in LABEL.items()}
        raw = {m: {t: result(m, t, splits) for t in HELD + TRAIN} for m in models}
        md += [f"## {name}", "", "| Model | S1 | S2 | O1 | O2 | held-out (200) | training tasks (200) |", "|---|---|---|---|---|---|---|"]
        cells = {}
        for m, lab in models.items():
            c = {t: cell(r) for t, r in raw[m].items()}
            c["held"], c["train"] = pooled([c[t] for t in HELD]), pooled([c[t] for t in TRAIN])
            cells[m] = c
            md.append(f"| {lab} | " + " | ".join(_frac(c[k]) for k in ("S1", "S2", "O1", "O2", "held", "train")) + " |")
        md += ["", "| a vs b | set | only a succeeds | only b succeeds | pairs | p (McNemar) |", "|---|---|---|---|---|---|"]
        tests = {}
        for a, b in ((f"{v}_ema/c1", f"{v}_ema_raw/c1"), (f"{v}_ema/c1", f"{v}/c1"), (f"{v}_ema_raw/c1", f"{v}/c1")):
            for sset, names in (("held-out", HELD), ("training", TRAIN)):
                r = mcnemar([raw[a][t] for t in names], [raw[b][t] for t in names])
                tests[f"{a} vs {b} {sset}"] = r
                md.append(f"| {a} vs {b} | {sset} | " + (" | ".join(str(r[k]) for k in ("only_a", "only_b", "pairs")) + f" | {r['p']:.3f} |" if r else "- | - | - | - |"))
        md.append("")
        out[v] = {"cells": cells, "tests": tests}
    (REPORT / "ema.md").write_text("\n".join(md) + "\n")
    (REPORT / "ema.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()

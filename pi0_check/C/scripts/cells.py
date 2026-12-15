"""Evaluation cells of pi0_check C (GOAL_C.md 3.5) as model:step:instruction:suite:id, for scripts/run_cells.sh; copied
from pi0_check/B/scripts/cells.py (f091566) with the cells of C.

  python scripts/cells.py recheck | b0_32 | m3      (prints the CELLS string; m3 = b0_32)
"""

from __future__ import annotations

import sys

HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
TRAIN = {"TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
FINAL, MID = 29999, (10000, 20000)


def cell(model, step, instr, key, table=None) -> str:
    suite, tid = (table or {**HELD, **TRAIN})[key]
    return f"{model}:{step}:{instr}:{suite}:{tid}"


def model_cells(model: str) -> list[str]:
    """GOAL_C.md 3.5 for B0-32: step 29999 true on the 4 held-out and the 4 training tasks, butter / empty on O1 O2;
    steps 10000 and 20000 true on the 4 held-out tasks (1000 trials)."""
    out = [cell(model, FINAL, "true", k) for k in HELD]
    out += [cell(model, FINAL, "true", k) for k in TRAIN]
    out += [cell(model, FINAL, i, k) for i in ("butter", "empty") for k in ("O1", "O2")]
    out += [cell(model, s, "true", k) for s in MID for k in HELD]
    return out


def lists() -> dict[str, list[str]]:
    return {
        "recheck": [cell("b0h_recheck", FINAL, "true", k) for k in ("S2", "O2")],  # M1 protocol re-check (100 trials)
        "b0_32": model_cells("b0_32"),
    }


if __name__ == "__main__":
    ls = lists()
    ls["m3"] = ls["b0_32"]
    print(" ".join(ls[sys.argv[1]]))

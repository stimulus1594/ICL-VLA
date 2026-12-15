"""Cells of the new rollouts (vlm_critic/GOAL.md 3.2) as model:step:instruction:suite:id, for scripts/run_cells.sh.

  python scripts/cells.py test | gate | train | all | smoke      (prints the CELLS string)

  test   the 48 held-out cells of pi0_check (GOAL.md 1.3): b32, b36, b0 at steps 10000, 20000, 29999 with the true
         instruction on S1 S2 O1 O2, and at step 29999 with butter / empty on O1 O2 (2,400 trials)
  train  b32, b36, b0 at steps 10000 and 29999 with the true instruction, and b32, b0 at step 29999 with the empty
         instruction, on the 36 training tasks of LIBERO-40 (288 cells, 14,400 trials); includes the 8 gate cells
  gate   the 8 gate cells of the reproduction check: b32, b36 at step 29999, true, libero_spatial 4, 6, libero_object 4, 9
  all    test, then gate, then the rest of train with the longest suites first (libero_10, goal, object, spatial)
"""

from __future__ import annotations

import sys

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
GATE = (("libero_spatial", 4), ("libero_spatial", 6), ("libero_object", 4), ("libero_object", 9))
LONG_FIRST = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def train_tasks() -> list[tuple[str, int]]:
    held = set(HELD.values())
    return [(s, i) for s in SUITES for i in range(10) if (s, i) not in held]


def c(model, step, instr, suite, tid) -> str:
    return f"{model}:{step}:{instr}:{suite}:{tid}"


def lists() -> dict[str, list[str]]:
    test = [c(m, s, "true", *HELD[k]) for m in ("b32", "b36", "b0") for s in (10000, 20000, 29999) for k in HELD]
    test += [c(m, 29999, i, *HELD[k]) for m in ("b32", "b36", "b0") for i in ("butter", "empty") for k in ("O1", "O2")]
    train = [c(m, s, "true", su, t) for m in ("b32", "b36", "b0") for s in (10000, 29999) for su, t in train_tasks()]
    train += [c(m, 29999, "empty", su, t) for m in ("b32", "b0") for su, t in train_tasks()]
    gate = [c(m, 29999, "true", su, t) for m in ("b32", "b36") for su, t in GATE]
    rest = [x for x in train if x not in gate]
    rest.sort(key=lambda x: LONG_FIRST.index(x.split(":")[3]))  # stable: model / step order kept within a suite
    return {"test": test, "train": train, "gate": gate, "all": test + gate + rest,
            "smoke": [c("b32", 29999, "true", "libero_object", 5), c("b36", 29999, "true", "libero_spatial", 8)]}


if __name__ == "__main__":
    ls = lists()
    assert len(ls["test"]) == 48 and len(ls["train"]) == 288 and len(set(ls["all"])) == 336 and len(ls["all"]) == 336
    print(" ".join(ls[sys.argv[1]]))

"""Cell lists of GOAL.md section 5.2 for scripts/run_cells.sh (model:perturb:suite:id ...).

  python scripts/cells.py g22 ci_l ci_gl        # 22 layout cells per model
  python scripts/cells.py r ci_l ci_gl          # R: held-out none / shift10 x time, state, vis (24 per model)
  python scripts/cells.py d cf_a2 ci_l          # D: held-out none x demo actions / images swapped (8 per model)
  python scripts/cells.py gate g1_cf_a2         # held-out none (4)
"""

import sys

HELD = ["libero_spatial:3", "libero_spatial:8", "libero_object:7", "libero_object:5"]  # S1 S2 O1 O2
TRAIN = ["libero_object:9", "libero_object:4"]  # TO1 TO2


def g22(m):
    out = [f"{m}:{p}:{t}" for p in ("none", "shift5", "shift10") for t in HELD]
    out += [f"{m}:swap:{t}" for t in HELD[2:]]
    out += [f"{m}:{p}:{t}" for t in TRAIN for p in ("none", "shift5", "shift10", "swap")]
    return out


def r(m):
    return [f"{m}_{a}:{p}:{t}" for a in ("time", "state", "vis") for p in ("none", "shift10") for t in HELD]


def d(m):
    return [f"{m}_{k}:none:{t}" for k in ("dact", "dimg") for t in HELD]


def gate(m):
    return [f"{m}:none:{t}" for t in HELD]


if __name__ == "__main__":
    kind, models = sys.argv[1], sys.argv[2:]
    f = {"g22": g22, "r": r, "d": d, "gate": gate}[kind]
    print(" ".join(c for m in models for c in f(m)))

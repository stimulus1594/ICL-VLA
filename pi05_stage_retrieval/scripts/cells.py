"""Cell lists of GOAL.md 8.3 and 9 for scripts/run_cells.sh ("cell:perturb:suite:id:init:n ...").

  python scripts/cells.py main | train | l0 | l10 | support | nofilter | nodemo | val | smoke | all  [--count]
Section 9.3's order (main + train first, then L0, L10, support_only, no filter, K without demonstration).
"""
import sys

HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
TRAIN = {"TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
VAL = [("libero_spatial", 6), ("libero_spatial", 4), ("libero_object", 9), ("libero_object", 4), ("libero_goal", 8),
       ("libero_goal", 9), ("libero_10", 4), ("libero_10", 6)]
MODELS = ("b", "g", "r", "k")
SEEDS = (42, 43)


def held(cell, perturbs=("none", "shift5", "shift10"), swap=True, n=50):
    out = [f"{cell}:{p}:{s}:{t}:0:{n}" for p in perturbs for (s, t) in HELD.values()]
    if swap:
        out += [f"{cell}:swap:{s}:{t}:0:{n}" for k, (s, t) in HELD.items() if k in ("O1", "O2")]
    return out


def lists():
    L = {}
    L["main"] = [c for seed in SEEDS for m in MODELS for c in held(f"psr_{m}_s{seed}_{'L0' if m == 'b' else 'L1'}")]
    L["train"] = [f"psr_{m}_s{seed}_train:none:{s}:{t}:0:50" for seed in SEEDS for m in MODELS for (s, t) in TRAIN.values()]
    L["l0"] = [c for m in "grk" for c in held(f"psr_{m}_s42_L0", ("none", "shift10"), swap=False)]
    L["l10"] = [c for m in "grk" for c in held(f"psr_{m}_s42_L10", ("none", "shift10"), swap=False)]
    L["support"] = [c for m in "rk" for c in held(f"psr_{m}_s42_supp", ("none", "shift10"), swap=False)]
    L["nofilter"] = held("psr_k_s42_L1_nofilter", ("none", "shift10"), swap=False)
    L["nodemo"] = held("psr_k_s42_L1_nodemo", ("none",), swap=False)
    L["val"] = [f"psr_{m}_s{seed}_train:none:{s}:{t}:40:5" for seed in SEEDS for m in MODELS for (s, t) in VAL]
    L["smoke"] = [f"psr_{m}_s42_train@199:none:{s}:{t}:0:2" for m in MODELS for (s, t) in (TRAIN["TS1"], TRAIN["TO1"])]
    L["all"] = L["main"] + L["train"] + L["l0"] + L["l10"] + L["support"] + L["nofilter"] + L["nodemo"]
    return L


def trials(cells):
    return sum(int(c.split(":")[5]) for c in cells)


if __name__ == "__main__":
    L = lists()
    if "--count" in sys.argv:
        for k, v in L.items():
            print(k, len(v), "cells", trials(v), "trials")
    else:
        print(" ".join(L[sys.argv[1]]))

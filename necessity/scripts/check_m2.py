"""M2 acceptance: every (run, checkpoint) loss file exists and is complete -> outputs/report/m2_files_check.json.

Per file: the expected keys (split x condition x instruction setting), shapes [n_split, 8], finite values everywhere
except the same-scene swap of the 24 tasks without a same-scene task (NaN exactly there), the query ids of
queries.json, tau identical to every other file (the noise keys are shared), the start-of-job checks bitwise equal,
and the checkpoint / code of the registry.

  python necessity/scripts/check_m2.py   (no jax; PYTHONPATH must contain necessity/lib)
"""

from __future__ import annotations

import json
import pathlib
import time

import numpy as np

from nec import queries as Q
from nec.registry import NE, RUNS


def main() -> None:
    qs = Q.load()
    qid = {s: np.array([q["qid"] for q in qs["queries"] if q["split"] == s]) for s in ("train", "held")}
    scene_rows = np.array(["swap_scene" in qs["groups"][q["group"]]["demos"] for q in qs["queries"] if q["split"] == "train"])
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "doc": __doc__, "files": {}, "problems": []}
    tau_ref = None
    for key, r in RUNS.items():
        instr = ("instr", "noinstr") if r.family == "V" else ("instr",)
        conds = {"train": Q.TRAIN_CONDS, "held": Q.HELD_CONDS} if r.kind else {"train": ("model",), "held": ("model",)}
        for step in r.steps:
            p = pathlib.Path(r.loss_file(step))
            name = p.name
            prob = []
            if not p.exists():
                out["problems"].append(f"{name}: missing")
                continue
            z = np.load(p)
            meta = json.loads(str(z["meta"]))
            expected = {f"{s}__{c}__{i}" for s in conds for c in conds[s] for i in instr}
            have = {k for k in z.files if "__" in k}
            if have != expected:
                prob.append(f"keys {sorted(have ^ expected)}")
            n_values = 0
            for k in sorted(expected & have):
                s, c, _ = k.split("__")
                v = z[k]
                if v.shape != (len(qid[s]), Q.NUM_NOISE):
                    prob.append(f"{k} shape {v.shape}")
                    continue
                nan_rows = np.isnan(v).any(1)
                want = ~scene_rows if (s == "train" and c == "swap_scene") else np.zeros(len(v), bool)
                if not np.array_equal(nan_rows, want) or (np.isnan(v).any(1) != np.isnan(v).all(1)).any():
                    prob.append(f"{k}: NaN rows {int(nan_rows.sum())}, expected {int(want.sum())}")
                n_values += int((~np.isnan(v)).sum())
            for s in ("train", "held"):
                if not np.array_equal(z[f"qid_{s}"], qid[s]):
                    prob.append(f"qid_{s} differs from queries.json")
            tau = np.concatenate([z["tau_train"], z["tau_held"]])
            if tau_ref is None:
                tau_ref = tau
            elif not np.array_equal(tau, tau_ref):
                prob.append("tau differs from the first file")
            ch = meta["checks"]
            if not (ch["repeat"]["bitwise_equal"] and ch["mask_train"].get("bitwise_equal", True)
                    and ch["mask_held"].get("bitwise_equal", True)):
                prob.append("start-of-job check not bitwise equal")
            if meta["checkpoint"] != f"{r.ckpt_dir}/{step}" or meta["code"] != r.code or meta["limit_groups"] is not None:
                prob.append("checkpoint / code / limit_groups")
            out["files"][name] = {"run": key, "step": step, "keys": len(have), "values": n_values,
                                  "seconds": meta["seconds"], "host": meta["host"], "code_commit": meta["code_commit"],
                                  "necessity_commit": meta["necessity_commit"], "problems": prob}
            out["problems"] += [f"{name}: {x}" for x in prob]
    out["n_files"] = len(out["files"])
    out["n_expected"] = sum(len(r.steps) for r in RUNS.values())
    out["ok"] = not out["problems"] and out["n_files"] == out["n_expected"]
    path = pathlib.Path(NE, "outputs/report/m2_files_check.json")
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}: {out['n_files']}/{out['n_expected']} files, "
          f"{sum(f['values'] for f in out['files'].values())} loss values, problems: {out['problems'] or 'none'}")


if __name__ == "__main__":
    main()

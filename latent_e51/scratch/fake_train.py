"""Synthetic E5.1 evaluation results for an end-to-end dry run of e51_bank, e51_analysis and e51t_report.

  LL_ROOT=<fake root> LL_SRC=$LL python fake_train.py <fake root>

Writes <fake root>/outputs/eval/e51t_*/... result files with the fields the analysis reads (success, l1 selected /
outcome, l2 theta, context records, states files with a1_context arrays for the H and L1 oracle cells). Not data;
scratch only (latent_e51/scratch, never in the repository or in data/e51).
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys

import numpy as np

FAKE = pathlib.Path(sys.argv[1])
assert os.environ["LL_ROOT"] == str(FAKE)
REAL = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/latent_e51/ll")
(FAKE / "outputs/report").mkdir(parents=True, exist_ok=True)
shutil.copy(REAL / "outputs/report/e51_theta.json", FAKE / "outputs/report/e51_theta.json")

import cells as C  # noqa: E402
import latent  # noqa: E402
import multi_attempt as M  # noqa: E402

assert C.LL == FAKE


def rec(k, branch, ok, extra):
    a = {"attempt": k, "branch": branch, "policy_seed": None, "history_len": 0, "success": bool(ok), "steps": 50,
         "num_inferences": 11, "seconds": 1.0, "ended_by": "success" if ok else "max_steps", "np_rng_before_reset": "r",
         "scene": "s", "first_close": None, "eef_path": [[0, 0, 0]]}
    a.update(extra)
    return a


def l1_extra(sel, hidden):
    return {"l1": {"hidden": hidden, "selected": sel, "outcome": "none" if sel is None else ("success" if sel == hidden
                                                                                           else "wrong_goal")}}


def choose(rng, keys, avoid=()):
    opts = [k for k in keys if k not in avoid] or keys
    return None if rng.random() < 0.15 else opts[int(rng.integers(len(opts)))]


def write(cell, trials, npz_ctx):
    p = C.result_path(cell)
    p.parent.mkdir(parents=True, exist_ok=True)
    for tr in trials:
        sf = p.parent / tr["states_file"]
        sf.parent.mkdir(exist_ok=True)
        arrs = {"a1_states": np.zeros((2, 3))}
        if npz_ctx:
            arrs.update({f"a1_context_{k}": np.zeros((8, 2)) for k in M.CONTEXT_KEYS})
        np.savez(sf, **arrs)
    p.write_text(json.dumps({"trials": trials}))


rng0 = np.random.default_rng(0)
for cond, suite, tid in C.e51t_scene_conds("h"):
    off, n = C.e51t_inits(cond)
    l1 = cond.startswith("l1h_")
    if l1:
        _, g, hidden = cond.split("_")
        keys = [k for k, _ in latent.GROUPS[g]["candidates"]]
        gn = list(latent.GROUPS).index(g)
    else:
        th = int(cond[4:])
    out = {c: [] for c in ("h", "nh", "b0", "or", "ca", "cb")}
    for i in range(off, off + n):
        sf = f"task_{tid:02d}_states/init_{i:02d}.npz"
        if l1:
            r1 = np.random.default_rng([gn, i, 1])  # attempt 1 depends on (group, init) only
            s1 = choose(r1, keys)
            a1 = rec(1, None, s1 == hidden, l1_extra(s1, hidden) | {"context": {"context_attempt": None}})
            hist, nohist, prev_wrong = [], [], [s1] if s1 not in (None, hidden) else []
            last = s1
            for k in (2, 3, 4):
                rk = np.random.default_rng([gn, i, k])
                sk = choose(rk, keys, avoid=[last] if last is not None and last != hidden else [])
                hist.append(rec(k, "history", sk == hidden, l1_extra(sk, hidden) | {"context": {"context_attempt": 1}}))
                last = sk
                rr = np.random.default_rng([gn, i, k, 7])
                sr = choose(rr, keys)
                nohist.append(rec(k, "no_history", sr == hidden, l1_extra(sr, hidden) | {"context": {"context_attempt": None}}))
            out["h"].append({"init_state": i, "attempts": [a1], "branches": {"history": hist, "no_history": nohist},
                             "states_file": sf})
            for c in ("nh", "b0"):
                att = []
                for k in (1, 2, 3, 4):
                    s = choose(np.random.default_rng([gn, i, k, 11 if c == "nh" else 13]), keys)
                    att.append(rec(k, None, s == hidden, l1_extra(s, hidden) | ({"context": {}} if c == "nh" else {})))
                out[c].append({"init_state": i, "attempts": att, "states_file": sf})
            ok = rng0.random() < 0.95
            out["or"].append({"init_state": i, "attempts": [rec(1, None, ok, l1_extra(hidden if ok else None, hidden))],
                              "states_file": sf})
            for c in ("ca", "cb"):
                s2 = choose(np.random.default_rng([gn, i, 2, 17 if c == "ca" else 19]), keys)
                out[c].append({"init_state": i, "attempts": [a1, rec(2, None, s2 == hidden, l1_extra(s2, hidden))],
                               "states_file": sf})
        else:
            p = {15: 0.75, 25: 0.5, 28: 0.4, 31: 0.3, 45: 0.1}[th]
            r = np.random.default_rng([th, tid, i])
            l2 = {"l2": {"theta_deg": latent.scene_theta(th, i), "compensate": False}}
            a1 = rec(1, None, r.random() < p, l2 | {"context": {"context_attempt": None}})
            out["h"].append({"init_state": i, "attempts": [a1],
                             "branches": {b: [rec(k, b, r.random() < p + (0.1 if b == "history" else 0), l2 | {"context": {}})
                                              for k in (2, 3, 4)] for b in ("history", "no_history")}, "states_file": sf})
            for c in ("nh", "b0"):
                out[c].append({"init_state": i, "attempts": [rec(k, None, r.random() < p, l2) for k in (1, 2, 3, 4)],
                               "states_file": sf})
            out["or"].append({"init_state": i, "attempts": [rec(1, None, r.random() < 0.97, l2)], "states_file": sf})
            out["ca"].append({"init_state": i, "attempts": [a1, rec(2, None, r.random() < p, l2)], "states_file": sf})
    for c, trials in out.items():
        if c == "cb" and not l1:
            continue
        write(f"e51t_{c}/{cond}/{suite}/{tid}", trials, c == "h" or (c == "or" and l1))
print("fake results written", flush=True)

"""Scratch end-to-end test of e51_checks / e51_index / e51_report before the real phase 2 exists (not part of the
repository; writes only under latent_e51/scratch/ll_fake). The phase-1 results of the real repository are linked in,
outputs/report/e51_theta.json is copied, and every e51_l2 cell is fabricated from the curve cell of the same task at
20 degrees: its first 35 init states, attempts copied to K = 3 (B0) or K = 2 (compensated), theta fields set to the
training angle, npz arrays copied to a2_* / a3_*. Some successes are flipped so that targets and failures vary."""

import json
import pathlib
import shutil
import sys

import numpy as np

R = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/latent_e51/ll")
S = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/latent_e51/scratch/ll_fake")
sys.path.insert(0, str(S.parent / "lib"))
import cells as C  # noqa: E402  (LL_ROOT=S in the environment)
import multi_attempt as M  # noqa: E402

assert C.LL == S, C.LL
for g in ("e51_l1", "e51_repro", "e51_curve"):
    (S / "outputs/eval").mkdir(parents=True, exist_ok=True)
    link = S / "outputs/eval" / g
    if not link.exists():
        link.symlink_to(R / "outputs/eval" / g)
(S / "outputs/report").mkdir(parents=True, exist_ok=True)
(S / "logs/m0").mkdir(parents=True, exist_ok=True)
for f in ("outputs/report/e51_theta.json", "outputs/report/render_check_m0.json", "logs/m0/egl_good_gpus.txt"):
    shutil.copy(R / f, S / f)
log = (R / "logs/driver.log").read_text().splitlines()
extra = []
for cell in C.cells("e51_l2"):
    exp, cond, suite, tid = C.parse(cell)
    comp = cond.endswith("c")
    th = int(cond[4:].rstrip("c"))
    K = 2 if comp else 3
    src = json.loads(C.result_path(f"e51_curve/l2_t20/{suite}/{tid}").read_text())
    out = C.result_path(cell)
    out.parent.mkdir(parents=True, exist_ok=True)
    trials = []
    for tr in src["trials"][:35]:
        i = tr["init_state"]
        a1 = tr["attempts"][0]
        att = []
        for k in range(1, K + 1):
            a = json.loads(json.dumps(a1))
            a["attempt"] = k
            a["policy_seed"] = None if k == 1 else M.attempt_seed(suite, tid, i, k)
            a["history_len"] = k - 1
            a["l2"] = {"theta_deg": th if i % 2 == 0 else -th, "compensate": comp,
                       "max_compensation_error": 1e-16 if comp else None, "clipped_steps": 0}
            if comp and (i + k) % 4 == 0:  # flip a few: some expert failures
                a["success"] = False
            att.append(a)
        z = dict(np.load(src_npz := C.result_path(f"e51_curve/l2_t20/{suite}/{tid}").parent / tr["states_file"]))
        for k in range(2, K + 1):
            for x in ("states", "actions_policy", "actions_executed"):
                z[f"a{k}_{x}"] = z[f"a1_{x}"]
        f = out.parent / tr["states_file"]
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **z)
        trials.append({"init_state": i, "attempts": att, "states_file": tr["states_file"]})
    d = dict(src)
    d.update(num_trials=35, init_states=list(range(35)), attempts=K,
             num_success_by_attempt=[sum(t["attempts"][k]["success"] for t in trials) for k in range(K)],
             num_success=sum(t["attempts"][0]["success"] for t in trials), seconds=1234.5)
    d["multi_attempt"] = dict(d["multi_attempt"], attempts=K, theta=float(th), compensate=comp)
    d["latent_l2"] = dict(d["latent_l2"], theta_abs_deg=float(th), compensate=comp)
    d["trials"] = trials
    M.write_result(out, {k: v for k, v in d.items() if k != "trials"}, trials)
    extra += [f"2026-12-03 19:30:00 {cell} -> GPU 0 slot 0 (pid 1, try 1)",
              f"2026-12-03 20:30:00 {cell} exited 0 on GPU 0 slot 0: result written"]
(S / "logs/driver.log").write_text("\n".join(log + extra) + "\n")
print("fabricated", len(C.cells("e51_l2")), "cells")

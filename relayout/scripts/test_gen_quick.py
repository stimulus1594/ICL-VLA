"""Quick check of relayout.gen on a few sources of one task: (1) zero move reproduces the native replay exactly,
(2) shift / place / swap modes: check, success, tracking error."""
import sys
import time

import numpy as np

from relayout import gen
from relayout.specs import TRAIN_SPECS

gen._patch_render()
import layout_eval as le  # noqa: E402

tid = int(sys.argv[1])
n_src = int(sys.argv[2]) if len(sys.argv) > 2 else 3
kinds = sys.argv[3].split(",") if len(sys.argv) > 3 else ["shift", "place", "swap"]
spec = TRAIN_SPECS[tid]
task, env = gen.make_env(spec)
sources = gen.load_sources(task)
cands = gen.candidate_modes(spec, list(env.env.objects_dict))
print(task.language, len(sources), "sources,", len(cands), "candidates")
for src in sources[:n_src]:
    t0 = time.time()
    nat = gen.run(env, src)
    ph = gen.phases(src["actions"], nat["P"])
    print(f"source {src['index']}: native success={nat['success']} T={len(src['actions'])} phases={ph} ({time.time() - t0:.1f}s)")
    if not nat["success"] or ph is None:
        continue
    # (1) zero move must reproduce the native replay
    z = gen.run(env, src, moves={spec["target"]: np.zeros(2)}, P_src=nat["P"], ph=ph, spec=spec)
    print(f"  zero move: success={z['success']} max|dP|={np.abs(z['P'] - nat['P']).max():.2e} max|da|={np.abs(z['actions'] - nat['actions']).max():.2e}")
    env.reset()
    env.set_init_state(src["init_state"])
    sc = le.scene(env)
    for kind in kinds:
        tried = 0
        for c in cands:
            if c["kind"] != kind:
                continue
            moves = gen.mode_moves(c, sc)
            env.reset()
            env.set_init_state(src["init_state"])
            ok, info = gen.check_moves(env, sc, moves)
            if not ok:
                continue
            t0 = time.time()
            r = gen.run(env, src, moves=moves, P_src=nat["P"], ph=ph, spec=spec)
            d = np.linalg.norm(r["settled_xy"][spec["target"]] - nat["settled_xy"][spec["target"]])
            print(f"  {gen.mode_label(c)}: success={r['success']} target moved {d * 100:.1f} cm, track err max {r['track_err']['max'] * 100:.1f} "
                  f"mean {r['track_err']['mean'] * 100:.2f} close {r['track_err']['at_close'] * 100:.2f} cm ({time.time() - t0:.1f}s)")
            tried += 1
            if tried >= 3:
                break

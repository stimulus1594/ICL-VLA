"""Does each model use the proprio state it gets as text? Offline, on dataset frames (training colours):
predict the action chunk with the true state and with the state of a frame 40 steps away (same episode, same images),
same noise. Reports MAE of the first 5 actions vs the recorded ones, and how much the prediction moves."""
import gc, json, sys
import jax, jax.numpy as jnp, numpy as np

sys.path.insert(0, "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code")
from contextflow import data as _data
from contextflow.model import CFObservation
from contextflow.policy import ContextFlowPolicy
from libero_icl.episodes import action_chunk, list_episodes

CK = "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/outputs/checkpoints"
D = "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/libero4"
sm = json.load(open(f"{D}/suite_map.json"))
cf_id = lambda s, t: 100 + next(o["task_index"] for o in sm if o["suite"] == s and o["suite_task_id"] == t)
TASKS = [("O2 held-out", "libero_object", 5), ("S1 held-out", "libero_spatial", 3), ("TO1 train", "libero_object", 9)]
MODELS = [("B0", "b0", f"{CK}/b0/run/29999"), ("CF-A", "cf_a", f"{CK}/cf_a/run/19999"), ("CF-B", "cf_b", f"{CK}/cf_b/run/19999")]

for mname, cfg, ck in MODELS:
    pol = ContextFlowPolicy(cfg, ck, demo="task")
    for tname, suite, tid in TASKS:
        pol.set_task(suite, tid)
        eps = list_episodes(D, [cf_id(suite, tid)])
        demo_ep = pol.demo_info["lerobot_episode"] if pol.demo_info else None
        rows = []
        for ep in eps[1:4]:  # eps[0] holds the A8 demo (smallest LeRobot index)
            st, ac = ep.load("state", mmap=False), ep.load("actions", mmap=False)
            top, wr = ep.load("top_image"), ep.load("wrist_image")
            for s in np.linspace(5, ep.length - 45, 8).astype(int):
                gt = action_chunk(ac, s, 50)[:5, :7]
                out = []
                for state in (st[s], st[s + 40]):
                    cur = pol.transform.current(top[s], wr[s], state, ep.prompt)
                    obs = CFObservation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], cur))
                    a = np.asarray(pol._sample(jax.random.key(int(s)), obs, num_steps=10, cache=pol.cache))[0]
                    out.append(_data.quantile_unnormalize(a[:5, :7], pol.norm_stats["actions"]))
                rows.append((np.abs(out[0] - gt).mean(), np.abs(out[1] - gt).mean(), np.abs(out[0] - out[1]).mean()))
        r = np.array(rows)
        print(f"{mname:5s} {tname:12s} MAE(5) true state {r[:,0].mean():.4f} | state from +40 steps {r[:,1].mean():.4f} "
              f"| prediction change {r[:,2].mean():.4f}  (n={len(r)})", flush=True)
    del pol; gc.collect(); jax.clear_caches()

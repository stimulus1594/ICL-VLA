"""Which part of the demo does each ContextFlow model read? Offline on dataset frames of held-out tasks: replace the
demo's images, or its states+actions, by those of the mismatched held-out task's demo (S1<->S2, O1<->O2) and measure
how much the predicted first 5 actions move (same noise), and the MAE vs the recorded actions."""
import gc, json, sys
import jax, jax.numpy as jnp, numpy as np

sys.path.insert(0, "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/code")
from contextflow import data as _data
from contextflow.model import CFObservation
from contextflow.policy import ContextFlowPolicy
from libero_icl.episodes import action_chunk, list_episodes

CK = "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/outputs/checkpoints"
D = "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/libero4"
sp = json.load(open("/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/splits.json"))["held_out"]
for mname, cfg, ck in [("CF-A", "cf_a", f"{CK}/cf_a/run/19999"), ("CF-B", "cf_b", f"{CK}/cf_b/run/19999")]:
    pol = ContextFlowPolicy(cfg, ck, demo="task")
    for key, mis in [("O2", "O1"), ("S1", "S2"), ("O1", "O2")]:
        dt = _data.demo_arrays(_data.find_episode(D, sp[key]["demo_lerobot_episode_index"]), pol.norm_stats)
        dm = _data.demo_arrays(_data.find_episode(D, sp[mis]["demo_lerobot_episode_index"]), pol.norm_stats)
        variants = {
            "true demo": dt,
            "images from other task": {**dt, "demo_images": dm["demo_images"]},
            "states+actions from other task": {**dt, "demo_state": dm["demo_state"], "demo_actions": dm["demo_actions"]},
            "no demo (masked)": _data.empty_demo(),
        }
        caches = {}
        for k, d in variants.items():
            obs = CFObservation.from_dict({"image": None, "image_mask": None, "tokens": None, "token_mask": None,
                                           **jax.tree.map(lambda x: jnp.asarray(x)[None], d)})
            caches[k] = pol._demo_cache(obs)
        res = {k: [] for k in variants}
        for ep in list_episodes(D, [sp[key]["cf_task_id"]])[1:4]:
            st, ac = ep.load("state", mmap=False), ep.load("actions", mmap=False)
            top, wr = ep.load("top_image"), ep.load("wrist_image")
            for s in np.linspace(5, ep.length - 10, 8).astype(int):
                gt = action_chunk(ac, s, 50)[:5, :7]
                cur = pol.transform.current(top[s], wr[s], st[s], ep.prompt)
                obs = CFObservation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], cur))
                pred = {}
                for k, c in caches.items():
                    a = np.asarray(pol._sample(jax.random.key(int(s)), obs, num_steps=10, cache=c))[0]
                    pred[k] = _data.quantile_unnormalize(a[:5, :7], pol.norm_stats["actions"])
                for k in variants:
                    res[k].append((np.abs(pred[k] - gt).mean(), np.abs(pred[k] - pred["true demo"]).mean()))
        line = " | ".join(f"{k}: MAE {np.mean([r[0] for r in v]):.4f}, change {np.mean([r[1] for r in v]):.4f}" for k, v in res.items())
        print(f"{mname} {key}: {line}", flush=True)
    del pol; gc.collect(); jax.clear_caches()

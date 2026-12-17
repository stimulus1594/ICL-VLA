"""Cold-start the candidate from its own full params item and run one sample."""
from __future__ import annotations
import json, os, pathlib, time
import jax
import jax.numpy as jnp
import numpy as np
from contextflow import config as cfgmod
from contextflow import data as data_mod
from contextflow.model import CFObservation
from joint_checkpoint import load_joint
import policy_bridge


def main():
    root = pathlib.Path(__file__).resolve().parent
    bundle = pathlib.Path(os.environ.get("JOINT_BUNDLE", root)).resolve()
    norm = pathlib.Path(os.environ.get("NORM_STATS", str(bundle / "norm_stats.json")))
    cfg = cfgmod.get_config("vid_a_robot")
    if not norm.exists():
        norm = pathlib.Path(cfg.norm_stats_dir) / "norm_stats.json"
    stats = data_mod.load_norm_stats(str(norm))
    tr = data_mod.CFTransform(stats, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    z = np.zeros((224, 224, 3), np.uint8)
    cur = tr.current(z, z, np.zeros((8,), np.float32), "")
    obs = CFObservation.from_dict({
        k: {kk: jnp.asarray(vv)[None] for kk, vv in v.items()} if isinstance(v, dict)
        else jnp.asarray(v)[None] for k, v in cur.items()
    })
    rgb = jnp.zeros((1, 16, 224, 224, 3), jnp.uint8)
    present = jnp.ones((1,), bool)
    hist = (jnp.zeros((1, 24, 7), jnp.float32), jnp.zeros((1, 25, 8), jnp.float32), jnp.zeros((1, 24), bool))
    t = time.time(); model, _ = load_joint(None, bundle)
    cache = policy_bridge.prepare(model, rgb, present)
    actions, result = policy_bridge.sample(model, jax.random.key(1222), obs, cache, hist,
                                           jnp.array([-1], jnp.int32), num_steps=3)
    out = {"cold_load": True, "self_contained": True, "devices": [str(x) for x in jax.local_devices()],
           "load_sample_seconds": time.time() - t, "action_shape": list(actions.shape),
           "finite": bool(np.isfinite(np.asarray(actions)).all()), "count": np.asarray(result["count"]).tolist()}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

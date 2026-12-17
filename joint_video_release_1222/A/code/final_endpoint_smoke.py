"""Exercise the frozen candidate through human, robot, AUTO, ordinal and retry paths."""
from __future__ import annotations
import importlib.util, json, os, pathlib, time
import jax
import jax.numpy as jnp
import numpy as np
from contextflow import config as cfgmod
from contextflow import data as data_mod
from contextflow.model import CFObservation
from joint_checkpoint import load_joint
import policy_bridge
import runtime

ROOT = pathlib.Path(__file__).resolve().parents[2]
ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))


def load_adapter(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def main():
    bundle = pathlib.Path(os.environ.get("JOINT_BUNDLE", str(ROOT / "A/snap/candidate-final1"))).resolve()
    cfg = cfgmod.get_config("vid_a_robot")
    stats = data_mod.load_norm_stats(str(bundle / "norm_stats.json"))
    tr = data_mod.CFTransform(stats, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    b = load_adapter(ROOT / "B/snap/pairs-r1/code/adapter.py", "b_final_smoke")
    d = load_adapter(ROOT / "D/snap/retries-r1-handoff2/adapter.py", "d_final_smoke")
    bd = b.open_dataset(ZW, ROOT / "B/snap/pairs-r1/pairs.jsonl")
    row = bd.rows[0]
    target = bd.target(row["target_key"], 0, 50)
    cur = tr.current(target["top"], target["wrist"], target["state"], "")
    obs0 = CFObservation.from_dict({k: {kk: jnp.asarray(vv)[None] for kk, vv in v.items()} if isinstance(v, dict)
                                    else jnp.asarray(v)[None] for k, v in cur.items()})
    human, robot = bd.video(row["human_key"]), bd.video(row["robot_key"])
    rgb = jnp.asarray(np.stack([human, robot, human, robot]))
    obs = jax.tree.map(lambda x: jnp.repeat(x, 4, axis=0), obs0)
    present = jnp.ones((4,), bool)
    empty = (jnp.zeros((4, 24, 7), jnp.float32), jnp.zeros((4, 25, 8), jnp.float32), jnp.zeros((4, 24), bool))
    dd = d.open_dataset(ZW, ROOT / "D/snap/retries-r1-handoff2/retries.jsonl")
    rr = dd.row(0); hp = dd.previous(rr["failure_key"])
    hu, hs, hm = runtime.history_inputs(hp["commands"], hp["states"])
    hist = (jnp.asarray(np.stack([empty[0][0], empty[0][0], hu, hu])),
            jnp.asarray(np.stack([empty[1][0], empty[1][0], hs, hs])),
            jnp.asarray(np.stack([empty[2][0], empty[2][0], hm, hm])))
    model, _ = load_joint(None, bundle)
    t0 = time.time(); cache = policy_bridge.prepare(model, rgb, present)
    # AUTO on human; ordinal on robot; the retry rows preserve real history.
    req = jnp.array([-1, 0, -1, 0], jnp.int32)
    actions, result = policy_bridge.sample(model, jax.random.key(1222), obs, cache, hist, req, num_steps=3)
    a = np.asarray(actions); r = {k: np.asarray(v) for k, v in result.items() if k in ("count", "spans", "request_valid", "angle_vector")}
    verbs = [runtime.NAMES[int(x)] for x in np.argmax(np.asarray(result["verb_logits"]), axis=-1)[0]]
    named = next((v for v in verbs if v != "other" and verbs.count(v) == 1), None)
    name_vocab = verbs if named is not None else ["grasp"]
    name_request = runtime.resolve(named or "grasp", name_vocab)
    out = {"candidate": str(bundle), "devices": [str(x) for x in jax.local_devices()],
           "source_keys": [row["human_key"], row["robot_key"]], "d_retry_key": rr["failure_key"],
           "paths": {"human_auto": True, "robot_ordinal": True, "human_retry": True, "robot_retry": True},
           "action_shape": list(a.shape), "finite": bool(np.isfinite(a).all()),
           "counts": r["count"].tolist(), "spans": r["spans"].tolist(),
           "request_valid": r["request_valid"].tolist(), "angle_vectors": r["angle_vector"].tolist(),
           "predicted_verbs": verbs, "resolved_name_request": int(name_request),
           "name_used_model_verb": named is not None,
           "decision_examples": [runtime.step_decision(-1, True, .8, .1, 0), runtime.step_decision(0, True, .8, .1, 0)],
           "seconds": time.time() - t0, "d_exact_scene_join": False}
    print(json.dumps(out, indent=2))


if __name__ == "__main__": main()

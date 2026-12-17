"""Inference facade for the self-contained candidate-final1 bundle.

The evaluator imports this module, then calls ``load(bundle)``.  The policy
receives only decoded RGB, current top/wrist/state and its own causal history.
"""
from __future__ import annotations
import pathlib, sys
import numpy as np
import jax
import jax.numpy as jnp


def load(bundle):
    bundle = pathlib.Path(bundle).resolve()
    sys.path.insert(0, str(bundle))
    from joint_checkpoint import load_joint
    import policy_bridge, runtime as api
    from contextflow import data as data_mod
    from contextflow.model import CFObservation
    from contextflow import config as cfgmod

    model, cfg = load_joint(None, bundle)
    stats = data_mod.load_norm_stats(str(bundle / "norm_stats.json"))
    transform = data_mod.CFTransform(stats, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)

    class Policy:
        def __init__(self):
            self.model, self.cfg = model, cfg
            self.bridge, self.api = policy_bridge, api
            self.transform, self.stats = transform, stats
            self.rng = jax.random.key(1222)
            self.cache = None; self.commands = []; self.states = []; self.done_streak = 0

        def set_demo(self, rgb):
            self.rgb = jnp.asarray(api.pixels(rgb))[None]
            self.cache = policy_bridge.prepare(self.model, self.rgb, jnp.ones((1,), bool))
            return self.inspect_demo()

        def inspect_demo(self):
            enc = self.cache[2]
            count = int(np.asarray(jnp.argmax(enc["count_logits"]) + 1))
            starts = np.asarray(enc["start"]).reshape(-1)[:count]
            ends = np.asarray(enc["end"]).reshape(-1)[:count]
            verb_logits = np.asarray(enc["global_video"]) @ np.asarray(policy_bridge.weights(self.model)["verb"])
            verb = self.api.NAMES[int(np.argmax(verb_logits[0]))]
            return {"count": count, "segments": [dict(index=i + 1, start=float(starts[i]), end=float(ends[i]), verb=verb, confidence=1.0) for i in range(count)]}

        def _obs(self, top, wrist, state):
            cur = self.transform.current(np.asarray(top), np.asarray(wrist), np.asarray(state, np.float32), "")
            return CFObservation.from_dict({k: ({kk: jnp.asarray(vv)[None] for kk, vv in v.items()} if isinstance(v, dict) else jnp.asarray(v)[None]) for k, v in cur.items()})

        def act(self, top, wrist, state, request=None):
            info = self.inspect_demo(); verbs = [x["verb"] for x in info["segments"]]
            req = self.api.resolve(request, verbs)
            u, q, valid = self.api.history_inputs(self.commands, self.states) if self.commands else self.api.history_inputs(None, None)
            obs = self._obs(top, wrist, state)
            self.rng, key = jax.random.split(self.rng)
            hist = (jnp.asarray(u)[None], jnp.asarray(q)[None], jnp.asarray(valid)[None])
            norm, result = policy_bridge.sample(self.model, key, obs, self.cache, hist, jnp.asarray([req], jnp.int32), num_steps=10)
            actions = np.asarray(data_mod.quantile_unnormalize(np.asarray(norm)[0, :, :7], self.stats["actions"]))
            stage = np.asarray(result["stage_logits"])[0]; ready = float(np.max(jax.nn.softmax(stage)))
            done = float(np.asarray(jax.nn.sigmoid(result["status_logits"])[0, 1]))
            decision, self.done_streak = self.api.step_decision(req, bool(np.asarray(result["request_valid"])[0]), ready, done, self.done_streak)
            if decision in ("INVALID", "NOT_READY", "CHECK", "DONE"): actions[:] = 0
            if decision in ("AUTO", "EXECUTE"):
                self.commands.extend(np.asarray(actions[:5], np.float32).tolist()); self.states.extend([np.asarray(state, np.float32).tolist()] * 5)
                self.commands, self.states = self.commands[-24:], self.states[-25:]
            return np.asarray(actions, np.float32), {"status": decision, "ready": ready, "done": done, "request": req}

        def end_attempt(self, failed):
            if not failed: self.commands, self.states = [], []
            return {"failed": bool(failed), "history_steps": len(self.commands)}

    return Policy()

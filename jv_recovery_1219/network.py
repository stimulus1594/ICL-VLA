"""One ContextFlow graph, exact restoration and explicit optimization policies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import policy_bridge as bridge
from contextflow.config import get_config
from contextflow.data import CFTransform, load_norm_stats
from contextflow.model import CFObservation
from flax import nnx
from flax.traverse_util import flatten_dict
from openpi.models.model import restore_params
from protocol import BASE, MARKERS, NORM, candidate, file_hash, require


def config():
    return get_config("vid_a_robot")


def transform():
    model = config().model
    return CFTransform(
        load_norm_stats(str(NORM)), model.max_token_len, model.action_dim, model.continuous_state
    )


def fresh():
    # No random fallback for base leaves. Only joint/* is newly initialized.
    model = nnx.eval_shape(config().model.create, jax.random.key(0))
    bridge.attach(model, token_width=2048, seed=1222, hidden=192)
    return nnx.split(model)


def exact(template, values):
    target = flatten_dict(template)
    raw = flatten_dict(values)
    require(target.keys() == raw.keys(), "checkpoint keys differ")
    for k, p in target.items():
        require(p.shape == raw[k].shape, "shape mismatch: " + str(k))
    return values


def base_params():
    return restore_params(str(BASE / "params"), restore_type=np.ndarray)


def restore_zero(params):
    graph, state = fresh()
    values = bridge.merge_base(state.to_pure_dict(), params)
    state.replace_by_pure_dict(values)
    return graph, state


def load_tree(path):
    with ocp.PyTreeCheckpointer() as cp:
        raw = cp.restore(str(Path(path).resolve()))
    if set(raw) == {"params"}:
        raw = raw["params"]

    def strip(x):
        if not isinstance(x, dict):
            return x
        return x["value"] if set(x) == {"value"} else {k: strip(v) for k, v in x.items()}

    return strip(raw)


def load_policy(version, checkpoint=None):
    if version in ("original", "strict"):
        params = base_params()
        if version == "original":
            model = config().model.load(params, remove_extra_params=False)
            graph, state = nnx.split(model)
        else:
            graph, state = restore_zero(params)
    else:
        if version in ("final2_off", "final2_on"):
            checkpoint = candidate()
            doc = json.loads((MARKERS / "candidate-final2.json").read_text())
            require(
                file_hash(checkpoint / "norm_stats.json")
                == doc["files"]["norm_stats.json"]["sha256"]
                == file_hash(NORM),
                "normalization differs; do not silently change the evaluator",
            )
        else:
            require(checkpoint is not None and version in ("full", "partial"), "unknown checkpoint")
        graph, state = fresh()
        values = load_tree(checkpoint / "params")
        state.replace_by_pure_dict(exact(state.to_pure_dict(), values))
    # All arms match ContextFlowPolicy inference precision; raw leaf checks use the training dtypes.
    return graph, state


def fingerprints(state):
    flat = flatten_dict(state.to_pure_dict() if hasattr(state, "to_pure_dict") else state)
    result = {}
    for k, x in flat.items():
        if k[0] == "joint":
            continue
        data = np.ascontiguousarray(jax.device_get(x))
        h = hashlib.sha256()
        h.update(str((data.shape, str(data.dtype))).encode())
        h.update(data.view(np.uint8))
        result["/".join(k)] = h.hexdigest()
    return result


def update_selector(role):
    if role == "full":
        return nnx.Param
    require(role == "partial", "training role")
    # Match vid_a_robot: freeze the action-expert base, keep its LoRA,
    # the two projections, state, SigLIP, context, global compressor and joint heads.
    return config().trainable_filter


def group(path):
    k = "/".join(map(str, path))
    if k.startswith("joint/"):
        return k.replace("/", "_")
    if k.startswith("demo_image_comp/"):
        return "compressor"
    if k.startswith("PaliGemma/img/"):
        return "vision"
    if k.startswith("PaliGemma/llm/"):
        if "lora" in k.lower():
            return "action_lora"
        if "_1/" in k or k.endswith("_1"):
            return "action_base"
        return "context"
    return "projections"


def sizes(state):
    result = {}
    for k, v in state.flat_state().items():
        name = group(k)
        result[name] = result.get(name, 0) + int(np.prod(v.value.shape))
    return result


def train_inventory(state, role):
    selected = sizes(state.filter(update_selector(role)))
    all_sizes = sizes(state.filter(nnx.Param))
    for name in (
        "vision",
        "context",
        "compressor",
        "action_lora",
        "projections",
        "joint_video",
        "joint_stage",
        "joint_hist_out",
        "joint_hist_gate",
        "joint_status",
        "joint_angle",
    ):
        require(selected.get(name, 0) > 0, "missing trainable " + name)
    require(all_sizes.get("action_base", 0) > 0, "missing base action expert")
    if role == "full":
        require(selected == all_sizes, "partial update in full mode")
    else:
        require(
            "action_base" not in selected
            and selected == {k: v for k, v in all_sizes.items() if k != "action_base"},
            "partial update mismatch",
        )
    return {
        "trainable": selected,
        "total": all_sizes,
        "n_update": sum(selected.values()),
        "n_total": sum(all_sizes.values()),
    }


def as_observation(fields):
    return CFObservation.from_dict(
        {k: fields[k] for k in ("image", "image_mask", "tokens", "token_mask", "state")}
    )


class Inference:
    def __init__(self, graph, params, original, disable):
        self.params = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.bfloat16), params)
        self.transform = transform()

        def prepare(s, x, present):
            m = nnx.merge(graph, s)
            if original:
                d = CFObservation.from_dict(
                    {
                        "image": None,
                        "image_mask": None,
                        "tokens": None,
                        "token_mask": None,
                        "demo_images": {"video": x},
                        "demo_mask": present,
                    }
                )
                return m.demo_cache(d)
            return bridge.prepare(m, x, present)

        def step(s, obs, kv, noise):
            m = nnx.merge(graph, s)
            rng = jax.random.key(0)
            if original:
                return m.sample_actions(rng, obs, noise=noise, num_steps=10, cache=kv)
            hist = (jnp.zeros((1, 24, 7)), jnp.zeros((1, 25, 8)), jnp.zeros((1, 24), bool))
            act, _ = bridge.sample(
                m,
                rng,
                obs,
                kv,
                hist,
                jnp.asarray([-1], jnp.int32),
                noise=noise,
                disable_read=disable,
                disable_history=True,
                num_steps=10,
            )
            return act

        self._prepare = jax.jit(prepare)
        self._step = jax.jit(step)

    def demo(self, rgb, present):
        return self._prepare(self.params, jnp.asarray(rgb[None]), jnp.asarray([present]))

    def act(self, top, wrist, state, kv, noise):
        from contextflow.data import quantile_unnormalize

        cur = self.transform.current(top, wrist, state, "")
        obs = as_observation(jax.tree.map(lambda x: jnp.asarray(x)[None], cur))
        norm = np.asarray(self._step(self.params, obs, kv, noise), np.float32)[0, :, :7]
        sent = quantile_unnormalize(norm, self.transform.norm_stats["actions"]).astype(np.float32)
        require(
            norm.shape == (50, 7) and np.isfinite(sent).all() and np.isfinite(norm).all(),
            "invalid policy output",
        )
        return norm[:5], sent[:5]

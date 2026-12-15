"""Per-query flow-matching loss of a trained model under each demo condition, computed with the model's own
compute_loss (contextflow.model.ContextFlow.compute_loss, train=False: no image augmentation) and the model's own data
processing (contextflow.data: CFTransform, demo_arrays / human_demo_arrays / robot_video_demo_arrays / empty_demo;
libero_icl.episodes.action_chunk). Nothing of the model code is changed or re-implemented.

One "unit" is (group, condition, instruction): the 8 query frames of one episode with one demo. For each query frame
the 8 noise keys of nec.queries are passed one by one as the rng of compute_loss with a batch of one; compute_loss
draws (epsilon, tau) from the key as in training and returns the 7-dim velocity MSE per action step, which is averaged
over the 50 steps. The batch of one is vectorised with jax.vmap (noise keys inside, query frames, then units), so
the demo encoder runs once per unit and the image encoder once per query frame; values are those of separate calls up
to the bf16 rounding of differently shaped kernels (relative difference below 1%, tests/test_loss.py).
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import queue
import threading
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from contextflow import config as _config
from contextflow import data as _data
from contextflow.model import CFObservation
from libero_icl.episodes import action_chunk, list_episodes
from openpi.models import model as _model

from nec import queries as Q

log = logging.getLogger("nec.loss")


def noise_keys(qids) -> np.ndarray:
    """[n, K, 2] uint32: the K compute_loss keys of each query (nec.queries)."""
    base = jax.random.PRNGKey(Q.NOISE_SEED)
    f = jax.vmap(lambda q: jax.random.split(jax.random.fold_in(base, q), Q.NUM_NOISE))
    return np.asarray(f(jnp.asarray(np.asarray(qids, np.uint32))))


def taus(keys: np.ndarray) -> np.ndarray:
    """tau of each key, replicating the formula of compute_loss (informational: compute_loss draws it itself)."""
    def one(k):
        _, _, time_rng = jax.random.split(k, 3)
        return jax.random.beta(time_rng, 1.5, 1, (1,))[0] * 0.999 + 0.001
    return np.asarray(jax.vmap(jax.vmap(one))(jnp.asarray(keys)))


@dataclasses.dataclass(frozen=True)
class Unit:
    gid: int
    cond: str
    instr: bool  # True: the task instruction; False: "" (as the evaluation's --no_prompt)


class Inputs:
    """Numpy inputs of a model's units (current observation, target chunk, demo), cached per episode / demo."""

    def __init__(self, cfg, mc, kind: str | None, qs: dict):
        self.cfg, self.mc, self.kind, self.qs = cfg, mc, kind, qs
        self.norm_stats = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
        self.transform = _data.CFTransform(self.norm_stats, mc.max_token_len, mc.action_dim, mc.continuous_state)
        self.eps = {}
        for e in list_episodes(Q.DATA_DIR):
            self.eps[(e.task_id, e.ep)] = e
        self.queries = qs["queries"]
        self.groups = qs["groups"]
        self._lock = threading.Lock()

    def episode(self, task: int, ep: int):
        e = self.eps[(task, ep)]
        assert e.task_id == task and e.ep == ep
        return e

    @functools.lru_cache(maxsize=4096)
    def _query(self, qid: int, instr: bool) -> tuple[dict, np.ndarray]:
        q = self.queries[qid]
        ep = self.episode(q["task"], q["ep"])
        s = q["frame"]
        assert ep.prompt == q["prompt"] and ep.length == q["length"]
        st, ac = ep.load("state"), ep.load("actions")
        cur = self.transform.current(np.asarray(ep.load("top_image")[s]), np.asarray(ep.load("wrist_image")[s]),
                                     np.asarray(st[s]), q["prompt"] if instr else "")
        act = self.transform.actions(action_chunk(np.asarray(ac), s, self.mc.action_horizon)[:, :7])
        return cur, act

    def query(self, qid: int, instr: bool):
        with self._lock:
            return self._query(qid, instr)

    def empty(self) -> dict:
        mc = self.mc
        if hasattr(mc, "demo_modalities"):
            return _data.empty_demo(mc.demo_frames, mc.demo_steps, cameras=tuple(mc.demo_cameras),
                                    modalities=tuple(mc.demo_modalities))
        return _data.empty_demo(mc.demo_frames, mc.demo_steps)

    @functools.lru_cache(maxsize=512)
    def _demo(self, key: tuple) -> dict:
        """key: (task, ep, ego) of a demo spec, or None for no demo."""
        if self.kind is None:
            return {}
        if key is None:
            return self.empty()
        task, ep, ego = key
        if self.kind == "robot":
            return _data.demo_arrays(self.episode(task, ep), self.norm_stats, frames=self.mc.demo_frames,
                                     steps=self.mc.demo_steps)
        if self.kind == "robot_video":
            return _data.robot_video_demo_arrays(self.episode(task, ep), self.mc.demo_frames)
        if self.kind == "human":
            return _data.human_demo_arrays(f"{self.cfg.ego_frames_dir}/{ego}.npz", self.mc.demo_frames)
        raise ValueError(self.kind)

    def demo(self, spec: dict | None) -> dict:
        key = None if spec is None else (spec["task"], spec["ep"], spec["ego"])
        with self._lock:
            return self._demo(key)

    def unit(self, u: Unit) -> tuple[dict, np.ndarray, dict]:
        g = self.groups[u.gid]
        cur, act = zip(*(self.query(q, u.instr) for q in g["qids"]))
        return (jax.tree.map(lambda *x: np.stack(x), *cur), np.stack(act), self.demo(g["demos"][u.cond]))


def stack_units(items: list[tuple[dict, np.ndarray, dict]]):
    cur = jax.tree.map(lambda *x: np.stack(x), *[i[0] for i in items])
    act = np.stack([i[1] for i in items])
    demo = jax.tree.map(lambda *x: np.stack(x), *[i[2] for i in items]) if items[0][2] else {}
    return cur, act, demo


class LossModel:
    """A config's model; load() swaps in a checkpoint (the compiled function is reused)."""

    def __init__(self, config_name: str, kind: str | None, qs: dict):
        self.cfg = _config.get_config(config_name)
        self.mc = self.cfg.model
        self.kind = kind
        self.qs = qs
        self.inputs = None
        self.state = None
        self.graphdef = None
        self._fn = None
        self.ckpt = None
        self.keys = noise_keys(np.arange(len(qs["queries"])))  # [n_queries, K, 2], shared by every model

    def load(self, ckpt_dir: str) -> None:
        t0 = time.time()
        self.state = None
        params = _model.restore_params(f"{ckpt_dir}/params", dtype=jnp.bfloat16)
        mc = self.mc
        if mc.use_demo and "image" in getattr(mc, "demo_modalities", ("image",)):
            n = int(params["demo_image_comp"]["pos"].shape[0])  # as policy.py: frames the checkpoint was trained with
            assert n == mc.demo_frames, (n, mc.demo_frames)
        model = mc.load(params)
        del params
        graphdef, state = nnx.split(model)
        if self.graphdef is None:
            self.graphdef = graphdef
            self._fn = self._make_fn(graphdef)
        self.state = state
        self.ckpt = ckpt_dir
        if self.inputs is None:
            self.inputs = Inputs(self.cfg, mc, self.kind, self.qs)
        n_params = sum(x.size for x in jax.tree.leaves(state))
        log.info(f"loaded {ckpt_dir}: {n_params / 1e9:.3f}B parameters in {time.time() - t0:.0f} s")

    @staticmethod
    def _make_fn(graphdef):
        def fn(state, keys, cur, actions, demo):
            model = nnx.merge(graphdef, state)

            def one(key, c, a, d):  # one query frame, one noise key: compute_loss with a batch of one
                obs = CFObservation.from_dict(jax.tree.map(lambda x: x[None], {**c, **d}))
                return jnp.mean(model.compute_loss(key, obs, a[None], train=False), axis=-1)[0]

            f = jax.vmap(one, in_axes=(0, None, None, None))  # noise keys
            f = jax.vmap(f, in_axes=(0, 0, 0, None))  # query frames of a unit (one demo)
            f = jax.vmap(f, in_axes=(0, 0, 0, 0))  # units
            return f(keys, cur, actions, demo)

        return jax.jit(fn)

    def run_batch(self, keys, cur, act, demo) -> np.ndarray:
        """[G, 8, K, 2] keys, [G, 8, ...] current observations / targets, [G, ...] demos -> [G, 8, K] loss."""
        return np.asarray(self._fn(self.state, keys, cur, act, demo))

    def units(self, splits=("train", "held"), instr_settings=(True,)) -> list[Unit]:
        out = []
        for g in self.qs["groups"]:
            if g["split"] not in splits:
                continue
            conds = list(g["demos"]) if self.kind is not None else ["model"]
            for c in conds:
                for i in instr_settings:
                    out.append(Unit(g["gid"], c, i))
        return out

    def batch_inputs(self, units: list[Unit]):
        if self.kind is None:  # B0: no demo
            items = [(*self.inputs.unit(dataclasses.replace(u, cond="none"))[:2], {}) for u in units]
        else:
            items = [self.inputs.unit(u) for u in units]
        cur, act, demo = stack_units(items)
        keys = np.stack([self.keys[self.qs["groups"][u.gid]["qids"]] for u in units])
        return keys, cur, act, demo

    def compute(self, units: list[Unit], batch: int, progress_every: int = 20) -> dict[Unit, np.ndarray]:
        """unit -> [8, K] loss. The batches are prepared by a background thread; the last batch is padded with
        copies of its last unit."""
        chunks = [units[i: i + batch] for i in range(0, len(units), batch)]
        q: queue.Queue = queue.Queue(maxsize=3)

        def producer():
            for ch in chunks:
                padded = ch + [ch[-1]] * (batch - len(ch))
                q.put((ch, self.batch_inputs(padded)))
            q.put(None)

        threading.Thread(target=producer, daemon=True).start()
        out = {}
        t0 = time.time()
        for i in range(len(chunks)):
            item = q.get()
            ch, (keys, cur, act, demo) = item
            res = self.run_batch(keys, cur, act, demo)
            for j, u in enumerate(ch):
                out[u] = res[j]
            if i == 0:
                log.info(f"first batch (compile + run) {time.time() - t0:.0f} s")
                t1 = time.time()
            elif (i % progress_every == 0) or i == len(chunks) - 1:
                rate = (time.time() - t1) / i
                log.info(f"batch {i + 1}/{len(chunks)}: {rate:.2f} s/batch, eta {rate * (len(chunks) - i - 1) / 60:.1f} min")
        assert q.get() is None
        return out


# ---------------------------------------------------------------------------------------------------------------------
# checks (M1 unit tests; also run at the start of every M2 job)


def check_repeat(lm: LossModel, units: list[Unit], batch: int) -> dict:
    """The same units computed twice (two calls of the compiled function): bitwise identical?"""
    args = lm.batch_inputs((units + [units[-1]] * batch)[:batch])
    a = lm.run_batch(*args)
    b = lm.run_batch(*args)
    return {"units": [dataclasses.asdict(u) for u in units[:batch]], "bitwise_equal": bool(np.array_equal(a, b)),
            "max_abs_diff": float(np.max(np.abs(a - b))), "mean_loss": float(a.mean())}


def check_mask_invariance(lm: LossModel, gid: int, batch: int) -> dict:
    """No demo (demo_mask False) with different demo contents: the group's correct demo, a swapped demo and the
    placeholder of empty_demo. The loss must not change (bitwise)."""
    if lm.kind is None:
        return {"skipped": "model without demo input"}
    g = lm.qs["groups"][gid]
    swap = "swap" if "swap" in g["demos"] else "swap_random"
    contents = {"empty_demo": lm.inputs.demo(None), "correct_content": lm.inputs.demo(g["demos"]["correct"]),
                f"{swap}_content": lm.inputs.demo(g["demos"][swap])}
    res = {}
    for name, d in contents.items():
        d = {**d, "demo_mask": np.bool_(False)}
        cur, act = zip(*(lm.inputs.query(q, True) for q in g["qids"]))
        item = (jax.tree.map(lambda *x: np.stack(x), *cur), np.stack(act), d)
        cur_b, act_b, demo_b = stack_units([item] * batch)
        keys = np.stack([lm.keys[g["qids"]]] * batch)
        res[name] = lm.run_batch(keys, cur_b, act_b, demo_b)[0]
    base = res["empty_demo"]
    with_mask = lm.inputs.demo(g["demos"]["correct"])
    cur, act = zip(*(lm.inputs.query(q, True) for q in g["qids"]))
    item = (jax.tree.map(lambda *x: np.stack(x), *cur), np.stack(act), with_mask)
    cur_b, act_b, demo_b = stack_units([item] * batch)
    unmasked = lm.run_batch(np.stack([lm.keys[g["qids"]]] * batch), cur_b, act_b, demo_b)[0]
    return {"gid": gid, "contents": list(contents),
            "bitwise_equal": bool(all(np.array_equal(base, v) for v in res.values())),
            "max_abs_diff": float(max(np.max(np.abs(base - v)) for v in res.values())),
            "mean_loss_masked": float(base.mean()), "mean_loss_correct_unmasked": float(unmasked.mean()),
            "contents_differ": bool(not np.array_equal(contents["correct_content"].get("demo_images", {}).get(
                next(iter(contents["correct_content"]["demo_images"]))),
                contents[f"{swap}_content"]["demo_images"][next(iter(contents[f"{swap}_content"]["demo_images"]))]))}

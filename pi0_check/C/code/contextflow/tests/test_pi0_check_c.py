"""pi0_check C unit tests (GOAL_C.md 3.3; CPU): pc_b0_32 (B0-32) against b0. Run:

  source pi0_check/C/env.sh; cd pi0_check/C/code
  JAX_PLATFORMS=cpu python -m pytest -p no:cacheprovider -s contextflow/tests/test_pi0_check_c.py

The "B0 unchanged" check of GOAL_C.md 3.3 is test_pi0_check.py::test_b0_unchanged (pytest -k b0_unchanged).
test_checkpoint_loads_with_pc_b0_32 loads B0's step-29999 checkpoint (contextflow_pi05, read only) twice on CPU.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import json
import os
import pathlib

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax

# No persistent compilation cache in these CPU tests: with jax 0.5.3 on CPU an executable loaded from the cache computes
# jax.random.beta (the flow-matching time) differently from a fresh compile of the same program (pi0_check/C/tests/
# jax_cache_probe.py; on GPU the two agree), so a step that compiles fresh and an identical one that hits the cache would
# not be comparable bitwise.
jax.config.update("jax_enable_compilation_cache", False)
import jax.numpy as jnp
import numpy as np
import pytest

from contextflow import config as _config
from contextflow import data as _data
from contextflow import model as _cfmodel
from contextflow import policy as _policy
from contextflow import train as _train
from contextflow.model import CAMERAS, CFObservation
from openpi.models import model as _model
from openpi.training import optimizer as _optimizer
from openpi.training import sharding

PCC = "/high_perf_store3/users/fuhu/zero-wam/pi0_check/C"
LEROBOT = pathlib.Path("/high_perf_store3/users/fuhu/shared/datasets/libero_lerobot")
CO_CONFIG = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official/code_official/src/openpi/training/config_libero.py")
DIFF_ALLOWED = {"name", "split", "splits_path"}  # GOAL_C.md 3.3
EXPECTED = {"pc_b0_32": (32, 1350, 223_060), "pc_b32": (32, 1350, 223_060), "b0": (36, 1516, 251_068)}  # GOAL_C.md 1.2


def _flat(tree) -> dict:
    return traverse_util.flatten_dict(tree, sep="/")


def _same(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), what


def test_config_differs_only_in_training_tasks():
    """pc_b0_32 and b0, every field of TrainConfig and of ContextFlowConfig: only name, split and splits_path differ; the
    recipe of GOAL_C.md 1.1 spelled out; outputs and the split file under pi0_check/C."""
    b0, c = _config.get_config("b0"), _config.get_config("pc_b0_32")
    fields = [f.name for f in dataclasses.fields(_config.TrainConfig)]
    train_diff = {k: (getattr(b0, k), getattr(c, k)) for k in fields if getattr(b0, k) != getattr(c, k)}
    m0, m1 = dataclasses.asdict(b0.model), dataclasses.asdict(c.model)
    model_diff = {k: (m0[k], m1[k]) for k in m0 if m0[k] != m1[k]}
    print(f"\nconfig diff pc_b0_32 vs b0: TrainConfig {len(fields)} fields, different: "
          + "; ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in train_diff.items())
          + f"; equal: {[k for k in fields if k not in train_diff]}; ContextFlowConfig {len(m0)} fields, different: {model_diff}")
    assert set(train_diff) == DIFF_ALLOWED, train_diff
    assert not model_diff and type(c.model) is type(b0.model) and c.model == b0.model
    assert c.split == "official32" and b0.split == "text"
    # the environment of pi0_check/C: outputs and the split file there
    assert _config.PB_ROOT == PCC
    assert c.splits_path == f"{PCC}/data/splits.json" and b0.splits_path == f"{_config.CF_ROOT}/data/splits.json"
    assert c.checkpoint_dir == pathlib.Path(f"{PCC}/outputs/checkpoints/pc_b0_32/run")
    # B0's recipe (GOAL_C.md 1.1)
    assert c.init_params == f"{_config.SHARED_ROOT}/models/pi05_base/params"
    assert (c.num_train_steps, c.batch_size, c.seed, c.ema_decay, c.save_interval, c.keep_period) == (30_000, 32, 42, None, 2000, 10_000)
    assert c.lr_schedule == _optimizer.CosineDecaySchedule(warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30_000, decay_lr=2.5e-6)
    assert c.optimizer == _optimizer.AdamW()
    assert (c.data_dir, c.norm_stats_dir) == (f"{_config.CF_ROOT}/data/libero4", f"{_config.CF_ROOT}/data")
    m = c.model
    assert (m.pi05, m.use_demo, m.continuous_state, m.discrete_state_input, m.max_token_len, m.loss_dims, m.action_horizon,
            m.action_expert_variant, m.paligemma_variant, m.freeze_siglip) == (True, False, False, True, 128, 7, 50,
                                                                                "gemma_300m", "gemma_2b", False)


def _unseen_tasks() -> list[str]:
    """cf_official's LIBERO_UNSEEN_TASKS, read with ast (nothing imported)."""
    for node in ast.parse(CO_CONFIG.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LIBERO_UNSEEN_TASKS" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise KeyError("LIBERO_UNSEEN_TASKS")


class _NoLoader:
    """Stands in for openpi's TorchDataLoader in train.CFDataLoader: keeps the dataset that training would iterate."""

    seen: list = []

    def __init__(self, dataset, **kw):
        _NoLoader.seen.append(dataset)


@pytest.fixture(scope="module")
def train_loaders():
    """train.CFDataLoader (the training code path) of pc_b0_32, pc_b32 and b0, with the torch loader replaced."""
    mp = pytest.MonkeyPatch()
    mp.setattr(_train._data_loader, "TorchDataLoader", _NoLoader)
    out = {}
    try:
        for name in ("pc_b0_32", "pc_b32", "b0"):
            loader = _train.CFDataLoader(_config.get_config(name), None)
            out[name] = (loader, _NoLoader.seen[-1])
    finally:
        mp.undo()
    return out


def test_training_data_is_official32(train_loaders):
    """The training dataset of pc_b0_32: its tasks are official32_train_task_indices, its instructions are those of
    pc_b32's training dataset word for word (and the 40 LeRobot tasks without cf_official's 8 LIBERO_UNSEEN_TASKS),
    1350 demonstrations and 223,060 frames; the same episodes and samples as b0 on these tasks; the same norm stats file
    as b0 (also the copy saved with the checkpoints)."""
    loaders = train_loaders
    c = _config.get_config("pc_b0_32")
    splits = json.load(open(c.splits_path))
    off = splits["official32_train_task_indices"]
    counts = {}
    for name, (loader, ds) in loaders.items():
        tasks = sorted({t for t, _ in ds.episodes})
        counts[name] = (len(tasks), len(ds.episodes), len(ds))
    print(f"\ntraining datasets (tasks, demonstrations, frames): {counts}")
    assert counts == EXPECTED
    ds32, ds_b32, ds36 = loaders["pc_b0_32"][1], loaders["pc_b32"][1], loaders["b0"][1]
    assert len(off) == 32 and c.train_task_ids() == [100 + i for i in off]
    assert sorted({t for t, _ in ds32.episodes}) == sorted(100 + i for i in off)
    # instructions: per task, the one prompt of its demonstrations
    def prompts(ds):
        p = {}
        for (t, _), ep in ds.episodes.items():
            p.setdefault(t, set()).add(ep.prompt)
        assert all(len(v) == 1 for v in p.values())
        return {t: next(iter(v)) for t, v in p.items()}

    p32, p_b32 = prompts(ds32), prompts(ds_b32)
    assert p32 == p_b32
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in (LEROBOT / "meta/tasks.jsonl").read_text().splitlines()}
    unseen = _unseen_tasks()
    assert len(tasks) == 40 and len(unseen) == 8 and set(unseen) <= set(tasks.values())
    assert {t: tasks[t - 100] for t in p32} == p32
    assert sorted(p32.values()) == sorted(set(tasks.values()) - set(unseen))
    dropped = sorted(set(splits["text_train_task_indices"]) - set(off))
    assert dropped == [1, 5, 10, 17]
    print(f"dropped from b0's 36: {[(i, tasks[i]) for i in dropped]}")
    # the same episodes and samples as b0 on these 32 tasks
    assert set(ds32.episodes) == {k for k in ds36.episodes if k[0] in p32}
    assert set(map(tuple, ds32.index.tolist())) == {tuple(x) for x in ds36.index.tolist() if x[0] in p32}
    pos36 = {tuple(x): i for i, x in enumerate(ds36.index.tolist())}
    for i in (0, 1, 4321, len(ds32) // 2, len(ds32) - 1):
        a, b = ds32[i], ds36[pos36[tuple(ds32.index[i].tolist())]]
        assert set(a) == set(b) == {"image", "image_mask", "tokens", "token_mask", "actions"}
        for k in ("tokens", "token_mask", "actions"):
            _same(a[k], b[k], f"sample {i} {k}")
        for cam in CAMERAS:
            _same(a["image"][cam], b["image"][cam], f"sample {i} image {cam}")
    # norm stats: the same file (B0's 36-task quantile stats, not recomputed)
    b0 = _config.get_config("b0")
    assert c.norm_stats_dir == b0.norm_stats_dir == f"{_config.CF_ROOT}/data"
    f = pathlib.Path(c.norm_stats_dir) / "norm_stats.json"
    print(f"norm stats {f} sha256 {hashlib.sha256(f.read_bytes()).hexdigest()}")
    n32, n36 = ds32.transform.norm_stats, ds36.transform.norm_stats
    assert n32.keys() == n36.keys() == {"state", "actions"}
    for k in n32:
        assert n32[k].keys() == n36[k].keys()
        for kk in n32[k]:
            _same(n32[k][kk], n36[k][kk], f"norm stats {k}/{kk}")
    a32, a36 = loaders["pc_b0_32"][0].data_config(), loaders["b0"][0].data_config()  # saved as checkpoint assets
    assert a32.asset_id == a36.asset_id == "libero4" and a32.norm_stats.keys() == a36.norm_stats.keys()
    for k in a32.norm_stats:
        for kk in ("mean", "std", "q01", "q99"):
            _same(getattr(a32.norm_stats[k], kk), getattr(a36.norm_stats[k], kk), f"assets norm stats {k}/{kk}")


def _dummy(cfg: _config.TrainConfig) -> _config.TrainConfig:
    """The config with dummy Gemma sizes (real SigLIP) and random init (init_params None)."""
    return dataclasses.replace(cfg, init_params=None,
                               model=dataclasses.replace(cfg.model, paligemma_variant="dummy", action_expert_variant="dummy"))


def test_step0_same_loss(train_loaders):
    """b0 and pc_b0_32 (dummy sizes, the same fixed random parameters from the training init with seed 42) on the same batch
    of training frames: train.train_step gives bitwise the same loss, gradient norm and updated parameters / optimizer
    state (the noise and the time come from the same rng)."""
    ds32, ds36 = train_loaders["pc_b0_32"][1], train_loaders["b0"][1]
    pos36 = {tuple(x): i for i, x in enumerate(ds36.index.tolist())}
    picks = [0, 5000, 100_000, len(ds32) - 1]
    items32 = [ds32[i] for i in picks]
    items36 = [ds36[pos36[tuple(ds32.index[i].tolist())]] for i in picks]
    batches = [jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *it) for it in (items32, items36)]
    for x, y in zip(jax.tree.leaves(batches[0]), jax.tree.leaves(batches[1])):
        _same(x, y, "batch")
    mesh = sharding.make_mesh(1)
    res = {}
    for name, batch in zip(("pc_b0_32", "b0"), batches):
        cfg = _dummy(_config.get_config(name))
        train_rng, init_rng = jax.random.split(jax.random.key(cfg.seed))
        state, _ = _train.init_train_state(cfg, init_rng, mesh, resume=False)
        params0 = _flat(state.params.to_pure_dict())
        with sharding.set_mesh(mesh):
            new_state, info = jax.jit(functools.partial(_train.train_step, cfg))(
                train_rng, state, (CFObservation.from_dict(batch), batch["actions"]))
        res[name] = (params0, jax.device_get(info), _flat(new_state.params.to_pure_dict()),
                     jax.tree.leaves(new_state.opt_state))
    (p0a, ia, pa, oa), (p0b, ib, pb, ob) = res["pc_b0_32"], res["b0"]
    assert p0a.keys() == p0b.keys()
    for k in p0a:
        _same(p0a[k], p0b[k], f"initial parameter {k}")
    for k in ("loss", "grad_norm", "param_norm"):
        _same(ia[k], ib[k], k)
    for k in pa:
        _same(pa[k], pb[k], f"updated parameter {k}")
    assert len(oa) == len(ob)
    for x, y in zip(oa, ob):
        _same(x, y, "optimizer state")
    changed = sum(not np.array_equal(np.asarray(pa[k]), np.asarray(p0a[k])) for k in pa)
    print(f"\nstep 0 (dummy sizes, {len(pa)} arrays): loss {float(ia['loss']):.6f} (bitwise equal), grad_norm "
          f"{float(ia['grad_norm']):.6f}, {changed} arrays updated, updated parameters and optimizer state bitwise equal")
    assert np.isfinite(ia["loss"]) and changed > 0


class _StubModel:
    """Stands in for the loaded checkpoint: sample_actions records the observation and returns zeros."""

    def __init__(self, action_dim=32, horizon=50):
        self.seen = []
        self.shape = (horizon, action_dim)

    def sample_actions(self, rng, obs, *, num_steps=10, cache=None):
        self.seen.append(obs)
        return jnp.zeros((obs.tokens.shape[0], *self.shape))

    def demo_cache(self, obs):
        raise AssertionError("no demo")


@pytest.fixture
def stub(monkeypatch):
    holder = {}

    def load(self, params):
        holder["m"] = _StubModel(self.action_dim, self.action_horizon)
        return holder["m"]

    monkeypatch.setattr(_policy._model, "restore_params", lambda *a, **k: None)
    monkeypatch.setattr(_cfmodel.ContextFlowConfig, "load", load)
    monkeypatch.setattr(_policy.nnx_utils, "module_jit", lambda f: f)
    return holder


def _frame(cfg, i):
    from libero_icl.episodes import list_episodes

    ep = list_episodes(cfg.data_dir, cfg.train_task_ids()[i: i + 1])[3]
    s = ep.length // 3
    return ep, s, (np.asarray(ep.load("top_image")[s]), np.asarray(ep.load("wrist_image")[s]),
                   np.asarray(ep.load("state")[s]), ep.prompt)


def test_policy_inputs_equal_training_inputs_pc_b0_32(stub):
    """--policy contextflow --config pc_b0_32: for training frames (one of them of the butter task, libero_object 6), the
    observation the policy gives the model is the training sample of that frame (images, prompt tokens with the
    discretised state, mask; no continuous state), and the same as the b0 policy's; --instruction butter gives the butter
    task's training prompt."""
    from libero_icl.eval_libero import BUTTER_INSTRUCTION, instruction_for

    cfg = _config.get_config("pc_b0_32")
    norm = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    tf = _data.CFTransform(norm, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    pol = _policy.ContextFlowPolicy("pc_b0_32", "/nonexistent")
    m_pol = stub["m"]  # each load makes a new stub model
    ref = _policy.ContextFlowPolicy("b0", "/nonexistent")
    m_ref = stub["m"]
    assert m_pol is not m_ref
    butter_task = 100 + 27  # LeRobot task_index 27 = libero_object 6
    picks = (0, 9, cfg.train_task_ids().index(butter_task), 25)
    seen_tasks = []
    for i in picks:
        ep, s, (img, wrist, state, prompt) = _frame(cfg, i)
        seen_tasks.append(ep.task_id)
        ds = _data.CFDataset(cfg.data_dir, [ep.task_id], cfg.model.action_horizon, tf, use_demo=False)
        j = int(np.nonzero((ds.index[:, 1] == ep.ep) & (ds.index[:, 2] == s))[0][0])
        item = ds[j]
        assert "state" not in item
        if ep.task_id == butter_task:
            assert prompt == BUTTER_INSTRUCTION == instruction_for("butter", "x")
        actions, _ = pol.infer(img, wrist, state, prompt)
        assert actions.shape == (50, 7)
        obs = m_pol.seen[-1]
        assert obs.state is None
        for k, v in (("tokens", obs.tokens), ("token_mask", obs.token_mask)):
            _same(np.asarray(v)[0], item[k], f"pc_b0_32 {k}")
        for c in CAMERAS:
            _same(np.asarray(obs.images[c])[0], item["image"][c], f"pc_b0_32 image {c}")
            assert bool(np.asarray(obs.image_masks[c])[0])
        assert pol.prompts_seen[prompt] >= 1
        ref.infer(img, wrist, state, prompt)
        o_ref = m_ref.seen[-1]
        assert o_ref is not obs and o_ref.state is None
        for k in ("tokens", "token_mask"):
            _same(getattr(obs, k), getattr(o_ref, k), f"pc_b0_32 vs b0 policy {k}")
        for c in CAMERAS:
            _same(obs.images[c], o_ref.images[c], f"pc_b0_32 vs b0 policy image {c}")
    assert butter_task in seen_tasks
    print(f"\npolicy inputs of pc_b0_32 = training samples for frames of tasks {seen_tasks}")


def test_checkpoint_loads_with_pc_b0_32():
    """--policy contextflow --config pc_b0_32 loads a checkpoint of this model (B0's step 29999, same architecture, read
    only): every parameter is restored, and on a training frame it gives the same actions as --config b0 on the same
    checkpoint (bitwise), finite, (50, 7)."""
    ckpt = f"{_config.CF_ROOT}/outputs/checkpoints/b0/run/29999"
    cfg = _config.get_config("pc_b0_32")
    saved = _flat(_model.restore_params(f"{ckpt}/params", restore_type=np.ndarray))
    shapes = _flat(nnx.state(nnx.eval_shape(cfg.model.create, jax.random.key(0))).to_pure_dict())
    assert saved.keys() == shapes.keys() and all(tuple(saved[k].shape) == tuple(shapes[k].shape) for k in saved)
    del saved
    _, _, raw = _frame(cfg, cfg.train_task_ids().index(127))
    out = {}
    for name in ("pc_b0_32", "b0"):
        pol = _policy.ContextFlowPolicy(name, ckpt)
        out[name], _ = pol.infer(*raw)
        del pol
    a, b = out["pc_b0_32"], out["b0"]
    print(f"\ncheckpoint {ckpt} with --config pc_b0_32: {len(shapes)} arrays restored; actions {a.shape}, "
          f"|a| max {np.abs(a).max():.4f}, bitwise equal to --config b0: {np.array_equal(a, b)}")
    assert a.shape == (50, 7) and np.isfinite(a).all()
    _same(a, b, "actions pc_b0_32 vs b0 on the same checkpoint")

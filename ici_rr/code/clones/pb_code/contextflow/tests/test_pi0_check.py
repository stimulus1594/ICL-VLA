"""pi0_check unit tests (GOAL.md 4.2 / 4.3; CPU). The pi0 path of ContextFlow (pi05=False) against openpi's pi0.Pi0,
tokenisation, the pc_b36 / pc_b32 configs, the policy, and B0 against the code before pi0_check (ce84a63). Run:

  source pi0_check/B/env.sh; cd pi0_check/B/code
  JAX_PLATFORMS=cpu python -m pytest -p no:cacheprovider -s contextflow/tests/test_pi0_check.py

test_pi0_base_loads_completely loads the real pi0_base weights (12 GB) and runs the training init on CPU; test_b0_unchanged
builds the real-size b0 model twice. test_official_fork_sample_actions runs cf_official's pi0.Pi0 in another process
(cf_official/tools/fallback_env, only read).
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import subprocess
import sys
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from contextflow import config as _config
from contextflow import data as _data
from contextflow import model as _cfmodel
from contextflow import policy as _policy
from contextflow.model import CAMERAS, CFObservation, ContextFlowConfig
from openpi.models import model as _model
from openpi.models import pi0
from openpi.models import pi0_config

BASE_COMMIT = "ce84a63"  # contextflow branch before pi0_check
REPO = pathlib.Path(__file__).resolve().parents[2]
LEROBOT = pathlib.Path("/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot")
OFFICIAL_PY = "/high_perf_store3/users/fuhu/zero-wam/cf_official/tools/fallback_env/bin/python"
OFFICIAL_SRC = "/high_perf_store3/users/fuhu/zero-wam/cf_official/code_official/src"
B, H = 2, 50
TOL = 1e-5  # GOAL.md 4.2: float32, max abs difference


def _pi0_cfgs(**kw):
    """(ours, openpi's) with dummy Gemma sizes (real SigLIP), float32."""
    ours = ContextFlowConfig(pi05=False, use_demo=False, continuous_state=True, discrete_state_input=False,
                             paligemma_variant="dummy", action_expert_variant="dummy", freeze_siglip=False,
                             max_token_len=48, action_horizon=H, dtype="float32", **kw)
    ref = pi0_config.Pi0Config(pi05=False, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=H,
                               max_token_len=48, dtype="float32")
    return ours, ref


def _flat(tree) -> dict:
    return traverse_util.flatten_dict(tree, sep="/")


def _load(model, params: dict):
    graphdef, state = nnx.split(model)
    state.replace_by_pure_dict(params)
    return nnx.merge(graphdef, state)


class _Capture:
    """Wraps a Linear and keeps its outputs (eager mode only; a plain object, not an nnx Module)."""

    def __init__(self, lin):
        self.lin = lin
        self.out = []

    def __call__(self, x):
        y = self.lin(x)
        self.out.append(y)
        return y


def _inputs(seed=0, prompts=("pick up the milk and place it in the basket",
                             "pick up the black bowl next to the plate and place it on the plate")):
    """Raw batch: uint8 images of both cameras, pi0 prompt tokens, normalised state padded to 32, actions padded to 32."""
    from openpi.models import tokenizer as _tokenizer

    r = np.random.default_rng(seed)
    tok = _tokenizer.PaligemmaTokenizer(48)
    t = [tok.tokenize(p, None) for p in prompts]
    state = np.zeros((B, 32), np.float32)
    state[:, :8] = r.uniform(-1, 1, (B, 8))
    actions = np.zeros((B, H, 32), np.float32)
    actions[..., :7] = r.uniform(-1, 1, (B, H, 7))
    return {"image": {c: r.integers(0, 256, (B, 224, 224, 3), dtype=np.uint8) for c in CAMERAS},
            "tokens": np.stack([x[0] for x in t]).astype(np.int32), "token_mask": np.stack([x[1] for x in t]),
            "state": state, "actions": actions}


def _ours_obs(x) -> CFObservation:
    return CFObservation.from_dict(jax.tree.map(jnp.asarray, {
        "image": x["image"], "image_mask": {c: np.ones(B, bool) for c in CAMERAS}, "tokens": x["tokens"],
        "token_mask": x["token_mask"], "state": x["state"]}))


def _openpi_obs(x) -> _model.Observation:
    """openpi's LIBERO input for pi0 (libero_policy.LiberoInputs): base and left wrist, right wrist zeros and masked."""
    d = {"image": {"base_0_rgb": x["image"]["base_0_rgb"], "left_wrist_0_rgb": x["image"]["left_wrist_0_rgb"],
                   "right_wrist_0_rgb": np.zeros_like(x["image"]["base_0_rgb"])},
         "image_mask": {"base_0_rgb": np.ones(B, bool), "left_wrist_0_rgb": np.ones(B, bool),
                        "right_wrist_0_rgb": np.zeros(B, bool)},
         "state": x["state"], "tokenized_prompt": x["tokens"], "tokenized_prompt_mask": x["token_mask"]}
    return _model.Observation.from_dict(jax.tree.map(jnp.asarray, d))


def _randomize_zeros(params: dict, seed: int = 0) -> dict:
    """Random values (std 0.1) for the parameters that a fresh init leaves at zero (biases, RMSNorm scales, and the
    SigLIP head, which would otherwise make the image tokens zero), so that every parameter takes part in the tests."""
    r = np.random.default_rng(seed)
    flat = _flat(params)
    for k, v in flat.items():
        if not np.any(np.asarray(v)):
            flat[k] = jnp.asarray(r.normal(size=v.shape) * 0.1, v.dtype)
    return traverse_util.unflatten_dict(flat, sep="/")


@pytest.fixture(scope="module")
def pair():
    """openpi pi0.Pi0 (random init, seed 0, zero-initialised parameters randomised) and our pi0 path with exactly its
    parameters."""
    ours_cfg, ref_cfg = _pi0_cfgs()
    ref = ref_cfg.create(jax.random.key(0))
    ref_params = _randomize_zeros(nnx.state(ref).to_pure_dict())
    ref = _load(ref, ref_params)
    ours = ours_cfg.create(jax.random.key(1))
    a = {k: v.shape for k, v in _flat(nnx.state(ours).to_pure_dict()).items()}
    b = {k: v.shape for k, v in _flat(ref_params).items()}
    assert a == b, f"parameter trees differ: only ours {sorted(set(a) - set(b))}, only openpi {sorted(set(b) - set(a))}"
    return _load(ours, ref_params), ref, ref_params


def test_pi0_equivalence(pair):
    """Same parameters, inputs, noise and time: compute_loss (first 7 dims, and all 32 with loss_dims=32), the velocity
    v_t, and sample_actions (10 steps) of our pi0 path equal openpi's pi0.Pi0(pi05=False), float32, max diff < 1e-5."""
    ours, ref, ref_params = pair
    x = _inputs()
    oo, ro = _ours_obs(x), _openpi_obs(x)
    actions = jnp.asarray(x["actions"])
    rng = jax.random.key(5)
    # velocity: capture action_out_proj of both models
    ours.action_out_proj, ref.action_out_proj = _Capture(ours.action_out_proj), _Capture(ref.action_out_proj)
    try:
        l_ours7 = ours.compute_loss(rng, oo, actions, train=False)
        l_ref32 = ref.compute_loss(rng, ro, actions, train=False)
        v_ours, v_ref = ours.action_out_proj.out[-1], ref.action_out_proj.out[-1]
    finally:
        ours.action_out_proj, ref.action_out_proj = ours.action_out_proj.lin, ref.action_out_proj.lin
    _, noise_rng, _ = jax.random.split(rng, 3)
    u_t = jax.random.normal(noise_rng, actions.shape) - actions  # openpi's target, same rng split
    np.testing.assert_allclose(np.asarray(jnp.mean(jnp.square(v_ref - u_t), -1)), np.asarray(l_ref32), rtol=1e-6, atol=1e-7)
    l_ref7 = jnp.mean(jnp.square(v_ref - u_t)[..., :7], axis=-1)
    ours32 = _load(_pi0_cfgs(loss_dims=32)[0].create(jax.random.key(2)), ref_params)
    l_ours32 = ours32.compute_loss(rng, oo, actions, train=False)
    noise = jax.random.normal(jax.random.key(3), (B, H, 32))
    a_ours = ours.sample_actions(jax.random.key(4), oo, num_steps=10, noise=noise)
    a_ref = ref.sample_actions(jax.random.key(4), ro, num_steps=10, noise=noise)
    diffs = {"v_t": float(jnp.abs(v_ours - v_ref).max()), "loss_7dims": float(jnp.abs(l_ours7 - l_ref7).max()),
             "loss_32dims": float(jnp.abs(l_ours32 - l_ref32).max()), "sample_actions": float(jnp.abs(a_ours - a_ref).max())}
    scale = {"v_t": float(jnp.abs(v_ref).max()), "loss_7dims": float(jnp.abs(l_ref7).max()),
             "sample_actions": float(jnp.abs(a_ref).max())}
    print(f"\npi0 equivalence, max abs diff: {diffs} (max abs value {scale})")
    assert l_ours7.shape == (B, H) and a_ours.shape == (B, H, 32)
    assert all(v < TOL for v in diffs.values()), diffs
    # not trivially equal: the state, the base image and the prompt all change the actions
    x2 = dict(x, state=x["state"] * 0.0)
    x3 = dict(x, image=dict(x["image"], base_0_rgb=255 - x["image"]["base_0_rgb"]))
    x4 = dict(x, **{k: v for k, v in _inputs(prompts=("pick up the butter and place it in the basket", "")).items()
                    if k in ("tokens", "token_mask")})
    for xx in (x2, x3, x4):
        b = ours.sample_actions(jax.random.key(4), _ours_obs(xx), num_steps=10, noise=noise)
        assert float(jnp.abs(b - a_ours).max()) > 1e-4


def test_pi0_attention_and_tokens(pair):
    """The suffix of our pi0 path is [state token, 50 action tokens]: the prefix never sees it, the state token does not
    see the actions, the actions see the prefix, the state and each other (openpi's embed_suffix)."""
    ours, ref, _ = pair
    x = _inputs()
    oo = _ours_obs(x)
    images = ours._current_images(None, oo, train=False)
    p_tok, p_mask, p_ar = ours.prefix(oo, images)
    s_tok, s_mask, s_ar, adarms = ours._embed_actions(jnp.zeros((B, H, 32)), jnp.full((B,), 0.5), oo.state)
    assert adarms is None and s_tok.shape == (B, 1 + H, 64) and p_tok.shape[1] == 2 * 256 + 48
    m = np.asarray(pi0.make_attn_mask(jnp.concatenate([p_mask, s_mask], 1), jnp.concatenate([p_ar, s_ar])))[0]
    n = p_tok.shape[1]
    valid = np.asarray(p_mask)[0]
    pre, st, act = slice(0, n), slice(n, n + 1), slice(n + 1, n + 1 + H)
    assert not m[pre, st].any() and not m[pre, act].any()
    assert not m[st, act].any() and m[st, pre][:, valid].all() and m[st, st].all()
    assert m[act, pre][:, valid].all() and m[act, st].all() and m[act, act].all()
    assert not m[:, pre][:, ~valid].any()
    # same as openpi's suffix
    ro = _openpi_obs(x)
    r_tok, r_mask, r_ar, r_adarms = ref.embed_suffix(ro, jnp.zeros((B, H, 32)), jnp.full((B,), 0.5))
    assert r_adarms is None and np.array_equal(np.asarray(r_ar), np.asarray(s_ar))
    np.testing.assert_allclose(np.asarray(s_tok), np.asarray(r_tok), atol=1e-6)


def _libero_languages() -> dict[str, str]:
    from libero.libero import benchmark

    out = {}
    for suite in ("libero_10", "libero_goal", "libero_object", "libero_spatial"):
        s = benchmark.get_benchmark_dict()[suite]()
        for i in range(s.n_tasks):
            out[f"{suite}/{i}"] = s.get_task(i).language
    return out


def test_tokenizer_matches_openpi_pi0():
    """The 40 LIBERO instructions as our training data (libero4) and the eval loop (LIBERO task.language) give them, and
    the butter / empty prompts of GOAL.md 5: the tokens and masks of pc_b36's CFTransform equal openpi's pi0
    TokenizePrompt(PaligemmaTokenizer(48)) of the LeRobot instruction; no prompt is truncated."""
    from libero_icl.episodes import list_episodes
    from openpi import transforms as _transforms
    from openpi.models import tokenizer as _tokenizer

    cfg = _config.get_config("pc_b36")
    norm = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    tf = _data.CFTransform(norm, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
    ref = _transforms.TokenizePrompt(_tokenizer.PaligemmaTokenizer(48), discrete_state_input=False)
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in (LEROBOT / "meta/tasks.jsonl").read_text().splitlines()}
    suite_map = json.load(open(f"{cfg.data_dir}/suite_map.json"))
    lang = _libero_languages()
    img = np.zeros((224, 224, 3), np.uint8)
    state = np.zeros(8, np.float32)
    lengths = []

    def check(prompt_ours: str, prompt_ref: str):
        out = tf.current(img, img, state, prompt_ours)
        r = ref({"prompt": prompt_ref, "state": state})
        assert out["tokens"].dtype == np.int32 and out["tokens"].shape == (48,)
        assert np.array_equal(out["tokens"], r["tokenized_prompt"]) and np.array_equal(out["token_mask"], r["tokenized_prompt_mask"])
        lengths.append(int(out["token_mask"].sum()))
        assert lengths[-1] < 48
        assert out["state"].shape == (32,) and not np.any(out["state"][8:])

    assert len(tasks) == 40
    for o in suite_map:
        ti = o["task_index"]
        train_prompt = list_episodes(cfg.data_dir, [100 + ti])[0].prompt
        assert train_prompt == tasks[ti] == lang[f"{o['suite']}/{o['suite_task_id']}"]
        check(train_prompt, tasks[ti])
    from libero_icl.eval_libero import BUTTER_INSTRUCTION, instruction_for

    assert BUTTER_INSTRUCTION == tasks[27] == lang["libero_object/6"]
    check(instruction_for("butter", "x"), tasks[27])
    check(instruction_for("empty", "x"), "")
    print(f"\n42 prompts, valid tokens {min(lengths)}-{max(lengths)} of 48")


def test_pc_configs():
    """pc_b36 / pc_b32: B0's recipe, pi0 model, pi0_base, the 36 / official 32 training tasks from pi0_check/B/data."""
    b0, b36, b32 = (_config.get_config(n) for n in ("b0", "pc_b36", "pc_b32"))
    for c in (b36, b32):
        m = c.model
        assert (m.pi05, m.use_demo, m.continuous_state, m.discrete_state_input, m.max_token_len) == (False, False, True, False, 48)
        assert (m.loss_dims, m.action_horizon, m.action_dim, m.action_expert_variant, m.paligemma_variant, m.freeze_siglip,
                m.dtype) == (7, 50, 32, "gemma_300m", "gemma_2b", False, "bfloat16")
        assert m.get_freeze_filter() is nnx.Nothing
        assert c.init_params == "/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params"
        assert c.splits_path == f"{_config.PB_ROOT}/data/splits.json"
        assert c.checkpoint_dir == pathlib.Path(f"{_config.PB_ROOT}/outputs/checkpoints/{c.name}/run").resolve()
        same = ("data_dir", "norm_stats_dir", "asset_id", "exp_name", "batch_size", "num_train_steps", "lr_schedule",
                "optimizer", "ema_decay", "fsdp_devices", "seed", "num_workers", "log_interval", "save_interval",
                "keep_period", "overwrite", "resume", "task_limit", "b1_task")
        assert {k: getattr(c, k) for k in same} == {k: getattr(b0, k) for k in same}
        # the model differs from B0's only in the pi0 fields
        d0, d1 = dataclasses.asdict(b0.model), dataclasses.asdict(m)
        assert {k for k in d0 if d0[k] != d1[k]} == {"pi05", "continuous_state", "discrete_state_input", "max_token_len"}
    assert b36.train_task_ids() == b0.train_task_ids()
    splits = json.load(open(b32.splits_path))
    off = splits["official32_train_task_indices"]
    assert b32.train_task_ids() == [100 + i for i in off] and len(off) == 32
    assert sorted(set(splits["text_train_task_indices"]) - set(off)) == [1, 5, 10, 17]
    assert b32.norm_stats_dir == b36.norm_stats_dir == b0.norm_stats_dir == f"{_config.CF_ROOT}/data"


def _module_from_commit(name: str, path: str, replace: dict[str, str] | None = None):
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:{path}"], capture_output=True, text=True,
                         check=True).stdout
    for a, b in (replace or {}).items():
        assert a in src
        src = src.replace(a, b)
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(src, f"{BASE_COMMIT}:{path}", "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def old():
    """contextflow/{model,data,config,policy}.py as of ce84a63, imported as separate modules that use each other."""
    m = _module_from_commit("cf_ce84a63_model", "contextflow/model.py")
    d = _module_from_commit("cf_ce84a63_data", "contextflow/data.py")
    c = _module_from_commit("cf_ce84a63_config", "contextflow/config.py",
                            {"from contextflow.model import ContextFlowConfig": "from cf_ce84a63_model import ContextFlowConfig"})
    p = _module_from_commit("cf_ce84a63_policy", "contextflow/policy.py", {
        "from contextflow import config as _config": "import cf_ce84a63_config as _config",
        "from contextflow import data as _data": "import cf_ce84a63_data as _data",
        "from contextflow.model import CFObservation": "from cf_ce84a63_model import CFObservation"})
    return types.SimpleNamespace(model=m, data=d, config=c, policy=p)


def _same(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), what


def test_b0_unchanged(old):
    """b0: config, real-size model (parameters), training inputs (dataset items), eval inputs (policy), loss with
    augmentation and sample_actions are bitwise those of ce84a63."""
    new_c, old_c = _config.get_config("b0"), old.config.get_config("b0")
    assert dataclasses.asdict(new_c.model) == dataclasses.asdict(old_c.model)
    for f in dataclasses.fields(old_c):  # model: compared above (the two ContextFlowConfig classes differ)
        if f.name not in ("model", "checkpoint_base_dir"):  # pi0_check writes under pi0_check/B (output path only)
            assert getattr(new_c, f.name) == getattr(old_c, f.name), f.name
    assert new_c.splits_path == f"{_config.CF_ROOT}/data/splits.json" and new_c.train_task_ids() == old_c.train_task_ids()
    # training inputs
    norm_n = _data.load_norm_stats(f"{new_c.norm_stats_dir}/norm_stats.json")
    norm_o = old.data.load_norm_stats(f"{old_c.norm_stats_dir}/norm_stats.json")
    tn = _data.CFTransform(norm_n, new_c.model.max_token_len, new_c.model.action_dim, new_c.model.continuous_state)
    to = old.data.CFTransform(norm_o, old_c.model.max_token_len, old_c.model.action_dim, old_c.model.continuous_state)
    ids = new_c.train_task_ids()[:3]
    dn = _data.CFDataset(new_c.data_dir, ids, new_c.model.action_horizon, tn, use_demo=False)
    do = old.data.CFDataset(old_c.data_dir, ids, old_c.model.action_horizon, to, use_demo=False)
    assert len(dn) == len(do)
    items = []
    for i in (0, 17, len(dn) // 2, len(dn) - 1):
        a, b = dn[i], do[i]
        assert set(a) == set(b) == {"image", "image_mask", "tokens", "token_mask", "actions"}
        for k in ("tokens", "token_mask", "actions"):
            _same(a[k], b[k], f"item {i} {k}")
        for c in CAMERAS:
            _same(a["image"][c], b["image"][c], f"item {i} image {c}")
            _same(a["image_mask"][c], b["image_mask"][c], f"item {i} mask {c}")
        items.append(a)
    # real-size model: identical parameter tree; same parameters -> bitwise loss and actions
    new_m = new_c.model.create(jax.random.key(0))
    params = nnx.state(new_m).to_pure_dict()
    old_shape = nnx.eval_shape(old_c.model.create, jax.random.key(0))
    assert {k: (v.shape, v.dtype) for k, v in _flat(nnx.state(old_shape).to_pure_dict()).items()} == \
        {k: (v.shape, v.dtype) for k, v in _flat(params).items()}
    old_m = _load(old_shape, params)
    batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *items[:2])
    on, oo_ = CFObservation.from_dict(batch), old.model.CFObservation.from_dict(batch)
    rng = jax.random.key(7)
    ln = new_m.compute_loss(rng, on, batch["actions"], train=True)
    lo = old_m.compute_loss(rng, oo_, batch["actions"], train=True)
    _same(ln, lo, "b0 loss (train=True)")
    an = new_m.sample_actions(rng, on, num_steps=10)
    ao = old_m.sample_actions(rng, oo_, num_steps=10)
    _same(an, ao, "b0 sample_actions")
    print(f"\nb0 bitwise equal to {BASE_COMMIT}: loss {np.asarray(ln).mean():.6f}, |actions| max {float(jnp.abs(an).max()):.4f}")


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
def stub(monkeypatch, old):
    holder = {}

    def load(self, params):
        holder["m"] = _StubModel(self.action_dim, self.action_horizon)
        return holder["m"]

    monkeypatch.setattr(_model, "restore_params", lambda *a, **k: None)
    monkeypatch.setattr(_policy._model, "restore_params", lambda *a, **k: None)
    monkeypatch.setattr(_cfmodel.ContextFlowConfig, "load", load)
    monkeypatch.setattr(old.model.ContextFlowConfig, "load", load)
    monkeypatch.setattr(_policy.nnx_utils, "module_jit", lambda f: f)
    monkeypatch.setattr(old.policy.nnx_utils, "module_jit", lambda f: f)
    return holder


def _frame(cfg, i):
    from libero_icl.episodes import list_episodes

    ep = list_episodes(cfg.data_dir, cfg.train_task_ids()[i: i + 1])[3]
    s = ep.length // 3
    return ep, s, (np.asarray(ep.load("top_image")[s]), np.asarray(ep.load("wrist_image")[s]),
                   np.asarray(ep.load("state")[s]), ep.prompt)


def test_policy_inputs_equal_training_inputs(stub, old):
    """--policy contextflow --config pc_b36 / pc_b32: for a training frame, the observation the policy gives the model is
    the training sample of that frame (images, prompt tokens and mask, continuous state). For b0 the policy's input is
    bitwise that of the ce84a63 policy, and --instruction true leaves the prompt alone."""
    for name in ("pc_b36", "pc_b32"):
        cfg = _config.get_config(name)
        norm = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
        tf = _data.CFTransform(norm, cfg.model.max_token_len, cfg.model.action_dim, cfg.model.continuous_state)
        pol = _policy.ContextFlowPolicy(name, "/nonexistent")
        for i in (0, 9, 25):
            ep, s, (img, wrist, state, prompt) = _frame(cfg, i)
            ds = _data.CFDataset(cfg.data_dir, [ep.task_id], cfg.model.action_horizon, tf, use_demo=False)
            j = int(np.nonzero((ds.index[:, 1] == ep.ep) & (ds.index[:, 2] == s))[0][0])
            item = ds[j]
            actions, _ = pol.infer(img, wrist, state, prompt)
            assert actions.shape == (50, 7)
            obs = stub["m"].seen[-1]
            for k, v in (("tokens", obs.tokens), ("token_mask", obs.token_mask), ("state", obs.state)):
                _same(np.asarray(v)[0], item[k], f"{name} {k}")
            for c in CAMERAS:
                _same(np.asarray(obs.images[c])[0], item["image"][c], f"{name} image {c}")
                assert bool(np.asarray(obs.image_masks[c])[0])
            assert pol.prompts_seen[prompt] >= 1
    # b0: new policy == ce84a63 policy
    cfg = _config.get_config("b0")
    new_p = _policy.ContextFlowPolicy("b0", "/nonexistent")
    _, _, raw = _frame(cfg, 4)
    new_p.infer(*raw)
    a = stub["m"].seen[-1]
    old_p = old.policy.ContextFlowPolicy("b0", "/nonexistent")
    old_p.infer(*raw)
    b = stub["m"].seen[-1]
    assert a is not b and a.state is None and b.state is None
    for k in ("tokens", "token_mask"):
        _same(getattr(a, k), getattr(b, k), f"b0 policy {k}")
    for c in CAMERAS:
        _same(a.images[c], b.images[c], f"b0 policy image {c}")


def test_debug_pi0_train_save_reload_policy(tmp_path):
    """The training loop runs the pi0 path (debug_pc: dummy sizes, 3 steps), saves, and ContextFlowPolicy loads the
    checkpoint and returns finite actions for a real training frame."""
    from contextflow import train as _train

    cfg = dataclasses.replace(_config.get_config("debug_pc"), checkpoint_base_dir=str(tmp_path), exp_name="t",
                              num_train_steps=3, save_interval=2)
    _train.main(cfg)
    ckpt = tmp_path / "debug_pc" / "t"
    steps = sorted(int(p.name) for p in ckpt.iterdir() if p.name.isdigit())
    assert steps and steps[-1] == 2, steps
    pol = _policy.ContextFlowPolicy("debug_pc", str(ckpt / "2"))
    _, _, raw = _frame(_config.get_config("pc_b36"), 0)
    actions, _ = pol.infer(*raw)
    assert actions.shape == (5, 7) and np.isfinite(actions).all()


def test_pi0_base_loads_completely():
    """pc_b36 from pi0_base (real weights, CPU): the model's parameter names and shapes are exactly pi0_base's, and the
    training init (train.init_train_state, as in training) gives every parameter pi0_base's value: nothing is left at its
    random initialisation and every pi0_base parameter is used."""
    from contextflow import train as _train
    from openpi.training import sharding

    cfg = _config.get_config("pc_b36")
    ckpt = _flat(_model.restore_params(cfg.init_params, restore_type=np.ndarray))
    shapes = _flat(nnx.state(nnx.eval_shape(cfg.model.create, jax.random.key(0))).to_pure_dict())
    only_model = sorted(set(shapes) - set(ckpt))
    only_ckpt = sorted(set(ckpt) - set(shapes))
    shape_diff = sorted(k for k in set(shapes) & set(ckpt) if tuple(shapes[k].shape) != tuple(ckpt[k].shape))
    n = sum(int(np.prod(v.shape)) for v in ckpt.values())
    print(f"\npi0_base: {len(ckpt)} arrays, {n / 1e9:.3f}B parameters; model: {len(shapes)} arrays; only in the model "
          f"{only_model}; only in pi0_base {only_ckpt}; shape differences {shape_diff}")
    assert not only_model and not only_ckpt and not shape_diff
    mesh = sharding.make_mesh(1)
    state, _ = _train.init_train_state(cfg, jax.random.split(jax.random.key(cfg.seed))[1], mesh, resume=False)
    params = _flat(state.params.to_pure_dict())
    assert set(params) == set(ckpt)
    bad = [k for k, v in params.items() if not np.array_equal(np.asarray(v), ckpt[k].astype(np.asarray(v).dtype))]
    dtypes = sorted({str(np.asarray(v).dtype) for v in params.values()})
    print(f"training init: {len(params)} arrays ({dtypes}), {len(bad)} differ from pi0_base: {bad[:5]}")
    assert not bad


def test_official_fork_sample_actions(pair, tmp_path):
    """Optional check of GOAL.md 4.2: the same parameters in cf_official's pi0.Pi0 (code_official, its own environment
    tools/fallback_env, another process) give the same sample_actions (its sample_actions draws the noise from the rng,
    as ours does without noise)."""
    ours, _, ref_params = pair
    x = _inputs(seed=3)
    rng = jax.random.key(11)
    a_ours = np.asarray(ours.sample_actions(rng, _ours_obs(x), num_steps=10))
    flat = {k: np.asarray(v) for k, v in _flat(ref_params).items()}
    np.savez(tmp_path / "params.npz", **flat)
    ro = _openpi_obs(x)
    np.savez(tmp_path / "inputs.npz", **{f"image/{k}": np.asarray(v) for k, v in ro.images.items()},
             **{f"image_mask/{k}": np.asarray(v) for k, v in ro.image_masks.items()}, state=np.asarray(ro.state),
             tokenized_prompt=np.asarray(ro.tokenized_prompt), tokenized_prompt_mask=np.asarray(ro.tokenized_prompt_mask),
             rng=np.asarray(jax.random.key_data(rng)))
    pb = pathlib.Path(os.environ.get("PB_ROOT", "/high_perf_store3/users/fuhu/zero-wam/pi0_check/B"))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env.update(PYTHONPATH=f"{OFFICIAL_SRC}:{pb}/lib/pb_site", JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1")
    script = pb / "tests" / "official_pi0_sample.py"
    r = subprocess.run([OFFICIAL_PY, str(script), str(tmp_path)], env=env, capture_output=True, text=True, timeout=3600)
    print(r.stdout[-3000:], r.stderr[-3000:])
    assert r.returncode == 0
    a_off = np.load(tmp_path / "official_actions.npy")
    d = float(np.abs(a_off - a_ours).max())
    print(f"official fork pi0.Pi0 vs ours, sample_actions max abs diff {d:.3e} (max abs value {np.abs(a_off).max():.3f})")
    assert d < TOL

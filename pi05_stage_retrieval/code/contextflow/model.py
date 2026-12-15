"""ContextFlow on pi0.5 (arXiv:2609.06852 re-implemented on openpi's Pi0 with pi05=True).

Sequence layout (one transformer, two experts that share attention):
  [demo tokens (128)]  [current images (2 x 256) + text]  [noisy action chunk (H)]
   context expert       context expert                      action expert (adaRMS, LoRA)
Attention: the demo block is bidirectional and cannot see the current block (so its KV can be cached per episode); the
current block is bidirectional and sees the demo block; the action tokens see the whole prefix and each other.

The demo (one other episode of the same task) is compressed by three Perceiver-style compressors:
  images:  8 frames x 2 cameras, SigLIP tokens (256 per frame) -> 32 tokens per camera (shared weights, 4 layers)
  state:   128 steps -> 32 tokens (2 layers);  actions: 128 steps -> 32 tokens (2 layers)
and projected to the context expert's width (2048): 64 + 32 + 32 = 128 tokens.
The demo frames go through the current-image SigLIP with stop_gradient, or (demo_siglip=True) through a separate SigLIP
`demo_img` that is initialised from pi05_base's SigLIP and trained through the demo path.

use_demo=False gives the plain pi0.5 baseline (B0/B1) with the same input format, action horizon and loss.
"""

from __future__ import annotations

import dataclasses
import re

import augmax
import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
from flax import struct
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import gemma as _gemma
from openpi.models import model as _model
from openpi.models import pi0
from openpi.models import pi0_config
from openpi.models import siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

# A tiny LoRA variant so that the CPU unit tests exercise the same parameter layout as gemma_300m_lora.
_orig_get_config = _gemma.get_config


def _get_config(variant):
    if variant == "dummy_lora":
        from openpi.models import lora

        cfg = _orig_get_config("dummy")
        cfg.lora_configs = {"attn": lora.LoRAConfig(rank=4, alpha=4.0), "ffn": lora.LoRAConfig(rank=4, alpha=4.0)}
        return cfg
    if variant == "gemma_2b_mlp4096":
        # context expert of the paper: Gemma-2B attention (width 2048, shared with the action expert), MLP 4096 (~0.6B)
        cfg = _orig_get_config("gemma_2b")
        cfg.mlp_dim = 4096
        return cfg
    return _orig_get_config(variant)


_gemma.get_config = _get_config

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb")


@struct.dataclass
class CFObservation:
    """Model inputs. Current-observation images are [b, h, w, 3] (uint8 or float in [-1, 1]); the discretized state is
    already part of `tokens` (pi0.5 format). Demo fields are None for the no-demo baseline."""

    images: dict[str, at.Array]
    image_masks: dict[str, at.Array]  # cam -> [b] bool
    tokens: at.Array  # [b, L] int32
    token_mask: at.Array  # [b, L] bool
    demo_images: dict[str, at.Array] | None = None  # cam -> [b, F, h, w, 3]
    demo_state: at.Array | None = None  # [b, T, state_dim] normalized
    demo_actions: at.Array | None = None  # [b, T, 7] normalized
    demo_mask: at.Array | None = None  # [b] bool, False = no demo (all demo tokens masked)
    state: at.Array | None = None  # [b, action_dim] normalized, zero-padded; only with continuous_state (A')
    # pi05_stage_retrieval micro-demonstrations (demo_kind "micro"): demo_images cam -> [b, S, h, w, 3] (start frames),
    # demo_state [b, S, state_dim] (start states), demo_actions [b, S, seg_steps, 7], demo_slot_mask [b, S] bool
    # (False = empty slot: masked in the compressors' cross-attention)
    demo_slot_mask: at.Array | None = None

    @classmethod
    def from_dict(cls, d: dict) -> CFObservation:
        return cls(
            images=d["image"], image_masks=d["image_mask"], tokens=d["tokens"], token_mask=d["token_mask"],
            demo_images=d.get("demo_images"), demo_state=d.get("demo_state"), demo_actions=d.get("demo_actions"),
            demo_mask=d.get("demo_mask"), state=d.get("state"), demo_slot_mask=d.get("demo_slot_mask"),
        )


# ---------------------------------------------------------------------------------------------------------------------
# Perceiver-style compressors


class _MHA(nnx.Module):
    def __init__(self, width: int, heads: int, rngs: nnx.Rngs):
        self.heads = heads
        dt = jnp.bfloat16
        self.q = nnx.Linear(width, width, dtype=dt, rngs=rngs)
        self.k = nnx.Linear(width, width, dtype=dt, rngs=rngs)
        self.v = nnx.Linear(width, width, dtype=dt, rngs=rngs)
        self.o = nnx.Linear(width, width, dtype=dt, rngs=rngs)

    def __call__(self, x, ctx, key_mask=None):
        """key_mask: optional [b, k] bool (False = this input is not attended; psr micro-demonstration slots)."""
        q, k, v = (einops.rearrange(f(t), "b n (h d) -> b n h d", h=self.heads) for f, t in ((self.q, x), (self.k, ctx), (self.v, ctx)))
        logits = jnp.einsum("bqhd,bkhd->bhqk", q * (q.shape[-1] ** -0.5), k, preferred_element_type=jnp.float32)
        if key_mask is not None:
            logits = jnp.where(key_mask[:, None, None, :], logits, jnp.finfo(jnp.float32).min)
        p = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
        return self.o(einops.rearrange(jnp.einsum("bhqk,bkhd->bqhd", p, v), "b q h d -> b q (h d)"))


class _PerceiverLayer(nnx.Module):
    """cross-attention (queries -> inputs) -> self-attention -> MLP, all pre-norm residual."""

    def __init__(self, width: int, heads: int, rngs: nnx.Rngs):
        dt = jnp.bfloat16
        self.ln_q, self.ln_c, self.ln_s, self.ln_m = (nnx.LayerNorm(width, rngs=rngs) for _ in range(4))
        self.cross = _MHA(width, heads, rngs)
        self.self_attn = _MHA(width, heads, rngs)
        self.up = nnx.Linear(width, 4 * width, dtype=dt, rngs=rngs)
        self.down = nnx.Linear(4 * width, width, dtype=dt, rngs=rngs)

    def __call__(self, x, ctx, key_mask=None):
        x = x + self.cross(self.ln_q(x).astype(jnp.bfloat16), ctx, key_mask)
        h = self.ln_s(x).astype(jnp.bfloat16)
        x = x + self.self_attn(h, h)
        return x + self.down(nnx.gelu(self.up(self.ln_m(x).astype(jnp.bfloat16))))


def _resample_pos(table: jax.Array, n: int) -> jax.Array:
    """Learnable temporal embedding [N, w] -> [n, w]; identity for n == N, linear interpolation over normalized time
    otherwise (used for the 'full demo' inference condition)."""
    if table.shape[0] == n:
        return table
    src = jnp.linspace(0.0, table.shape[0] - 1.0, n)
    lo = jnp.floor(src).astype(jnp.int32)
    hi = jnp.minimum(lo + 1, table.shape[0] - 1)
    frac = (src - lo)[:, None]
    return table[lo] * (1 - frac) + table[hi] * frac


class Perceiver(nnx.Module):
    """x [b, T, S, in_dim] (T steps, S tokens per step) -> [b, n_query, out_dim]."""

    def __init__(self, in_dim: int, out_dim: int, width: int, heads: int, layers: int, n_query: int, n_steps: int,
                 num_cams: int, rngs: nnx.Rngs):
        self.in_proj = nnx.Linear(in_dim, width, dtype=jnp.bfloat16, rngs=rngs)
        init = nnx.initializers.normal(0.02)
        self.pos = nnx.Param(init(rngs.params(), (n_steps, width)))
        self.cam = nnx.Param(init(rngs.params(), (num_cams, width)))
        self.query = nnx.Param(init(rngs.params(), (n_query, width)))
        self.layers = {f"l{i}": _PerceiverLayer(width, heads, rngs) for i in range(layers)}  # str keys: '/'-joinable paths
        self.ln_out = nnx.LayerNorm(width, rngs=rngs)
        self.out_proj = nnx.Linear(width, out_dim, dtype=jnp.bfloat16, rngs=rngs)

    def __call__(self, x, cam_ids=None):
        b, t, s, _ = x.shape
        h = self.in_proj(x.astype(jnp.bfloat16)) + _resample_pos(self.pos.value, t)[None, :, None, :].astype(jnp.bfloat16)
        if cam_ids is not None:
            h = h + self.cam.value[cam_ids][:, None, None, :].astype(jnp.bfloat16)
        ctx = h.reshape(b, t * s, -1)
        q = jnp.broadcast_to(self.query.value[None].astype(jnp.bfloat16), (b, *self.query.value.shape))
        for layer in self.layers.values():
            q = layer(q, ctx)
        return self.out_proj(self.ln_out(q).astype(jnp.bfloat16))


class MicroPerceiver(nnx.Module):
    """pi05_stage_retrieval: compressor of S micro-demonstration slots. x [b, S, T, s, in_dim] (S slots = retrieval
    ranks, T steps per slot, s tokens per step) -> [b, n_query, out_dim].

    Every input token gets the embedding of its slot (segment id, `seg` [S, w]) and, for T > 1, of its step inside the
    slot (`step` [T, w], 0 .. T-1): slot 1 step 24 is followed by slot 2 step 0, never by "step 25". Camera embedding as
    in Perceiver. slot_mask [b, S] (False = empty slot) masks the slot's tokens in every cross-attention; a sample
    without any valid slot attends to all (finite values; its tokens are masked by demo_mask in the transformer)."""

    def __init__(self, in_dim: int, out_dim: int, width: int, heads: int, layers: int, n_query: int, n_slots: int,
                 n_steps: int, num_cams: int, rngs: nnx.Rngs):
        self.in_proj = nnx.Linear(in_dim, width, dtype=jnp.bfloat16, rngs=rngs)
        init = nnx.initializers.normal(0.02)
        self.seg = nnx.Param(init(rngs.params(), (n_slots, width)))
        self.step = nnx.Param(init(rngs.params(), (n_steps, width))) if n_steps > 1 else None
        self.cam = nnx.Param(init(rngs.params(), (num_cams, width)))
        self.query = nnx.Param(init(rngs.params(), (n_query, width)))
        self.layers = {f"l{i}": _PerceiverLayer(width, heads, rngs) for i in range(layers)}
        self.ln_out = nnx.LayerNorm(width, rngs=rngs)
        self.out_proj = nnx.Linear(width, out_dim, dtype=jnp.bfloat16, rngs=rngs)

    def __call__(self, x, slot_mask, cam_ids=None):
        b, S, T, s, _ = x.shape
        h = self.in_proj(x.astype(jnp.bfloat16)) + self.seg.value[None, :, None, None, :].astype(jnp.bfloat16)
        if self.step is not None:
            h = h + self.step.value[None, None, :, None, :].astype(jnp.bfloat16)
        if cam_ids is not None:
            h = h + self.cam.value[cam_ids][:, None, None, None, :].astype(jnp.bfloat16)
        ctx = h.reshape(b, S * T * s, -1)
        m = jnp.asarray(slot_mask, jnp.bool_)
        m = jnp.where(jnp.any(m, axis=1, keepdims=True), m, True)  # no valid slot: attend to all (finite, masked later)
        km = jnp.broadcast_to(m[:, :, None], (b, S, T * s)).reshape(b, S * T * s)
        q = jnp.broadcast_to(self.query.value[None].astype(jnp.bfloat16), (b, *self.query.value.shape))
        for layer in self.layers.values():
            q = layer(q, ctx, km)
        return self.out_proj(self.ln_out(q).astype(jnp.bfloat16))


# ---------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ContextFlowConfig(pi0_config.Pi0Config):
    pi05: bool = True
    action_horizon: int = 50
    discrete_state_input: bool = True
    max_token_len: int = 128
    action_expert_variant: _gemma.Variant = "gemma_300m_lora"
    use_demo: bool = True
    # "random": context-expert transformer layers random, embedder from pi05_base (variant A); "pretrained": variant B.
    ctx_init: str = "random"
    freeze_siglip: bool = True
    loss_dims: int = 7
    state_dim: int = 8
    env_action_dim: int = 7
    demo_frames: int = 8
    demo_steps: int = 128
    num_queries: int = 32
    comp_width: int = 1024
    comp_heads: int = 16
    img_layers: int = 4
    vec_layers: int = 2
    # Paper setting (A'): the robot state is a continuous token of the action expert (as in pi0) instead of text in the
    # prompt of the context expert. The tokenizer then produces the plain prompt (see data.CFTransform).
    continuous_state: bool = False
    # The demo frames get their own SigLIP (`demo_img`, initialised from pi05_base's PaliGemma/img, frozen only with
    # freeze_siglip) instead of going through the current-image SigLIP with stop_gradient.
    demo_siglip: bool = False
    # pi05_stage_retrieval: "global" = CF*'s whole-demonstration context (demo_frames frames, demo_steps steps);
    # "micro" = demo_slots micro-demonstrations (start frame of 2 cameras, start state, demo_seg_steps actions each),
    # compressed by MicroPerceiver into the same 128 tokens
    demo_kind: str = "global"
    demo_slots: int = 3
    demo_seg_steps: int = 25

    @property
    def num_demo_tokens(self) -> int:
        return len(CAMERAS) * self.num_queries + 2 * self.num_queries

    @override
    def create(self, rng: at.KeyArrayLike) -> ContextFlow:
        return ContextFlow(self, rngs=nnx.Rngs(rng))

    @override
    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        filters = []
        if self.freeze_siglip:
            filters.append(nnx_utils.PathRegex(".*PaliGemma/img.*"))
            if self.demo_siglip:
                filters.append(nnx_utils.PathRegex("demo_img/.*"))
        base = super().get_freeze_filter()
        if base is not nnx.Nothing:
            filters.append(base)
        return nnx.Any(*filters) if filters else nnx.Nothing

    def trainable_filter(self) -> nnx.filterlib.Filter:
        return nnx.All(nnx.Param, nnx.Not(self.get_freeze_filter()))

    def is_random_ctx_param(self, key: str) -> bool:
        """Context-expert transformer parameters (everything in llm except the embedder and the action expert's *_1)."""
        return (
            self.use_demo
            and self.ctx_init == "random"
            and key.startswith("PaliGemma/llm/")
            and "/embedder/" not in key
            and re.search(r"_1(/|$)", key) is None
        )


def merge_pretrained(config: ContextFlowConfig, model_params: dict, ckpt_params: dict) -> dict:
    """Overwrite `model_params` (pure dict of a freshly initialised model) with the pi05_base weights it has in common
    with (same path and shape), except the context expert's layers for ctx_init='random'. The demo SigLIP (demo_img/...)
    is taken from the checkpoint's SigLIP (PaliGemma/img/...). New modules (compressors, LoRA) keep their random
    initialisation."""
    flat = traverse_util.flatten_dict(model_params, sep="/")
    ck = traverse_util.flatten_dict(ckpt_params, sep="/")
    out = {}
    for k, v in flat.items():
        src = "PaliGemma/img/" + k[len("demo_img/"):] if k.startswith("demo_img/") else k
        use = src in ck and tuple(ck[src].shape) == tuple(v.shape) and not config.is_random_ctx_param(k)
        out[k] = ck[src].astype(v.dtype) if use else v
    return traverse_util.unflatten_dict(out, sep="/")


class ContextFlow(pi0.Pi0):
    def __init__(self, config: ContextFlowConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        assert config.pi05
        self.cfg = config
        if config.continuous_state:
            self.state_proj = nnx.Linear(config.action_dim, _gemma.get_config(config.action_expert_variant).width, rngs=rngs)
        if config.use_demo:
            w, hd = config.comp_width, config.comp_heads
            llm_w = _gemma.get_config(config.paligemma_variant).width
            if config.demo_kind == "micro":
                S, T = config.demo_slots, config.demo_seg_steps
                self.demo_image_comp = MicroPerceiver(llm_w, llm_w, w, hd, config.img_layers, config.num_queries, S, 1,
                                                      len(CAMERAS), rngs)
                self.demo_state_comp = MicroPerceiver(config.state_dim, llm_w, w, hd, config.vec_layers,
                                                      config.num_queries, S, 1, 1, rngs)
                self.demo_action_comp = MicroPerceiver(config.env_action_dim, llm_w, w, hd, config.vec_layers,
                                                       config.num_queries, S, T, 1, rngs)
            else:
                assert config.demo_kind == "global", config.demo_kind
                self.demo_image_comp = Perceiver(llm_w, llm_w, w, hd, config.img_layers, config.num_queries,
                                                 config.demo_frames, len(CAMERAS), rngs)
                self.demo_state_comp = Perceiver(config.state_dim, llm_w, w, hd, config.vec_layers, config.num_queries,
                                                 config.demo_steps, 1, rngs)
                self.demo_action_comp = Perceiver(config.env_action_dim, llm_w, w, hd, config.vec_layers, config.num_queries,
                                                  config.demo_steps, 1, rngs)
            if config.demo_siglip:  # same tower as pi0.Pi0's PaliGemma.img, separate weights
                self.demo_img = nnx_bridge.ToNNX(
                    _siglip.Module(num_classes=llm_w, variant="So400m/14", pool_type="none", scan=True,
                                   dtype_mm=config.dtype)
                )
                self.demo_img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)

    # -- inputs ------------------------------------------------------------------------------------------------------

    def _current_images(self, rng, obs: CFObservation, *, train: bool) -> dict[str, at.Array]:
        """Per camera [b, h, w, 3] in [-1, 1]; same training augmentation as openpi.preprocess_observation, applied to
        the current observation only."""
        out = {}
        for ki, key in enumerate(CAMERAS):
            image = obs.images[key]
            if image.dtype == jnp.uint8:
                image = image.astype(jnp.float32) / 255.0 * 2.0 - 1.0
            if train:
                image = image / 2.0 + 0.5
                transforms = []
                if "wrist" not in key:
                    height, width = image.shape[1:3]
                    transforms += [augmax.RandomCrop(int(width * 0.95), int(height * 0.95)), augmax.Resize(width, height),
                                   augmax.Rotate((-5, 5))]
                transforms += [augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)]
                sub = jax.random.split(jax.random.fold_in(rng, ki), image.shape[0])
                image = jax.vmap(augmax.Chain(*transforms))(sub, image) * 2.0 - 1.0
            out[key] = image
        return out

    def embed_current(self, obs: CFObservation, images: dict[str, at.Array]):
        tokens, mask = [], []
        for key in CAMERAS:
            t, _ = self.PaliGemma.img(images[key], train=False)
            tokens.append(t)
            mask.append(einops.repeat(obs.image_masks[key], "b -> b s", s=t.shape[1]))
        tokens.append(self.PaliGemma.llm(obs.tokens, method="embed"))
        mask.append(obs.token_mask)
        tokens, mask = jnp.concatenate(tokens, axis=1), jnp.concatenate(mask, axis=1)
        ar = jnp.zeros(mask.shape[1], dtype=jnp.bool_).at[0].set(True)  # a new segment: the demo block can't see it
        return tokens, mask, ar

    def embed_demo(self, obs: CFObservation):
        """-> tokens [b, 128, llm_w], mask [b, 128] (False everywhere when obs.demo_mask is False)."""
        if self.cfg.demo_kind == "micro":
            return self.embed_micro_demo(obs)
        b = obs.demo_state.shape[0]
        toks = []
        for ci, key in enumerate(CAMERAS):
            frames = obs.demo_images[key]
            f = frames.shape[1]
            x = frames.reshape(b * f, *frames.shape[2:])
            if x.dtype == jnp.uint8:
                x = x.astype(jnp.float32) / 255.0 * 2.0 - 1.0
            if self.cfg.demo_siglip:
                st, _ = self.demo_img(x, train=False)
            else:
                st, _ = self.PaliGemma.img(x, train=False)
                st = jax.lax.stop_gradient(st)
            st = st.reshape(b, f, st.shape[1], st.shape[2])
            toks.append(self.demo_image_comp(st, cam_ids=jnp.full((b,), ci, dtype=jnp.int32)))
        toks.append(self.demo_state_comp(obs.demo_state[:, :, None, :]))
        toks.append(self.demo_action_comp(obs.demo_actions[:, :, None, :]))
        tokens = jnp.concatenate(toks, axis=1)
        mask = jnp.broadcast_to(obs.demo_mask[:, None], tokens.shape[:2])
        return tokens, mask

    def embed_micro_demo(self, obs: CFObservation):
        """pi05_stage_retrieval micro-demonstrations -> tokens [b, 128, llm_w], mask [b, 128]. Images: the start frame of
        each slot per camera through the current-image SigLIP under stop_gradient (as CF*), 256 tokens per frame;
        states [b, S, 8] -> [b, S, 1, 1, 8]; actions [b, S, T, 7] -> [b, S, T, 1, 7]. Empty slots (demo_slot_mask
        False) are masked inside the compressors; demo_mask False masks every demo token."""
        b, S = obs.demo_slot_mask.shape
        sm = obs.demo_slot_mask
        toks = []
        for ci, key in enumerate(CAMERAS):
            frames = obs.demo_images[key]  # [b, S, h, w, 3]
            x = frames.reshape(b * S, *frames.shape[2:])
            if x.dtype == jnp.uint8:
                x = x.astype(jnp.float32) / 255.0 * 2.0 - 1.0
            st, _ = self.PaliGemma.img(x, train=False)
            st = jax.lax.stop_gradient(st)
            st = st.reshape(b, S, 1, st.shape[1], st.shape[2])
            toks.append(self.demo_image_comp(st, sm, cam_ids=jnp.full((b,), ci, dtype=jnp.int32)))
        toks.append(self.demo_state_comp(obs.demo_state[:, :, None, None, :], sm))
        toks.append(self.demo_action_comp(obs.demo_actions[:, :, :, None, :], sm))
        tokens = jnp.concatenate(toks, axis=1)
        mask = jnp.broadcast_to(obs.demo_mask[:, None], tokens.shape[:2])
        return tokens, mask

    def _embed_actions(self, noisy_actions, timestep, state=None):
        """Action-expert tokens: [state token (continuous_state only)] + noisy action chunk. The state token and the first
        action token start new segments, so the prefix never sees them and the state never sees the actions."""
        tokens = self.action_in_proj(noisy_actions)
        t = pi0.posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        t = nnx.swish(self.time_mlp_out(nnx.swish(self.time_mlp_in(t))))
        ar = jnp.array([True] + [False] * (self.action_horizon - 1))
        mask = jnp.ones(tokens.shape[:2], dtype=jnp.bool_)
        if self.cfg.continuous_state:
            tokens = jnp.concatenate([self.state_proj(state)[:, None, :], tokens], axis=1)
            mask = jnp.concatenate([jnp.ones((mask.shape[0], 1), dtype=jnp.bool_), mask], axis=1)
            ar = jnp.concatenate([jnp.array([True]), ar])
        return tokens, mask, ar, t

    # -- training ----------------------------------------------------------------------------------------------------

    def prefix(self, obs: CFObservation, images):
        """Full prefix [demo, current] -> tokens, input mask, ar mask [s]."""
        cur, cur_mask, cur_ar = self.embed_current(obs, images)
        if not self.cfg.use_demo:
            return cur, cur_mask, cur_ar
        demo, demo_mask = self.embed_demo(obs)
        demo_ar = jnp.zeros(demo.shape[1], dtype=jnp.bool_)
        return (jnp.concatenate([demo, cur], axis=1), jnp.concatenate([demo_mask, cur_mask], axis=1),
                jnp.concatenate([demo_ar, cur_ar]))

    @override
    def compute_loss(self, rng, observation: CFObservation, actions: _model.Actions, *, train: bool = False):
        pre_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        images = self._current_images(pre_rng, observation, train=train)
        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        te = time[..., None, None]
        x_t = te * noise + (1 - te) * actions
        u_t = noise - actions

        p_tok, p_mask, p_ar = self.prefix(observation, images)
        s_tok, s_mask, s_ar, adarms = self._embed_actions(x_t, time, observation.state)
        input_mask = jnp.concatenate([p_mask, s_mask], axis=1)
        ar = jnp.concatenate([p_ar, s_ar], axis=0)
        attn = pi0.make_attn_mask(input_mask, ar)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, s_out), _ = self.PaliGemma.llm([p_tok, s_tok], mask=attn, positions=positions, adarms_cond=[None, adarms])
        v_t = self.action_out_proj(s_out[:, -self.action_horizon :])
        return jnp.mean(jnp.square(v_t - u_t)[..., : self.cfg.loss_dims], axis=-1)

    # -- inference ---------------------------------------------------------------------------------------------------

    def demo_cache(self, obs: CFObservation):
        """KV cache of the demo block. It does not depend on the current observation, so it is computed once per episode.
        Returns (kv_cache, demo_mask)."""
        demo, mask = self.embed_demo(obs)
        attn = pi0.make_attn_mask(mask, jnp.zeros(demo.shape[1], dtype=jnp.bool_))
        positions = jnp.cumsum(mask, axis=1) - 1
        _, kv = self.PaliGemma.llm([demo, None], mask=attn, positions=positions)
        return kv, mask

    @override
    def sample_actions(self, rng, observation: CFObservation, *, num_steps: int | at.Int[at.Array, ""] = 10,
                       noise=None, cache=None) -> _model.Actions:
        """cache: optional (kv, demo_mask) from demo_cache(); if given, the demo fields of `observation` are unused."""
        images = self._current_images(None, observation, train=False)
        dt = -1.0 / num_steps
        b = observation.tokens.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (b, self.action_horizon, self.action_dim))

        cur, cur_mask, cur_ar = self.embed_current(observation, images)
        if self.cfg.use_demo:
            kv0, demo_mask = cache if cache is not None else self.demo_cache(observation)
            cur_attn = pi0.make_attn_mask(cur_mask, cur_ar)
            to_demo = demo_mask[:, None, :] & cur_mask[:, :, None]
            mask = jnp.concatenate([to_demo, cur_attn], axis=-1)
            positions = jnp.sum(demo_mask, axis=-1)[:, None] + jnp.cumsum(cur_mask, axis=1) - 1
            _, kv = self.PaliGemma.llm([cur, None], mask=mask, positions=positions, kv_cache=kv0)
            prefix_mask = jnp.concatenate([demo_mask, cur_mask], axis=1)
        else:
            attn = pi0.make_attn_mask(cur_mask, cur_ar)
            positions = jnp.cumsum(cur_mask, axis=1) - 1
            _, kv = self.PaliGemma.llm([cur, None], mask=attn, positions=positions)
            prefix_mask = cur_mask

        def step(carry):
            x_t, time = carry
            s_tok, s_mask, s_ar, adarms = self._embed_actions(x_t, jnp.broadcast_to(time, b), observation.state)
            s_attn = pi0.make_attn_mask(s_mask, s_ar)
            p_attn = einops.repeat(prefix_mask, "b p -> b s p", s=s_tok.shape[1])
            full = jnp.concatenate([p_attn, s_attn], axis=-1)
            pos = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(s_mask, axis=-1) - 1
            (_, s_out), _ = self.PaliGemma.llm([None, s_tok], mask=full, positions=pos, kv_cache=kv, adarms_cond=[None, adarms])
            v_t = self.action_out_proj(s_out[:, -self.action_horizon :])
            return x_t + dt * v_t, time + dt

        x_0, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (noise, 1.0))
        return x_0

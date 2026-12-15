"""pi0.5-RICL: pi0.5 with RICL-style retrieval-augmented in-context learning.

Context = K retrieved blocks followed by the query block. Every block has the two LIBERO camera images (SigLIP
tokens) and a text segment in RICL's format, which is also pi0.5's discrete-state prompt format:
  retrieved block: "Task: {prompt}, State: {256-bin state};\n" + "Action: {FAST tokens of its action chunk}|"
  query block:     "Task: {prompt}, State: {256-bin state};\n" + "Action: "
The text segment is padded to a fixed length (prefix and postfix separately); padding is masked out.

Attention: block-causal like RICL (a block sees itself and all earlier blocks, never later ones); inside a block the
images and the prefix text are bidirectional and the retrieved action tokens are causal. The query action chunk is
produced by the action expert with flow matching (as in pi0.5) and attends to the whole context.

The parameter tree is exactly pi0.5's (the class only re-wires inputs), so pi05_libero / pi05_base load as is.
Differences from RICL-pi0-FAST: actions come from the flow-matching expert instead of FAST decoding, so RICL's
token-level action interpolation is replaced by an optional inference-time interpolation of the action chunk.

action_context=True (v2): the retrieved action chunks are also given to the action expert, as clean continuous action
tokens (the expert's own action_in_proj, no new parameters) in front of the noisy query actions:
  expert stream = [ret_0 chunk (H tokens), ..., ret_{K-1} chunk (H tokens)] [noisy query chunk (H tokens)]
The context action tokens attend to the whole prefix and to each other; the noisy query tokens attend to everything;
nothing attends to the noisy query tokens. In v1 the retrieved actions only reach the expert as FAST text tokens in
the VLM prefix, which the expert would have to decode before it could copy them.
"""

from __future__ import annotations

import dataclasses

import augmax
import einops
import flax.nnx as nnx
from flax import struct
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0
from openpi.models import pi0_config
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils


@struct.dataclass
class IclObservation:
    """Model inputs; blocks are stacked on axis 1 (retrieved blocks first, the query block last)."""

    images: dict[str, at.Array]  # per camera: [b, nb, h, w, 3], uint8 or float in [-1, 1]
    image_masks: dict[str, at.Array]  # per camera: [b, nb] bool
    tokens: at.Array  # [b, nb, l] int32
    token_mask: at.Array  # [b, nb, l] bool
    token_ar: at.Array  # [b, nb, l] bool, True where a new causal segment starts (retrieved action tokens)
    # [b, num_retrieved, horizon, action_dim] normalized retrieved action chunks; only read by action_context models.
    context_actions: at.Array | None = None

    @classmethod
    def from_dict(cls, data: dict) -> IclObservation:
        return cls(
            images=data["image"],
            image_masks=data["image_mask"],
            tokens=data["tokens"],
            token_mask=data["token_mask"],
            token_ar=data["token_ar"],
            context_actions=data.get("context_actions"),
        )


@dataclasses.dataclass(frozen=True)
class Pi05IclConfig(pi0_config.Pi0Config):
    pi05: bool = True
    action_horizon: int = 10
    discrete_state_input: bool = True
    num_retrieved: int = 4
    prefix_len: int = 64
    postfix_len: int = 64
    image_keys: tuple[str, ...] = ("base_0_rgb", "left_wrist_0_rgb")
    # RICL's exp(-lamda * d) weight, only used by the optional inference-time action interpolation.
    lamda: float = 10.0
    # v2: retrieved action chunks as clean action tokens in the action expert's sequence (see module docstring).
    action_context: bool = False

    @property
    def num_blocks(self) -> int:
        return self.num_retrieved + 1

    @override
    def create(self, rng: at.KeyArrayLike) -> Pi05Icl:
        return Pi05Icl(self, rngs=nnx.Rngs(rng))

    def get_freeze_filter_frozen_img_encoder(self) -> nnx.filterlib.Filter:
        """RICL's recipe: freeze the SigLIP image encoder, train everything else."""
        return nnx.All(nnx_utils.PathRegex(".*img.*"), nnx.Not(nnx_utils.PathRegex(".*llm.*")))


class Pi05Icl(pi0.Pi0):
    def __init__(self, config: Pi05IclConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        assert config.pi05, "Pi05Icl needs the pi0.5 architecture (adaRMS action expert)"
        self.num_blocks = config.num_blocks
        self.image_keys = tuple(config.image_keys)
        self.action_context = config.action_context

    def _images(self, rng: at.KeyArrayLike | None, obs: IclObservation, *, train: bool) -> list[dict[str, at.Array]]:
        """Per block: camera -> [b, h, w, 3] in [-1, 1]; training augmentation as openpi.preprocess_observation."""
        blocks = []
        for blk in range(self.num_blocks):
            images = {}
            for ki, key in enumerate(self.image_keys):
                image = obs.images[key][:, blk]
                if image.dtype == jnp.uint8:
                    image = image.astype(jnp.float32) / 255.0 * 2.0 - 1.0
                if train:
                    image = image / 2.0 + 0.5
                    transforms = []
                    if "wrist" not in key:
                        height, width = image.shape[1:3]
                        transforms += [
                            augmax.RandomCrop(int(width * 0.95), int(height * 0.95)),
                            augmax.Resize(width, height),
                            augmax.Rotate((-5, 5)),
                        ]
                    transforms += [augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)]
                    sub_rngs = jax.random.split(jax.random.fold_in(rng, blk * len(self.image_keys) + ki), image.shape[0])
                    image = jax.vmap(augmax.Chain(*transforms))(sub_rngs, image)
                    image = image * 2.0 - 1.0
                images[key] = image
            blocks.append(images)
        return blocks

    def embed_context(
        self, obs: IclObservation, images: list[dict[str, at.Array]]
    ) -> tuple[at.Array, at.Array, at.Array]:
        """Returns tokens [b, s, emb], input mask [b, s], causal-segment starts [b, s]."""
        tokens, input_mask, ar = [], [], []
        batch = obs.tokens.shape[0]
        for blk in range(self.num_blocks):
            for ki, key in enumerate(self.image_keys):
                image_tokens, _ = self.PaliGemma.img(images[blk][key], train=False)
                n = image_tokens.shape[1]
                tokens.append(image_tokens)
                input_mask.append(einops.repeat(obs.image_masks[key][:, blk], "b -> b s", s=n))
                # The first token of every block after the first starts a new causal segment -> block-causal.
                start = jnp.zeros((batch, n), dtype=jnp.bool_)
                if blk > 0 and ki == 0:
                    start = start.at[:, 0].set(True)
                ar.append(start)
            tokens.append(self.PaliGemma.llm(obs.tokens[:, blk], method="embed"))
            input_mask.append(obs.token_mask[:, blk])
            ar.append(jnp.logical_and(obs.token_ar[:, blk], obs.token_mask[:, blk]))
        return jnp.concatenate(tokens, axis=1), jnp.concatenate(input_mask, axis=1), jnp.concatenate(ar, axis=1)

    def _embed_actions(self, noisy_actions: at.Array, timestep: at.Array, context_actions: at.Array | None = None):
        """pi0.5 branch of Pi0.embed_suffix (no state token, timestep through adaRMS); with action_context, the
        retrieved chunks [b, K, H, d] go in front of the noisy actions as one causal segment."""
        action_tokens = self.action_in_proj(noisy_actions)
        time_emb = pi0.posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        time_emb = nnx.swish(self.time_mlp_in(time_emb))
        time_emb = nnx.swish(self.time_mlp_out(time_emb))
        ar = [True] + [False] * (self.action_horizon - 1)
        if self.action_context:
            b, k, h, d = context_actions.shape
            context_tokens = self.action_in_proj(context_actions.reshape(b, k * h, d).astype(noisy_actions.dtype))
            action_tokens = jnp.concatenate([context_tokens, action_tokens], axis=1)
            ar = [True] + [False] * (k * h - 1) + ar
        mask = jnp.ones(action_tokens.shape[:2], dtype=jnp.bool_)
        return action_tokens, mask, jnp.array(ar), time_emb

    @override
    def compute_loss(self, rng: at.KeyArrayLike, observation: IclObservation, actions: _model.Actions, *, train: bool = False):
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        images = self._images(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask, prefix_ar = self.embed_context(observation, images)
        suffix_tokens, suffix_mask, suffix_ar, adarms_cond = self._embed_actions(x_t, time, observation.context_actions)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar = jnp.concatenate([prefix_ar, jnp.broadcast_to(suffix_ar, suffix_mask.shape)], axis=1)
        attn_mask = pi0.make_attn_mask(input_mask, ar)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: IclObservation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        images = self._images(None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.tokens.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar = self.embed_context(observation, images)
        prefix_attn_mask = pi0.make_attn_mask(prefix_mask, prefix_ar)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar, adarms_cond = self._embed_actions(
                x_t, jnp.broadcast_to(time, batch_size), observation.context_actions
            )
            suffix_attn_mask = pi0.make_attn_mask(suffix_mask, suffix_ar)
            prefix_to_suffix = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_to_suffix, suffix_attn_mask], axis=-1)
            suffix_positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=suffix_positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0

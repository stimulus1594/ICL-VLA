"""CapPro on LIBERO (cappro GOAL.md 6): model configs, pi05_base weight merge, LIBERO observations for the released
CapPro Pi0 (merged tree, openpi.models.pi0). The model code is used as released; everything LIBERO-specific is here.

Model configs (GOAL.md 6):
  cappro       the released _CONFIG fields (openpi/training/config.py of the release, lines 73-97) with LIBERO's input
               format: pi05, gemma_2b_lora / gemma_300m_lora, action_dim 32, action_horizon 50, max_token_len 128.
  baseline     the same model class and LoRA variants with use_support_context=False, use_caption_supervision=False
               (pi05lora_l36, does not see the video).
  nocap        cappro with caption_loss_weight=0 (T2).

Observation format (as B0, contextflow.data.CFTransform): base_0_rgb = top camera, left_wrist_0_rgb = wrist camera,
both 224x224 uint8; the 8-dim state is quantile-normalised and discretised into the prompt (pi0.5); actions are the 7
normalised dims zero-padded to 32. openpi's preprocess_observation requires the third key right_wrist_0_rgb: it is a
zero image with image_mask False, so its tokens are masked out of every attention (and take no position), which is
the same as not having a third camera. `state` (32-dim, zero-padded) is required by Observation but not read by a
pi05 model.
"""

from __future__ import annotations

import dataclasses
import re

import flax.traverse_util as traverse_util
import numpy as np

from openpi.models import pi0_config

CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
MAX_TOKEN_LEN = 128

# The released CapPro fields (code_official/cappro/src/openpi/training/config.py, _CONFIG.model), copied verbatim.
CAPPRO_FIELDS = dict(
    pi05=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
    use_support_context=True,
    num_support_frames=8,
    use_support_progress=True,
    use_support_role_embedding=True,
    support_progress_embed_dim=128,
    use_support_grid_sampling=True,
    support_grid_hidden_dim=256,
    support_grid_tokens_per_frame=32,
    use_support_token_compression=False,
    use_caption_supervision=True,
    caption_max_len=96,
    caption_decode_chunk_size=4,
    caption_loss_weight=0.1,
    num_caption_queries=4,
    caption_action_gate_init=0.1,
    caption_robot_tokens_per_image=64,
)
LIBERO_FORMAT = dict(action_dim=32, action_horizon=50, max_token_len=MAX_TOKEN_LEN, discrete_state_input=True)


def cappro_model(**overrides) -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(**{**CAPPRO_FIELDS, **LIBERO_FORMAT, **overrides})


def baseline_model(**overrides) -> pi0_config.Pi0Config:
    """pi05lora_l36: CapPro's model class and LoRA variants without the video and caption branches."""
    return cappro_model(use_support_context=False, use_caption_supervision=False, **overrides)


def nocap_model(**overrides) -> pi0_config.Pi0Config:
    return cappro_model(caption_loss_weight=0.0, **overrides)


def merge_pi05_base(model_params: dict, ckpt_params: dict) -> tuple[dict, dict]:
    """Overwrite a freshly initialised model's pure-dict params with every pi05_base tensor of the same path and
    shape (cast to the model's dtype; works on numpy arrays and inside jax.jit). Returns (merged params, report) where
    report lists the loaded and the new (randomly initialised) parameter paths and the checkpoint tensors the model
    does not use."""
    flat = traverse_util.flatten_dict(model_params, sep="/")
    ck = traverse_util.flatten_dict(ckpt_params, sep="/")
    out, loaded, new, shape_mismatch = {}, [], [], []
    for k, v in flat.items():
        if k in ck and tuple(ck[k].shape) == tuple(v.shape):
            out[k] = ck[k].astype(v.dtype)
            loaded.append(k)
        else:
            if k in ck:
                shape_mismatch.append(k)
            out[k] = v
            new.append(k)
    report = {"loaded": loaded, "new": new, "shape_mismatch": shape_mismatch,
              "unused_checkpoint_keys": sorted(set(ck) - set(flat))}
    return traverse_util.unflatten_dict(out, sep="/"), report


def merge_report(model_shapes: dict, ckpt_shapes: dict) -> dict:
    """The report of merge_pi05_base from shapes only (e.g. nnx.eval_shape of the model and checkpoint metadata)."""
    flat = traverse_util.flatten_dict(model_shapes, sep="/")
    ck = traverse_util.flatten_dict(ckpt_shapes, sep="/")
    loaded = [k for k, v in flat.items() if k in ck and tuple(ck[k].shape) == tuple(v.shape)]
    new = [k for k in flat if k not in set(loaded)]
    return {"loaded": loaded, "new": new, "shape_mismatch": [k for k in new if k in ck],
            "unused_checkpoint_keys": sorted(set(ck) - set(flat)),
            "new_shapes": {k: list(flat[k].shape) for k in new},
            "new_dtypes": {k: str(flat[k].dtype) for k in new}}


def param_groups(paths: list[str]) -> dict[str, int]:
    """Group parameter paths for a readable list: the top module, plus 'lora' for LoRA tensors."""
    groups: dict[str, int] = {}
    for k in paths:
        g = k.split("/")[0]
        if re.search(r"lora", k):
            g = "PaliGemma/llm (LoRA, action expert)" if re.search(r"_1(/|$)", k) else "PaliGemma/llm (LoRA, VLM)"
        elif k.startswith("PaliGemma/"):
            g = "/".join(k.split("/")[:2])
        groups[g] = groups.get(g, 0) + 1
    return dict(sorted(groups.items()))


def robot_observation(top: np.ndarray, wrist: np.ndarray, state_n: np.ndarray, tokens: np.ndarray,
                      token_mask: np.ndarray, action_dim: int = 32) -> dict:
    """One unbatched observation dict in openpi's format (Observation.from_dict after batching)."""
    top, wrist = np.asarray(top), np.asarray(wrist)
    assert top.shape == wrist.shape == (224, 224, 3) and top.dtype == wrist.dtype == np.uint8, (top.shape, top.dtype)
    state_n = np.asarray(state_n, np.float32)
    return {
        "image": {"base_0_rgb": top, "left_wrist_0_rgb": wrist, "right_wrist_0_rgb": np.zeros_like(top)},
        "image_mask": {"base_0_rgb": np.bool_(True), "left_wrist_0_rgb": np.bool_(True), "right_wrist_0_rgb": np.bool_(False)},
        "state": np.pad(state_n, (0, action_dim - state_n.shape[-1])).astype(np.float32),
        "tokenized_prompt": np.asarray(tokens, np.int32),
        "tokenized_prompt_mask": np.asarray(token_mask, bool),
    }


def describe(cfg: pi0_config.Pi0Config) -> dict:
    return {k: v for k, v in dataclasses.asdict(cfg).items()}

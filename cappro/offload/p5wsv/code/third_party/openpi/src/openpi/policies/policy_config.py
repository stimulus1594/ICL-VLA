"""Restore the JAX CapPro policy from a local checkpoint."""

from __future__ import annotations

import pathlib
from typing import Any

import jax.numpy as jnp

from openpi.models import model as _model
from openpi.policies import policy as _policy
from openpi.shared import normalize as _normalize
from openpi.training import config as _config
from openpi import transforms


def create_trained_policy(
    train_config: _config.InferenceConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    robotwin_repo_id: str | None = None,
) -> _policy.Policy:
    checkpoint_dir = pathlib.Path(checkpoint_dir).expanduser().resolve()
    repack_transforms = repack_transforms or transforms.Group()
    model = train_config.model.load(
        _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    )
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        asset_id = robotwin_repo_id or data_config.asset_id
        norm_stats = _normalize.load(checkpoint_dir / "assets" / asset_id)

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        is_pytorch=False,
    )

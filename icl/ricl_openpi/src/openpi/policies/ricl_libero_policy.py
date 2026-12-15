"""RICL policy for LIBERO: DINOv2 retrieval from a buffer of regenerated demos + Pi0FASTRicl.

Mirrors policy.RiclPolicy (the DROID version) with these differences:
  * the retrieval buffer is a set of episodes in the icl/libero_icl layout (one or more tasks, see
    libero_icl.retrieval); the kNN search is exact (brute force on the GPU) instead of an autofaiss index;
  * decoding stops once every batch element has produced the "|" token that closes the action string. Tokens after
    it are discarded by ExtractFASTActionsRicl anyway, so the actions are unchanged; it only saves decoding steps.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import jax
import jax.numpy as jnp
import numpy as np

from libero_icl.retrieval import Retriever
from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import nnx_utils
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config

logger = logging.getLogger("openpi")


class RiclLiberoPolicy:
    def __init__(
        self,
        train_config: _config.TrainConfig,
        checkpoint_dir: str,
        *,
        buffer_task_ids: list[int],
        buffer_max_eps: int | None = 20,
        data_dir: str | None = None,
        use_action_interpolation: bool | None = None,
        retrieval: str = "knn",
        seed: int = 0,
    ):
        model_config = train_config.model
        if use_action_interpolation is not None:
            model_config = dataclasses.replace(model_config, use_action_interpolation=use_action_interpolation)
        self._model_config = model_config
        self._horizon = model_config.action_horizon
        self._lamda = model_config.lamda

        logger.info(f"loading {checkpoint_dir}")
        model = model_config.load(_model.restore_params(f"{checkpoint_dir}/params", dtype=jnp.bfloat16))
        data_config = train_config.data.create(train_config.assets_dirs, model_config)
        norm_stats = _checkpoints.load_norm_stats(f"{checkpoint_dir}/assets", data_config.asset_id)
        self._input_transform = _transforms.compose(
            [
                *data_config.data_transforms.inputs,
                _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.model_transforms.inputs,
            ]
        )
        self._output_transform = _transforms.compose(
            [
                *data_config.model_transforms.outputs,
                _transforms.UnnormalizeRicl(norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.data_transforms.outputs,
            ]
        )
        tokenizer = data_config.model_transforms.inputs[-1].tokenizer
        (bar_id,) = tokenizer._paligemma_tokenizer.encode("|")
        model.extra_stop_token = int(bar_id)
        self._sample_actions = nnx_utils.module_jit(model.sample_actions)
        self._rng = jax.random.key(seed)

        self._retriever = Retriever(
            data_dir or train_config.ricl_libero_data_dir, buffer_task_ids, buffer_max_eps,
            k=model_config.num_retrieved_observations, mode=retrieval, seed=seed,
        )
        self._max_dist = json.load(open(train_config.ricl_libero_max_distance_file))["distances"]["max"]

    def set_buffer(self, buffer_task_ids: list[int], buffer_max_eps: int | None = 20, exclude=None) -> None:
        """Swap the retrieval buffer (e.g. per evaluated task) without reloading the model."""
        self._retriever.set_buffer(buffer_task_ids, buffer_max_eps, exclude=exclude)

    def infer(self, obs: dict) -> dict:
        """obs: query_top_image, query_wrist_image (uint8 224x224x3), query_state (8,), query_prompt (str)."""
        retrieved, ret_info, d = self._retriever(obs["query_top_image"], self._horizon, self._max_dist)
        retrieved["inference_time"] = True
        w = float(np.exp(-self._lamda * d[-1]))
        if self._model_config.use_action_interpolation:
            retrieved["exp_lamda_distances"] = np.exp(-self._lamda * d).reshape(-1, 1).astype(np.float32)
        inputs = self._input_transform({**obs, **retrieved})
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        self._rng, sample_rng = jax.random.split(self._rng)
        outputs = {
            "query_state": inputs["query_state"],
            "query_actions": self._sample_actions(
                sample_rng,
                _model.RiclObservation.from_dict(inputs, num_retrieved_observations=self._model_config.num_retrieved_observations),
            ),
        }
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        outputs = self._output_transform(outputs)
        info = {"retrieved": ret_info, "query_distance": float(d[-1]),
                "interp_weight": w if self._model_config.use_action_interpolation else 0.0}
        return {"actions": outputs["query_actions"], "info": info}

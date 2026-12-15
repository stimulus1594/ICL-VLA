"""Inference for pi0.5-RICL: DINOv2 retrieval (same buffer and distances as the RICL port) + Pi05Icl flow sampling.

Optional inference-time action interpolation (RICL/REGENT style, adapted to continuous actions):
  a = w * a_retrieved_0 + (1 - w) * a_model,  w = exp(-lamda * d(query, retrieved_0) / max_dist)
applied to the unnormalized action chunk. RICL mixes token distributions instead; pi0.5 has no token distribution
for the query actions, so this is the closest continuous counterpart. Off by default.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import jax
import jax.numpy as jnp
import numpy as np

from libero_icl.retrieval import Retriever
from openpi.models import model as _model
from openpi.shared import nnx_utils
from openpi_icl import config as _config
from openpi_icl import data as _data
from openpi_icl.model import IclObservation

logger = logging.getLogger(__name__)


class Pi05IclPolicy:
    def __init__(
        self,
        config_name: str,
        checkpoint_dir: str,
        *,
        buffer_task_ids: list[int],
        buffer_max_eps: int | None = 20,
        use_action_interpolation: bool | None = None,
        retrieval: str = "knn",
        num_retrieved: int | None = None,
        num_steps: int = 10,
        seed: int = 0,
        no_prompt: bool = False,
    ):
        cfg = _config.get_config(config_name)
        model_config = cfg.model
        if num_retrieved is not None:
            model_config = dataclasses.replace(model_config, num_retrieved=num_retrieved)
        self._cfg = cfg
        self._model_config = model_config
        self._interp = bool(use_action_interpolation)
        self._num_steps = num_steps

        logger.info(f"loading {checkpoint_dir}")
        model = model_config.load(_model.restore_params(f"{checkpoint_dir}/params", dtype=jnp.bfloat16))
        self._sample_actions = nnx_utils.module_jit(model.sample_actions)
        self._rng = jax.random.key(seed)
        self._norm_stats = _data.load_norm_stats(f"{checkpoint_dir}/assets/{cfg.asset_id}/norm_stats.json")
        self._transform = _data.IclTransform(
            self._norm_stats, model_config.num_retrieved, action_dim=model_config.action_dim,
            prefix_len=model_config.prefix_len, postfix_len=model_config.postfix_len,
            context_actions=model_config.action_context, no_prompt=no_prompt,
        )
        self._retriever = Retriever(cfg.data_dir, buffer_task_ids, buffer_max_eps, k=model_config.num_retrieved,
                                    mode=retrieval, seed=seed)
        self._max_dist = json.load(open(cfg.max_distance_file))["distances"]["max"]

    def set_buffer(self, buffer_task_ids: list[int], buffer_max_eps: int | None = 20, exclude=None) -> None:
        self._retriever.set_buffer(buffer_task_ids, buffer_max_eps, exclude=exclude)

    def infer(self, image: np.ndarray, wrist_image: np.ndarray, state: np.ndarray, prompt: str):
        horizon = self._model_config.action_horizon
        retrieved, ret_info, d = self._retriever(image, horizon, self._max_dist)
        sample = {**retrieved, "query_top_image": image, "query_wrist_image": wrist_image, "query_state": state,
                  "query_prompt": prompt}
        inputs = self._transform(sample)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
        self._rng, rng = jax.random.split(self._rng)
        actions_n = np.asarray(self._sample_actions(rng, IclObservation.from_dict(inputs), num_steps=self._num_steps))[0]
        actions = _data.quantile_unnormalize(actions_n[:, :7], self._norm_stats["actions"])
        w = float(np.exp(-self._model_config.lamda * d[-1]))
        if self._interp:
            actions = w * retrieved["retrieved_0_actions"][:, :7] + (1.0 - w) * actions
        info = {"retrieved": ret_info, "query_distance": float(d[-1]), "interp_weight": w if self._interp else 0.0}
        return actions, info

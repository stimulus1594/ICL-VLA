"""Policy wrappers with one interface for the LIBERO evaluation loop.

infer(image, wrist_image, state, prompt) -> (actions [H, 7], info dict)

  openpi  standard openpi policy (upstream code base, `source icl/env.sh openpi`), e.g. the pi0_fast_libero and
          pi05_libero baselines; inputs are the openpi LIBERO client keys.
  ricl    RICL-pi0-FAST (RICL code base, `source icl/env.sh`), retrieval from a buffer of regenerated demos.
  pi05_icl  RICL-style ICL on pi0.5 (upstream code base with icl's pi05 ICL model).
  knn_copy  retrieval only (VINN-style, i.e. RICL's interpolation with weight 1): execute the action chunk that follows
            the nearest demo frame. No model; shows how much of a task the retrieved demonstrations solve by themselves.
"""

from __future__ import annotations

import numpy as np


class OpenpiPolicy:
    """Standard openpi policy. `norm` overrides the config's normalization type: upstream's pi0_fast_libero config
    uses quantile normalization, but the released checkpoint was trained with z-score (offline action MAE on its own
    training data 0.27 with quantile vs 0.015 with z-score, see check_openpi_policy.py)."""

    def __init__(self, config_name: str, checkpoint_dir: str, norm: str = "config"):
        import dataclasses

        import jax.numpy as jnp

        from openpi import transforms
        from openpi.models import model as _model
        from openpi.policies import policy as _policy
        from openpi.training import checkpoints as _checkpoints
        from openpi.training import config as _config

        train_config = _config.get_config(config_name)
        model = train_config.model.load(_model.restore_params(f"{checkpoint_dir}/params", dtype=jnp.bfloat16))
        data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
        if norm != "config":
            data_config = dataclasses.replace(data_config, use_quantile_norm=norm == "quantile")
        norm_stats = _checkpoints.load_norm_stats(f"{checkpoint_dir}/assets", data_config.asset_id)
        self._policy = _policy.Policy(
            model,
            transforms=[
                *data_config.data_transforms.inputs,
                transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.model_transforms.inputs,
            ],
            output_transforms=[
                *data_config.model_transforms.outputs,
                transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.data_transforms.outputs,
            ],
        )
        self.use_quantile_norm = data_config.use_quantile_norm

    def infer(self, image, wrist_image, state, prompt):
        out = self._policy.infer(
            {"observation/image": image, "observation/wrist_image": wrist_image, "observation/state": state, "prompt": prompt}
        )
        return np.asarray(out["actions"]), {}


class RiclPolicy:
    def __init__(self, checkpoint_dir: str, buffer_task_ids: list[int], buffer_max_eps: int, interp: bool | None,
                 retrieval: str = "knn", config_name: str = "pi0_fast_libero_ricl"):
        from openpi.policies import ricl_libero_policy
        from openpi.training import config as _config

        self._policy = ricl_libero_policy.RiclLiberoPolicy(
            _config.get_config(config_name),
            checkpoint_dir,
            buffer_task_ids=buffer_task_ids,
            buffer_max_eps=buffer_max_eps,
            use_action_interpolation=interp,
            retrieval=retrieval,
        )

    def infer(self, image, wrist_image, state, prompt):
        out = self._policy.infer(
            {"query_top_image": image, "query_wrist_image": wrist_image, "query_state": state, "query_prompt": prompt}
        )
        return np.asarray(out["actions"]), out["info"]


class Pi05IclPolicy:
    def __init__(self, checkpoint_dir: str, buffer_task_ids: list[int], buffer_max_eps: int, interp: bool | None,
                 retrieval: str = "knn", config_name: str = "pi05_libero_ricl", num_retrieved: int | None = None,
                 no_prompt: bool = False):
        from openpi_icl import policy as _policy  # noqa: PLC0415  (pi0.5 ICL lives in icl/openpi_icl)

        self._policy = _policy.Pi05IclPolicy(
            config_name,
            checkpoint_dir,
            buffer_task_ids=buffer_task_ids,
            buffer_max_eps=buffer_max_eps,
            use_action_interpolation=interp,
            retrieval=retrieval,
            num_retrieved=num_retrieved,
            no_prompt=no_prompt,
        )

    def infer(self, image, wrist_image, state, prompt):
        return self._policy.infer(image, wrist_image, state, prompt)


class KnnCopyPolicy:
    def __init__(self, buffer_task_ids: list[int], buffer_max_eps: int, retrieval: str = "knn", horizon: int = 10):
        import json
        import os

        from libero_icl.retrieval import Retriever

        data_dir = os.path.join(os.environ["ICL_ROOT"], "data", "libero90")
        # Named _policy like the other wrappers so that eval_libero / offline_eval can call _policy.set_buffer.
        self._policy = Retriever(data_dir, buffer_task_ids, buffer_max_eps, k=1, mode=retrieval)
        self._horizon = horizon
        self._max_dist = json.load(open(os.path.join(data_dir, "ricl_max_distance.json")))["distances"]["max"]

    def infer(self, image, wrist_image, state, prompt):
        retrieved, ret_info, d = self._policy(image, self._horizon, self._max_dist)
        info = {"retrieved": ret_info, "query_distance": float(d[-1]), "interp_weight": 1.0}
        return np.asarray(retrieved["retrieved_0_actions"])[:, :7], info

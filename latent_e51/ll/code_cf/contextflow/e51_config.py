"""E5.1 training configs (latent_e51/GOAL_train.md section 1.4), next to contextflow/e71_config.py and like it kept out
of contextflow/config.py (which stays as in ce84a63).

  e51_h / e51_nh  exactly E7.1's recipe (e71_config): B0's model plus the three context compressors (E71_MODEL,
                  ctx_init="pretrained"), initialised from B0 step 29999, batch 32, 10k steps, cosine 500 warmup
                  2.5e-5 -> 2.5e-6, AdamW as B0, seed 42, no EMA, checkpoints at steps 5000 and 9999 only; only the data
                  differ: contextflow.e51_data (the replayed E5.1 attempts of latent_e51 + libero4). H: L1 / L2 history
                  samples have a failed attempt of the same scene as context; NH: the context is always empty.
                  Checkpoints <LL_ROOT>/outputs/checkpoints/e51_{h,nh}/run, data <LL_ROOT>/data/e51.
  debug_e51 / debug_e51_b0   tiny fp32 CPU configs (E7.1's debug models) for the tests.

LL_ROOT has no default here (e71_config falls back to libero_latent): it must be set and lie under latent_e51
(E51_ROOT), otherwise e51_h / e51_nh are not registered and require() / contextflow.train say why (ll_root_problem).
Importing this module registers the configs in config._CONFIGS (contextflow.train, contextflow.history and the tests
import it).
"""

from __future__ import annotations

import dataclasses
import os
import pathlib

from contextflow import config as _config
from contextflow import e71_config as _e71
from openpi.training import optimizer as _optimizer

E51_ROOT = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam")) / "latent_e51"
NAMES = ("e51_h", "e51_nh")


@dataclasses.dataclass(frozen=True)
class E51TrainConfig(_config.TrainConfig):
    e51_dir: str | None = None  # data/e51 written by latent_e51/ll/lib/e51_data.py
    e51_history: bool = True  # H: a failed attempt of the same scene as context; False (NH): context always empty


def ll_root_problem(value: str | None) -> str | None:
    """Why LL_ROOT cannot hold the E5.1 data and checkpoints (None: it can)."""
    if not value:
        return "LL_ROOT is not set"
    p = pathlib.Path(value).resolve()
    if p != E51_ROOT and E51_ROOT not in p.parents:
        return f"LL_ROOT {value} is not under {E51_ROOT}"
    return None


ROOT_PROBLEM = ll_root_problem(os.environ.get("LL_ROOT"))


def require(name: str) -> None:
    """Raise if config `name` is an E5.1 config that is not available (LL_ROOT missing or outside latent_e51)."""
    if name in NAMES and ROOT_PROBLEM is not None:
        raise RuntimeError(f"config {name} needs LL_ROOT = the E5.1 repository under {E51_ROOT}: {ROOT_PROBLEM}")


def _e51(name: str, history: bool, root: str) -> E51TrainConfig:
    return E51TrainConfig(
        name, _e71.E71_MODEL, _e71.B0_PARAMS, batch_size=32, num_train_steps=10_000,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=500, peak_lr=2.5e-5, decay_steps=10_000, decay_lr=2.5e-6),
        save_interval=5000, keep_period=5000, checkpoint_base_dir=f"{root}/outputs/checkpoints",
        e51_dir=f"{root}/data/e51", e51_history=history,
    )


CONFIGS = {
    "debug_e51": E51TrainConfig(
        "debug_e51", _e71._debug_model(True), None, batch_size=2, num_train_steps=3, num_workers=0, log_interval=1,
        save_interval=100, keep_period=None, overwrite=True, task_limit=2,
    ),
    "debug_e51_b0": E51TrainConfig(
        "debug_e51_b0", _e71._debug_model(False), None, batch_size=2, num_train_steps=3, num_workers=0, log_interval=1,
        save_interval=100, keep_period=None, overwrite=True, task_limit=2,
    ),
}
if ROOT_PROBLEM is None:
    _root = os.environ["LL_ROOT"].rstrip("/")
    CONFIGS.update({"e51_h": _e51("e51_h", True, _root), "e51_nh": _e51("e51_nh", False, _root)})

for _name, _cfg in CONFIGS.items():
    if _config._CONFIGS.get(_name, _cfg) is not _cfg:
        raise RuntimeError(f"config {_name} already defined")
    _config._CONFIGS[_name] = _cfg

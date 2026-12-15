"""Adapter between the openpi merged tree (cappro GOAL.md 3.2) and upstream openpi modules that the contextflow training
loop imports.

In the merged tree, openpi/training/config.py is CapPro's inference-only config (no TrainConfig). Upstream
openpi/training/data_loader.py (imported by contextflow.train and by openpi/training/checkpoints.py) names
`_config.TrainConfig` in function annotations, which are evaluated at import time, so the import fails with
AttributeError. contextflow only uses data_loader.TorchDataLoader, which never touches TrainConfig. This module adds
a placeholder class to the already-imported config module object; no file of the merged tree is changed. With
upstream openpi (which has TrainConfig) it does nothing.
"""

from __future__ import annotations

import openpi.training.config as _openpi_config

PATCHED = False
if not hasattr(_openpi_config, "TrainConfig"):

    class TrainConfig:  # noqa: D101 - placeholder used only in upstream annotations
        """Placeholder for upstream openpi's TrainConfig (annotation only; never instantiated)."""

    _openpi_config.TrainConfig = TrainConfig
    PATCHED = True

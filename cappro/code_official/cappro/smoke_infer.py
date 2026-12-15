#!/usr/bin/env python3
"""Load a checkpoint and predict one 50-step action sequence."""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "packages" / "openpi-client" / "src"))
sys.path.insert(0, str(ROOT.parent))
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.49")

import numpy as np

from cappro.pi_model import PI0


def main() -> None:
    model = PI0(
        "pi05_aloha_robotwin_cappro_lora",
        "cappro",
        100000,
        50,
        usr_args={
            "task_name": "click_alarmclock",
            "task_config": "demo_clean",
            "support_bank_root": str(ROOT / "support_bank"),
            "support_view": "ego",
            "random_support": False,
        },
    )
    model.set_language("Press the alarm clock button.")
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    state = np.zeros(14, dtype=np.float32)
    model.update_observation_window([image, image, image], state)
    actions = np.asarray(model.get_action())
    if actions.shape != (50, 14) or not np.isfinite(actions).all():
        raise RuntimeError(f"Invalid action output: shape={actions.shape}")
    print("SMOKE_OK: one finite (50, 14) action sequence")
    print("first_action[:3]:", actions[0, :3])


if __name__ == "__main__":
    main()

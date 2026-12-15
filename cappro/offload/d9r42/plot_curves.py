"""Loss curves of pi05lora_l36/run (GOAL_offload.md 5): action loss (raw 50-step means and a 1,000-step moving
average, log scale), grad norm and learning rate, from $CP/checkpoints/pi05lora_l36/run/metrics.jsonl.

  source $OF/env.sh; python $OF/plot_curves.py
"""

from __future__ import annotations

import json
import math
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CP = pathlib.Path(os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro"))
OF = pathlib.Path(os.environ.get("OF", CP / "offload" / "d9r42"))
CONFIG = "pi05lora_l36"


def main() -> None:
    rows = [json.loads(line) for line in open(CP / "checkpoints" / CONFIG / "run" / "metrics.jsonl")]
    rows = sorted({r["step"]: r for r in rows}.values(), key=lambda r: r["step"])  # one row per step (resumes)
    step = np.array([r["step"] for r in rows])
    loss = np.array([r["action_loss"] for r in rows])
    gn = np.array([r["grad_norm"] for r in rows])
    lr = np.array([r["lr"] for r in rows])
    assert all(math.isfinite(x) for x in loss), "non-finite action loss"
    k = 20  # 20 logging windows of 50 steps = 1,000 steps

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(step, loss, lw=0.6, alpha=0.5, label="action loss (50-step mean)")
    if len(loss) >= k:
        ax[0].plot(step[k - 1:], np.convolve(loss, np.ones(k) / k, mode="valid"), lw=1.5,
                   label="1,000-step moving average")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("step")
    ax[0].set_title(f"{CONFIG}: action loss (flow matching, 32-dim mean)")
    ax[0].legend()
    ax[0].grid(alpha=0.3, which="both")
    ax[1].plot(step, gn, lw=0.6)
    ax[1].set_xlabel("step")
    ax[1].set_title("grad norm")
    ax[1].grid(alpha=0.3)
    ax[2].plot(step, lr, lw=1.0)
    ax[2].set_xlabel("step")
    ax[2].set_title("learning rate")
    ax[2].grid(alpha=0.3)
    fig.suptitle(f"{CONFIG}/run on d9r42, steps {step[0]}-{step[-1]} ({len(step)} log points)")
    fig.tight_layout()
    out = OF / "figures" / f"{CONFIG}_loss.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    last = {s: float(loss[step == s][0]) for s in (0, 1000, 2000, 5000, 10000, 20000, 29950) if (step == s).any()}
    print(f"wrote {out}; action loss at {last}; last logged step {step[-1]}: {loss[-1]:.5f}; "
          f"mean of the last 20 log points {loss[-20:].mean():.5f}")


if __name__ == "__main__":
    main()

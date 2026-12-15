"""cappro M3 trial checks (GOAL.md 6, 试跑) and training curves.

check   reads <checkpoint_dir>/metrics.jsonl of a run and tests the trial conditions:
          action loss falls (mean of the last 3 logged values < mean of the first 3), caption token accuracy is above
          the "always guess the most common target token" level of the run's training data and rises, the gate
          tanh(gamma) leaves its initial 0.0997, no NaN / inf; writes outputs/report/<name>.json
plot    loss curves (action loss, caption loss, caption accuracy, gate) of one or more runs -> PNG

The majority baseline is computed over every training frame of the run's tasks: the caption of the frame's phase,
tokenised as in training, all supervised target positions pooled; baseline = share of the most common target token.

  python -m contextflow.cappro_trial check --run $CP/checkpoints/cappro_l36/m3_trial --task_limit 2 --name m3_trial_check
  python -m contextflow.cappro_trial plot --runs $CP/checkpoints/cappro_l36/run,$CP/checkpoints/pi05lora_l36/run --out x.png
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib

import numpy as np

CP_ROOT = os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro")
GATE_INIT = float(np.tanh(np.float32(0.1)))


def majority_baseline(task_ids: list[int]) -> dict:
    from contextflow import cappro_data
    from libero_icl.episodes import list_episodes

    table = cappro_data.CaptionTable()
    counts = collections.Counter()
    per_position = collections.defaultdict(collections.Counter)
    frames = 0
    for e in list_episodes(f"{cappro_data.CF_ROOT}/data/libero4", task_ids):
        for s in range(e.length):
            f = table.sample_fields(e.task_id, e.ep, s)
            tgt = f["caption_target_tokens"][f["caption_loss_mask"]]
            counts.update(tgt.tolist())
            for p, t in enumerate(tgt.tolist()):
                per_position[p][t] += 1
            frames += 1
    total = sum(counts.values())
    tok, n = counts.most_common(1)[0]
    # a stronger reference: the most common token at each position (knows the position, not the caption)
    pos_correct = sum(c.most_common(1)[0][1] for c in per_position.values())
    return {"frames": frames, "target_tokens": total, "most_common_token": int(tok), "majority_accuracy": n / total,
            "per_position_majority_accuracy": pos_correct / total}


def load_metrics(run: str) -> list[dict]:
    return [json.loads(x) for x in pathlib.Path(run, "metrics.jsonl").read_text().splitlines() if x.strip()]


def check(args) -> None:
    from contextflow import cappro_config

    rows = load_metrics(args.run)
    cfg = json.loads(pathlib.Path(args.run, "train_config.json").read_text().splitlines()[-1])
    tasks = cappro_config.get_config(cfg["name"]).train_task_ids()
    if args.task_limit:
        tasks = tasks[: args.task_limit]
    base = majority_baseline(tasks)
    keys = ("action_loss", "caption_loss", "caption_token_accuracy", "caption_action_gate", "loss", "grad_norm")
    finite = all(np.isfinite(r[k]) for r in rows for k in keys if k in r)
    first, last = rows[:3], rows[-3:]
    mean = lambda rs, k: float(np.mean([r[k] for r in rs]))  # noqa: E731
    acc = [r["caption_token_accuracy"] for r in rows]
    gates = [r["caption_action_gate"] for r in rows]
    times = [r["step_time"] for r in rows[1:]]  # the first logged step includes compilation
    out = {
        "run": args.run, "tasks": tasks, "steps_logged": [rows[0]["step"], rows[-1]["step"]], "majority_baseline": base,
        "action_loss_first3": mean(first, "action_loss"), "action_loss_last3": mean(last, "action_loss"),
        "caption_loss_first3": mean(first, "caption_loss"), "caption_loss_last3": mean(last, "caption_loss"),
        "caption_accuracy_first3": mean(first, "caption_token_accuracy"), "caption_accuracy_last3": mean(last, "caption_token_accuracy"),
        "caption_accuracy_max": max(acc), "gate_init": GATE_INIT, "gate_last": gates[-1], "gate_min": min(gates),
        "gate_max": max(gates), "finite": finite, "step_time_median": float(np.median(times)) if times else None,
        "peak_mem_gb": max(r["peak_mem_gb"] for r in rows),
    }
    out["conditions"] = {
        "action loss falls": out["action_loss_last3"] < out["action_loss_first3"],
        "caption accuracy above the majority level": out["caption_accuracy_last3"] > base["majority_accuracy"] + 0.05,
        "caption accuracy rises": out["caption_accuracy_last3"] > out["caption_accuracy_first3"] + 0.02,
        "gate leaves 0.0997": abs(out["gate_last"] - GATE_INIT) > 1e-4,
        "no NaN": finite,
    }
    out["pass"] = all(out["conditions"].values())
    path = pathlib.Path(CP_ROOT) / "outputs" / "report" / f"{args.name}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "tasks"}, indent=1))


def plot(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = args.runs.split(",")
    keys = [("action_loss", "action loss"), ("caption_loss", "caption loss"),
            ("caption_token_accuracy", "caption token accuracy"), ("caption_action_gate", "tanh(gate)")]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for run in runs:
        rows = load_metrics(run)
        label = "/".join(pathlib.Path(run).parts[-2:])
        steps = np.array([r["step"] for r in rows])
        for ax, (k, title) in zip(axes, keys):
            if k not in rows[0]:
                continue
            v = np.array([r[k] for r in rows])
            w = max(1, args.smooth)
            vs = np.convolve(v, np.ones(w) / w, mode="valid") if len(v) > w else v
            ax.plot(steps[len(steps) - len(vs):], vs, label=label)
            ax.set_title(title)
            ax.set_xlabel("step")
    if args.majority is not None:
        axes[2].axhline(args.majority, color="gray", ls="--", label="most common token")
    for ax in axes:
        ax.legend(fontsize=7)
    axes[0].set_yscale("log")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "plot"])
    p.add_argument("--run", default=None)
    p.add_argument("--runs", default=None)
    p.add_argument("--task_limit", type=int, default=None)
    p.add_argument("--name", default="m3_trial_check")
    p.add_argument("--out", default=None)
    p.add_argument("--smooth", type=int, default=1)
    p.add_argument("--majority", type=float, default=None)
    args = p.parse_args()
    {"check": check, "plot": plot}[args.cmd](args)


if __name__ == "__main__":
    main()

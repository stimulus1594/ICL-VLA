"""Visual check of the segmentation (GOAL.md 3.2): per suite, 5 training-task episodes drawn with a fixed seed; every
segment's first and last top-camera frames with its instruction. -> outputs/report/figures/segments_<suite>.png

  python scripts/segment_figure.py [--names data/subtask_names.json] [--out_dir outputs/report/figures]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import textwrap

import numpy as np

from iv.consts import DATA, HELD_OUT_TASKS, IV, SUITES
from iv.tasks import suite_of


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from iv.build_index import load_index, open_frames

    p = argparse.ArgumentParser()
    p.add_argument("--names", default=str(DATA / "subtask_names.json"))
    p.add_argument("--out_dir", default=str(IV / "outputs" / "report" / "figures"))
    p.add_argument("--per_suite", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    ix, _ = load_index()
    eps = {e["episode_index"]: e for e in ix["episodes"]}
    segs = json.load(open(DATA / "segments.json"))
    names = json.load(open(a.names))["names"]
    top, _ = open_frames()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    chosen = {}
    for suite in SUITES:
        cand = sorted(ep for ep, e in eps.items() if e["task_index"] not in HELD_OUT_TASKS
                      and suite_of(e["task_index"]) == suite and str(ep) in names)
        pick = sorted(rng.sample(cand, min(a.per_suite, len(cand))))
        chosen[suite] = pick
        ncol = max(len(segs[str(ep)]["segments"]) for ep in pick) * 2
        fig, axes = plt.subplots(len(pick), ncol, figsize=(1.9 * ncol, 2.5 * len(pick)), squeeze=False)
        for r, ep in enumerate(pick):
            e = eps[ep]
            ss = segs[str(ep)]["segments"]
            for c in range(ncol):
                axes[r][c].axis("off")
            for j, s in enumerate(ss):
                for k, f in enumerate((s["start"], s["end"] - 1)):
                    ax = axes[r][2 * j + k]
                    ax.imshow(np.asarray(top[e["offset"] + f]))
                    ax.set_title(f"seg {j} {'first' if k == 0 else 'last'} f{f}", fontsize=6)
                axes[r][2 * j].text(0, 250, "\n".join(textwrap.wrap(f"[{s['phase']}] {names[str(ep)][j]}", 34)),
                                    fontsize=6, va="top")
            axes[r][0].text(0, -40, "\n".join(textwrap.wrap(f"ep {ep} task {e['task_index']}: {e['task']}", 80)),
                            fontsize=6.5, va="bottom")
        fig.tight_layout()
        fig.savefig(out / f"segments_{suite}.png", dpi=110)
        plt.close(fig)
    json.dump(chosen, open(out / "segments_episodes.json", "w"), indent=1)
    print(f"wrote {[str(out / f'segments_{s}.png') for s in SUITES]}")


if __name__ == "__main__":
    main()

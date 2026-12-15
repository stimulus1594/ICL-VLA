"""Frame cache data/frames/ (vlm_critic/GOAL.md 3.3): the unified JPEG bytes (vc.frames via vc.sources) of every frame
that a query file references, one npz per episode, so every method and B read identical bytes. Rollout frames are not
cached (their records already store the unified JPEG bytes). Run in vlm_critic/A/env.sh (the Pillow of the rollouts).

  python scripts/cache_frames.py --queries demo_gx_val_done demo_gx_val_sub ... [--workers 64]
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import time

from vc import paths as P
from vc import sources as S


def frames_needed(names: list[str]) -> dict[str, dict[str, set[int]]]:
    need: dict[str, dict[str, set[int]]] = collections.defaultdict(lambda: {"top": set(), "wrist": set()})
    for n in names:
        with open(f"{P.QUERIES}/{n}.jsonl") as f:
            for line in f:
                q = json.loads(line)
                e = q["episode"]
                if q["type"] == "gvl":
                    need[e]["top"].update(q["frames"] + [q["first_frame"]])
                    continue
                need[e]["top"].update(q["top"])
                need[e]["wrist"].update(q["wrist"])
                if q["type"] == "sub":
                    need[q["ref_episode"]]["top"].update(q["ref_top"])
                    need[q["ref_episode"]]["wrist"].update(q["ref_wrist"])
    return {e: v for e, v in need.items() if not e.startswith("rollout:")}


def _one(item):
    eid, fr = item
    p = S.cache_path(eid)
    if os.path.exists(p):
        import numpy as np

        z = np.load(p)
        have = {cam: set(z[f"{cam}_idx"].tolist()) for cam in S.CAMS}
        if all(set(fr[c]) <= have[c] for c in S.CAMS):
            return eid, "kept"
        fr = {c: set(fr[c]) | have[c] for c in S.CAMS}
    S.write_cache(eid, {c: sorted(v) for c, v in fr.items()})
    return eid, "written"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    t0 = time.time()
    need = frames_needed(args.queries)
    n_frames = sum(len(v["top"]) + len(v["wrist"]) for v in need.values())
    print(f"{len(need)} episodes, {n_frames} frames", flush=True)
    items = sorted((e, {c: sorted(v[c]) for c in S.CAMS}) for e, v in need.items())
    stats = collections.Counter()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, (eid, st) in enumerate(pool.imap_unordered(_one, items, chunksize=4)):
            stats[st] += 1
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(items)} ({time.time() - t0:.0f}s) {dict(stats)}", flush=True)
    print(f"done in {time.time() - t0:.0f}s: {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()

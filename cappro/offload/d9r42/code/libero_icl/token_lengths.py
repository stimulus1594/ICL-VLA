"""Token-length statistics of RICL-style text blocks on the regenerated LIBERO demos.

prefix  = "Task: {prompt}, State: {256-bin state};\n"
postfix = "Action: {FAST tokens}|"
Actions go through the same transforms as the model input: optional extra delta transform (first 6 dims minus
state, as pi0_fast_libero was trained), then quantile normalization with the checkpoint's norm stats.

Usage (RICL code base): python -m libero_icl.token_lengths --norm_stats <norm_stats.json> --extra_delta 1 --stride 3
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from libero_icl.episodes import action_chunk
from libero_icl.episodes import list_episodes
from libero_icl.regenerate import parse_ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=None)
    p.add_argument("--task_ids", default="0-69")
    p.add_argument("--norm_stats", required=True)
    p.add_argument("--extra_delta", type=int, default=1)
    p.add_argument("--norm", choices=["zscore", "quantile"], default="zscore")
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()

    import os

    from openpi.models import tokenizer as _tokenizer

    data_dir = args.data_dir or os.path.join(os.environ["ICL_ROOT"], "data", "libero90")
    ns = json.load(open(args.norm_stats))["norm_stats"]

    def normalize(x, stats):
        stats = {k: np.asarray(v)[: x.shape[-1]] for k, v in stats.items()}
        if args.norm == "zscore":
            return (x - stats["mean"]) / (stats["std"] + 1e-6)
        return (x - stats["q01"]) / (stats["q99"] - stats["q01"] + 1e-6) * 2.0 - 1.0

    tok = _tokenizer.FASTTokenizer(max_len=10_000)
    pg = tok._paligemma_tokenizer
    prefix_lens, postfix_lens = [], []
    for ep in list_episodes(data_dir, parse_ids(args.task_ids)):
        states, actions = ep.load("state", mmap=False), ep.load("actions", mmap=False)
        for s in range(0, ep.length, args.stride):
            st = states[s]
            ch = action_chunk(actions, s, args.horizon)
            if args.extra_delta:
                ch[:, :6] -= st[None, :6]
            st_n = normalize(st, ns["state"])
            ch_n = normalize(ch, ns["actions"])
            disc = np.digitize(st_n, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            prefix = f"Task: {ep.prompt.lower().strip()}, State: {' '.join(map(str, disc))};\n"
            prefix_lens.append(len(pg.encode(prefix, add_bos=True)))
            fast = tok._fast_tokenizer(ch_n[None])[0]
            postfix_lens.append(len(pg.encode("Action: ")) + len(fast) + len(pg.encode("|")))
    for name, v in [("prefix", prefix_lens), ("postfix", postfix_lens)]:
        v = np.array(v)
        print(f"{name}: n={len(v)} mean={v.mean():.1f} p99={np.percentile(v, 99):.0f} p999={np.percentile(v, 99.9):.0f} max={v.max()}")


if __name__ == "__main__":
    main()

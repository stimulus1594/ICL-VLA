"""Write RICL per-block norm stats from a checkpoint's norm_stats.json.

RICL normalizes every block with the same statistics (scripts/setup_norm_states_for_ricl.py,
convert_simple_norm_stats_to_retrieved_and_query_norm_stats). For the LIBERO port the statistics are the ones the
initial checkpoint was trained with (pi0_fast_libero: physical-intelligence/libero), so the fine-tuned model keeps the
action/state token distribution it already knows.

Usage:
  python -m libero_icl.make_norm_stats --src $ICL_ROOT/checkpoints/pi0_fast_libero/assets/physical-intelligence/libero/norm_stats.json \
      --dst $ICL_ROOT/assets/pi0_fast_libero_ricl/physical-intelligence/libero/norm_stats.json --num_retrieved 4
"""

from __future__ import annotations

import argparse
import json
import pathlib


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--num_retrieved", type=int, default=4)
    args = p.parse_args()
    base = json.load(open(args.src))["norm_stats"]
    out = {}
    for key in ("state", "actions"):
        for i in range(args.num_retrieved):
            out[f"retrieved_{i}_{key}"] = base[key]
        out[f"query_{key}"] = base[key]
    dst = pathlib.Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"norm_stats": out}, indent=2))
    print(f"wrote {dst} ({len(out)} keys)")


if __name__ == "__main__":
    main()

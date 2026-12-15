"""M2: train one model on the feature bank.

  python scripts/m2_train.py --preset critic            # full critic
  python scripts/m2_train.py --preset critic_no_act     # ablations: no_act / no_sub / no_val
  python scripts/m2_train.py --preset value_dgac        # baseline: success (value) head only, DGAC target
  python scripts/m2_train.py --preset progress_reg      # baseline: supervised subtask-progress regression
  python scripts/m2_train.py --preset critic --name critic_g98 --set gamma=0.98   # sweep variants
Writes outputs/models/<name>/{config.json, train_log.jsonl, model.pt}.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses

from crit.train import Config, train

PRESETS = {
    "critic": {},
    "critic_no_act": {"w_act": 0.0},
    "critic_no_sub": {"w_sub": 0.0},
    "critic_no_val": {"w_val": 0.0},
    "value_dgac": {"method": "value", "w_nce": 0.0, "w_sub": 0.0, "w_act": 0.0, "w_val": 1.0},
    "progress_reg": {"method": "progress", "w_nce": 0.0, "w_sub": 0.0, "w_act": 0.0, "w_val": 0.0,
                     "src_w": (1.0, 0.0, 0.0)},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides of crit.train.Config")
    args = ap.parse_args()
    kw = dict(PRESETS[args.preset])
    for s in args.set:
        k, v = s.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        kw[k] = v
    kw["name"] = args.name or args.preset
    fields = {f.name for f in dataclasses.fields(Config)}
    unknown = set(kw) - fields
    if unknown:
        raise SystemExit(f"unknown config keys {unknown}")
    train(Config(**kw))


if __name__ == "__main__":
    main()

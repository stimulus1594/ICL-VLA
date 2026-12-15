"""Machine D (GOAL_D.md 9, D-M3 / 8): how far demo_img and PaliGemma/img of a vid_*_ds checkpoint moved from pi05_base's
SigLIP. Per tensor: whether it changed, the relative L2 change |new - base| / |base|, the max absolute change and the
fraction of changed elements.

  source $VID/env_D.sh; cd $VID/code_D
  JAX_PLATFORMS=cpu python $VID/logs/D/scripts/demo_img_check.py --checkpoint .../vid_a_ds/smoke/299 --out .../x.json
"""

from __future__ import annotations

import argparse
import json
import socket
import time

import flax.traverse_util as traverse_util
import numpy as np


def main() -> None:
    from contextflow import config as _config
    from openpi.models import model as _model

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="<ckpt>/<step> (the params directory is <step>/params)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    t0 = time.time()
    base = traverse_util.flatten_dict(_model.restore_params(_config.PI05_BASE, restore_type=np.ndarray), sep="/")
    base = {k[len("PaliGemma/img/"):]: v for k, v in base.items() if k.startswith("PaliGemma/img/")}
    new = traverse_util.flatten_dict(_model.restore_params(f"{args.checkpoint}/params", restore_type=np.ndarray), sep="/")
    out = {"checkpoint": args.checkpoint, "base": _config.PI05_BASE, "host": socket.gethostname(),
           "time_utc": time.strftime("%F %T", time.gmtime()), "towers": {}}
    for tower in ("demo_img", "PaliGemma/img"):
        rows = {}
        for k, b in base.items():
            n = np.asarray(new[f"{tower}/{k}"], np.float32)
            b = np.asarray(b, np.float32)
            d = n - b
            rows[k] = {"shape": list(b.shape), "dtype": str(new[f"{tower}/{k}"].dtype), "changed": bool(np.any(d != 0)),
                       "frac_elements_changed": float(np.mean(d != 0)),
                       "rel_l2_change": float(np.linalg.norm(d) / (np.linalg.norm(b) + 1e-12)),
                       "max_abs_change": float(np.abs(d).max())}
        rel = [r["rel_l2_change"] for r in rows.values()]
        out["towers"][tower] = {"tensors": len(rows), "changed": sum(r["changed"] for r in rows.values()),
                                "rel_l2_change_min": min(rel), "rel_l2_change_median": float(np.median(rel)),
                                "rel_l2_change_max": max(rel), "per_tensor": rows}
        s = out["towers"][tower]
        print(f"{tower}: {s['changed']}/{s['tensors']} tensors changed from pi05_base's SigLIP; relative L2 change "
              f"min {s['rel_l2_change_min']:.2e}, median {s['rel_l2_change_median']:.2e}, max {s['rel_l2_change_max']:.2e}")
    # the two towers also differ from each other (they are trained separately)
    diff = {k: float(np.linalg.norm(np.asarray(new[f"demo_img/{k}"], np.float32) - np.asarray(new[f"PaliGemma/img/{k}"], np.float32))
                     / (np.linalg.norm(np.asarray(base[k], np.float32)) + 1e-12)) for k in base}
    out["demo_img_vs_img_rel_l2"] = diff
    print(f"demo_img vs PaliGemma/img: {sum(v > 0 for v in diff.values())}/{len(diff)} tensors differ, "
          f"relative L2 median {np.median(list(diff.values())):.2e}")
    out["seconds"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

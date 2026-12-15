"""Export the raw (non-EMA) weights of a run trained with --ema_decay.

openpi's save_state stores the EMA as the `params` item and the raw weights inside `train_state`. This writes the raw weights
as a stand-alone checkpoint (params + assets) that policy.py / eval_libero load like any other:

  python -m contextflow.export_raw --checkpoint .../cf_a/run/19999 --out .../cf_a/run_raw/19999
"""

from __future__ import annotations

import argparse
import pathlib
import shutil

import jax
import numpy as np
import orbax.checkpoint as ocp


def export(src: str, dst: str) -> None:
    src_p, dst_p = pathlib.Path(src).resolve(), pathlib.Path(dst).resolve()
    with ocp.PyTreeCheckpointer() as ckptr:
        meta = ckptr.metadata(src_p / "train_state")
        if not meta["params"]:
            raise SystemExit(f"{src}: train_state has no params (run was trained without EMA)")
        tree = dict(meta.tree) if hasattr(meta, "tree") else dict(meta)
        ra = jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), tree)
        raw = ckptr.restore(src_p / "train_state", ocp.args.PyTreeRestore(item=tree, restore_args=ra))["params"]
        dst_p.mkdir(parents=True, exist_ok=True)
        ckptr.save(dst_p / "params", {"params": raw}, force=True)
    if (src_p / "assets").exists() and not (dst_p / "assets").exists():
        shutil.copytree(src_p / "assets", dst_p / "assets")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    export(a.checkpoint, a.out)

"""Write the raw (non-EMA) weights of a checkpoint trained with an EMA as a separate inference checkpoint.

With ema_decay set, openpi's checkpoint code stores the EMA weights as `params` (what inference loads) and the raw
weights in `train_state`. This copies train_state's params (and the norm-stats assets) to OUT, so the raw weights
of the same run can be evaluated with the same commands.

  source icl/env.sh openpi
  python -m openpi_icl.raw_params <run>/9999 <run>_raw/9999      # -> <run>_raw/9999/{params,assets}
"""

from __future__ import annotations

import argparse
import pathlib
import shutil

import jax
import numpy as np
import orbax.checkpoint as ocp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", help="checkpoint step directory with params/, train_state/, assets/")
    p.add_argument("out", help="output step directory (must not exist)")
    args = p.parse_args()
    src, out = pathlib.Path(args.checkpoint).resolve(), pathlib.Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(out)
    with ocp.PyTreeCheckpointer() as ckptr:
        meta = ckptr.metadata(src / "train_state")
        if not meta.get("params"):
            raise ValueError(f"{src} was trained without an EMA: its train_state has no params (they are in params/)")
        item = {"params": meta["params"]}  # restore only the raw weights, not the optimizer state
        raw = ckptr.restore(src / "train_state", ocp.args.PyTreeRestore(
            item=item, restore_args=jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item),
            transforms={}))["params"]
        out.mkdir(parents=True)
        ckptr.save(out / "params", args=ocp.args.PyTreeSave({"params": raw}))
    shutil.copytree(src / "assets", out / "assets")
    print(f"wrote the raw weights of {src} to {out}")


if __name__ == "__main__":
    main()

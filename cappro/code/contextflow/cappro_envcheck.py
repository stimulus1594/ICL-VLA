"""M0 (cappro GOAL.md 10): the modules this project needs import under cappro/env.sh; prints version and file of each,
and where openpi comes from (it must be the merged tree). openpi.training.checkpoints / data_loader are imported after
contextflow.cappro_compat, as contextflow.train does (without it they fail in the merged tree, see that module).

  source $CP/env.sh; cd $CP/code; JAX_PLATFORMS=cpu python -m contextflow.cappro_envcheck
"""

from __future__ import annotations

import importlib
import json
import os
import socket
import sys
import time

MODULES = [
    "jax", "jaxlib", "flax", "orbax.checkpoint", "optax", "numpy", "torch", "sentencepiece", "av", "h5py", "augmax", "PIL",
    "openpi_client.image_tools", "openpi.models.pi0", "openpi.models.pi0_config", "openpi.models.tokenizer",
    "openpi.policies.support_video", "contextflow.cappro_compat", "openpi.training.checkpoints",
    "openpi.training.data_loader", "contextflow.model",
    "contextflow.data", "contextflow.train", "contextflow.policy", "contextflow.vid_eval", "libero_icl.eval_libero",
    "libero.libero", "robosuite", "mujoco", "eicl.cf_colorspace_eval",
]


def main() -> None:
    rows, failed = [], []
    for m in MODULES:
        try:
            x = importlib.import_module(m)
            rows.append({"module": m, "version": str(getattr(x, "__version__", "")), "file": getattr(x, "__file__", "")})
        except Exception as e:  # report every failure, not only the first
            failed.append({"module": m, "error": f"{type(e).__name__}: {e}"})
    for r in rows:
        print(f"{r['module']:32s} {r['version']:12s} {r['file']}")
    for f in failed:
        print(f"FAILED {f['module']}: {f['error']}")
    import openpi

    merged = os.path.join(os.environ.get("CP_ROOT", ""), "code", "third_party", "openpi", "src", "openpi")
    out = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "python": sys.version,
           "openpi_dir": os.path.dirname(openpi.__file__), "openpi_is_merged_tree": os.path.dirname(openpi.__file__) == merged,
           "modules": rows, "failed": failed}
    print(f"openpi from {out['openpi_dir']} (merged tree: {out['openpi_is_merged_tree']}); {len(rows)} ok, {len(failed)} failed")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(out, f, indent=1)
    sys.exit(1 if failed or not out["openpi_is_merged_tree"] else 0)


if __name__ == "__main__":
    main()

"""Which tensors of a new model merge_pretrained takes from a checkpoint (libero_latent GOAL_e71.md section 1.2).

merge_report applies merge_pretrained's rule (same path, demo_img/* from PaliGemma/img/*, same shape, not a random
context-expert layer) to the shapes only. train.py writes the result to <checkpoint_dir>/param_report.json whenever it
starts from init_params; the tests check that it names exactly the tensors merge_pretrained copies.
"""

from __future__ import annotations

import flax.traverse_util as traverse_util
import numpy as np


def _shape(v) -> tuple:
    return tuple(int(x) for x in getattr(v, "shape", np.shape(v)))


def merge_report(config, model_params: dict, ckpt_params: dict) -> dict:
    flat = traverse_util.flatten_dict(model_params, sep="/")
    ck = traverse_util.flatten_dict(ckpt_params, sep="/")
    loaded, new, shape_mismatch, random_ctx, used = [], [], [], [], set()
    for k, v in flat.items():
        src = "PaliGemma/img/" + k[len("demo_img/"):] if k.startswith("demo_img/") else k
        if src not in ck:
            new.append(k)
        elif _shape(ck[src]) != _shape(v):
            shape_mismatch.append(k)
        elif config.is_random_ctx_param(k):
            random_ctx.append(k)
        else:
            loaded.append(k)
            used.add(src)
    unused = sorted(k for k in ck if k not in used)

    def size(keys, table):
        return int(sum(np.prod(_shape(table[k])) for k in keys))

    def top(keys):  # tensors grouped by their first path component
        out: dict[str, int] = {}
        for k in keys:
            out[k.split("/")[0]] = out.get(k.split("/")[0], 0) + 1
        return out

    return {
        "model_tensors": len(flat), "checkpoint_tensors": len(ck),
        "loaded": len(loaded), "loaded_params": size(loaded, flat),
        "new": len(new), "new_params": size(new, flat), "new_by_module": top(new),
        "shape_mismatch": shape_mismatch, "random_ctx": len(random_ctx),
        "checkpoint_unused": unused, "all_checkpoint_tensors_loaded": not unused,
        "new_tensors": sorted(new), "loaded_tensors": sorted(loaded),
    }

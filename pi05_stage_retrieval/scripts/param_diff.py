"""M1: parameter / shape inventory of the four models (GOAL.md 6.2): per top-level module the number of parameters,
and every parameter whose path or shape differs between G (global layout) and B / R / K (micro layout); the demo input
arrays and masks. eval_shape only (no weights). -> outputs/m1/param_diff.json"""
import json, os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import numpy as np
from flax import nnx
from flax import traverse_util
from contextflow import config as _config

def shapes(name):
    cfg = _config.get_config(name)
    m = nnx.eval_shape(lambda: cfg.model.create(jax.random.key(0)))
    st = nnx.state(m, nnx.Param).to_pure_dict()
    return {k: tuple(v.shape) for k, v in traverse_util.flatten_dict(st, sep="/").items()}

S = {m: shapes(f"psr_{m}") for m in "bgrk"}
def count(d, prefix=""):
    return int(sum(int(np.prod(s)) for k, s in d.items() if k.startswith(prefix)))
tops = sorted({k.split("/")[0] for d in S.values() for k in d})
res = {"total_params": {m.upper(): count(d) for m, d in S.items()},
       "per_module": {t: {m.upper(): count(d, t + "/") for m, d in S.items()} for t in tops},
       "r_k_b_identical_shapes": S["r"] == S["k"] == S["b"],
       "only_in_G": {k: s for k, s in S["g"].items() if k not in S["k"]},
       "only_in_micro": {k: s for k, s in S["k"].items() if k not in S["g"]},
       "same_path_different_shape": {k: [S["g"][k], S["k"][k]] for k in S["g"] if k in S["k"] and S["g"][k] != S["k"][k]},
       "demo_inputs": {"G": {"demo_images": "cam -> [b, 8, 224, 224, 3] uint8", "demo_state": "[b, 128, 8]",
                             "demo_actions": "[b, 128, 7]", "demo_mask": "[b] (False = no demonstration: L0, all 128 tokens masked)"},
                       "B/R/K": {"demo_images": "cam -> [b, 3, 224, 224, 3] uint8 (start frames)", "demo_state": "[b, 3, 8] (start states)",
                                 "demo_actions": "[b, 3, 25, 7]", "demo_slot_mask": "[b, 3] (False = empty slot, masked in every compressor cross-attention)",
                                 "demo_mask": "[b] = any(slot mask) (B: always False)"},
                       "tokens": "both: 2 x 32 image + 32 state + 32 action = 128 demonstration tokens"},
       "position_codes": {"G": "Perceiver.pos: images 8 frame positions, state / actions 128 step positions (one time axis each)",
                          "micro": "MicroPerceiver.seg: slot id 0-2 for images, states and actions; MicroPerceiver.step: "
                                   "step 0-24 inside a slot for the actions only (states have one position per slot); "
                                   "camera embedding as in CF*"}}
os.makedirs("/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval/outputs/m1", exist_ok=True)
json.dump(res, open("/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval/outputs/m1/param_diff.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_module"}, indent=1))
print({t: v for t, v in res["per_module"].items() if len(set(v.values())) > 1})

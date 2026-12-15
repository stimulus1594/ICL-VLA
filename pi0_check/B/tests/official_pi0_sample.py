"""Optional check of GOAL.md 4.2: cf_official's pi0.Pi0 (code_official, c6dee89, read only) on the parameters and inputs
that pi0_check/B/code/contextflow/tests/test_pi0_check.py::test_official_fork_sample_actions saved; writes
<dir>/official_actions.npy. Run by that test in a separate process:

  PYTHONPATH=cf_official/code_official/src:pi0_check/B/lib/pb_site JAX_PLATFORMS=cpu \
    cf_official/tools/fallback_env/bin/python pi0_check/B/tests/official_pi0_sample.py <dir>
"""

from __future__ import annotations

import pathlib
import sys

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np

import openpi
from openpi.models import model as _model
from openpi.models import pi0


def main(d: pathlib.Path) -> None:
    assert "/cf_official/code_official/src/" in openpi.__file__, openpi.__file__
    print(f"openpi from {openpi.__file__}, jax {jax.__version__}")
    cfg = pi0.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=50, max_token_len=48,
                        dtype="float32")
    model = cfg.create(jax.random.key(0))
    graphdef, state = nnx.split(model)
    flat = traverse_util.flatten_dict(state.to_pure_dict(), sep="/")
    params = dict(np.load(d / "params.npz"))
    only_official, only_ours = sorted(set(flat) - set(params)), sorted(set(params) - set(flat))
    shapes = sorted(k for k in set(flat) & set(params) if tuple(flat[k].shape) != tuple(params[k].shape))
    print(f"parameters: official {len(flat)}, ours {len(params)}; only official {only_official}; only ours {only_ours}; "
          f"shape differences {shapes}")
    assert not only_official and not only_ours and not shapes
    state.replace_by_pure_dict(traverse_util.unflatten_dict({k: jnp.asarray(v) for k, v in params.items()}, sep="/"))
    model = nnx.merge(graphdef, state)
    x = dict(np.load(d / "inputs.npz"))
    keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    obs = _model.Observation(images={k: jnp.asarray(x[f"image/{k}"]) for k in keys},
                             image_masks={k: jnp.asarray(x[f"image_mask/{k}"]) for k in keys},
                             state=jnp.asarray(x["state"]), tokenized_prompt=jnp.asarray(x["tokenized_prompt"]),
                             tokenized_prompt_mask=jnp.asarray(x["tokenized_prompt_mask"]))
    rng = jax.random.wrap_key_data(jnp.asarray(x["rng"]))
    actions = np.asarray(model.sample_actions(rng, obs, num_steps=10))
    np.save(d / "official_actions.npy", actions)
    print(f"official sample_actions {actions.shape}, max abs {np.abs(actions).max():.4f}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))

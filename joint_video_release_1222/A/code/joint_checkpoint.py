"""Single-tree checkpoint helpers for the A joint policy.

The old vid_a_robot tree is loaded first, the joint namespace is attached, and
then the entire NNX state is restored/saved as one Orbax pytree.  No second
policy or runtime adapter is stored in the checkpoint.
"""
from __future__ import annotations
import hashlib, json, pathlib, time
import jax
import jax.numpy as jnp
from flax import nnx
import orbax.checkpoint as ocp
from openpi.models import model as openpi_model
from contextflow import config as cfgmod
import policy_bridge

def _strip_nnx_value(x):
    """Orbax TrainState serializes each NNX variable as ``{value: leaf}``."""
    if isinstance(x,dict):
        if set(x)=={"value"}:
            return _strip_nnx_value(x["value"])
        return {k:_strip_nnx_value(v) for k,v in x.items()}
    return x


def load_joint(base_checkpoint=None, joint_checkpoint=None, config_name="vid_a_robot"):
    """Load one complete tree, optionally without the frozen base on disk.

    ``base_checkpoint`` is retained for compatibility with development runs.
    A release candidate contains every base and ``joint/*`` leaf under its
    ``params`` item, so a fresh graph is sufficient for a self-contained cold
    start after the old checkpoint and datasets have been removed.
    """
    cfg=cfgmod.get_config(config_name)
    if base_checkpoint is None:
        model=cfg.model.create(jax.random.key(1222))
    else:
        params=openpi_model.restore_params(str(pathlib.Path(base_checkpoint)/"params"),dtype=jnp.bfloat16)
        model=cfg.model.load(params)
    policy_bridge.attach(model,token_width=2048,seed=1222,hidden=192)
    if joint_checkpoint is not None:
        item=pathlib.Path(joint_checkpoint).resolve()
        if item.name != "params": item=item/"params"
        restored=ocp.PyTreeCheckpointer().restore(str(item))
        # openpi's composite saver stores the inference tree under a single
        # `params` item; direct dev snapshots store the pure dict at root.
        if isinstance(restored,dict) and set(restored)=={"params"}:
            restored=restored["params"]
        restored=_strip_nnx_value(restored)
        graph,state=nnx.split(model)
        state.replace_by_pure_dict(restored)
        model=nnx.merge(graph,state)
    return model,cfg


def save_joint(model,out,metadata=None):
    out=pathlib.Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    state=nnx.state(model).to_pure_dict()
    ocp.PyTreeCheckpointer().save(str(out/'params'),state)
    tree=nnx.state(model,nnx.Param).to_pure_dict()
    leaves=jax.tree_util.tree_leaves(tree)
    meta=dict(schema="joint-video-1222-single-tree-v1",config="vid_a_robot",
              joint_namespace=True,param_leaves=len(leaves),saved_utc=time.time(),
              metadata=metadata or {})
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,default=str)+'\n')
    return meta

"""Export a self-contained inference params tree from an FSDP checkpoint.

The source train-state checkpoint is topology-specific and contains optimizer
state.  This exporter restores it once on the training mesh, gathers the full
NNX parameter tree to host arrays, and writes only the single ``params`` item
plus the small runtime files used by the candidate bundle.
"""
from __future__ import annotations
import argparse, json, pathlib, shutil, time
import jax
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from joint_checkpoint import load_joint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=pathlib.Path)
    ap.add_argument("output", type=pathlib.Path)
    ap.add_argument("--steps", type=int, required=True)
    a = ap.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model, _ = load_joint(None, a.checkpoint.resolve())
    tree = nnx.state(model).to_pure_dict()
    tree = jax.tree.map(lambda x: np.asarray(jax.device_get(x)), tree)
    ocp.PyTreeCheckpointer().save(str(out / "params"), tree)
    (out / "manifest.json").write_text(json.dumps({
        "schema": "joint-video-1222-single-tree-v1",
        "config": "vid_a_robot",
        "joint_namespace": True,
        "self_contained": True,
        "source_checkpoint": str(a.checkpoint.resolve()),
        "steps": a.steps,
        "saved_utc": time.time(),
        "mesh_devices": len(jax.local_devices()),
    }, indent=2) + "\n")
    # The runtime files are copied by the release wrapper.  Keeping this tool
    # focused on parameters makes accidental inclusion of host caches harder.
    print(json.dumps({"output": str(out), "devices": len(jax.local_devices()), "steps": a.steps}))


if __name__ == "__main__":
    main()

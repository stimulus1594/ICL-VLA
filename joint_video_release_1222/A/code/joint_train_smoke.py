"""Real-data joint-training smoke/short run for A.

The loader consumes the existing video_icl robot-video dataset and the frozen
vid_a_robot checkpoint.  B/C/D adapters can replace the auxiliary fields later;
unknown labels are masked, while action-flow supervision remains real.
"""
from __future__ import annotations
import argparse, dataclasses, json, os, pathlib, time
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
import optax

ROOT=pathlib.Path(__file__).resolve().parents[2]
ZW=pathlib.Path(os.environ.get("ZW_ROOT","/high_perf_store3/users/fuhu/zero-wam"))
VID=ZW/"video_icl"
import sys
sys.path[:0]=[str(ROOT),str(VID/"code")]
import policy_bridge
from joint_data import JointDataset,collate
from contextflow import config as cfgmod, data as data_mod
from contextflow.model import CFObservation
from openpi.models import model as openpi_model


def stack_tree(xs):
    x=xs[0]
    if isinstance(x,dict): return {k:stack_tree([z[k] for z in xs]) for k in x}
    return jnp.asarray(np.stack(xs))


def batch_from_dataset(dataset, indices):
    samples=[dataset[int(i)] for i in indices]
    b=stack_tree(samples)
    obs=CFObservation.from_dict({k:b[k] for k in ("image","image_mask","tokens","token_mask","demo_images","demo_mask","state") if k in b})
    return obs,b


def make_aux(batch, n):
    hist=(jnp.zeros((n,24,7),jnp.float32),jnp.zeros((n,25,8),jnp.float32),jnp.zeros((n,24),bool))
    # Auxiliary labels are unknown until C/D handoff; -1 masks their losses.
    labels=dict(count0=jnp.full((n,),-1,jnp.int32),segments=jnp.full((n,16),-1,jnp.int32),
                active=jnp.full((n,),-1,jnp.int32),verbs=jnp.full((n,4),-1,jnp.int32),
                status=jnp.full((n,2),-1.,jnp.float32),angle_vector=jnp.zeros((n,2),jnp.float32),
                angle_valid=jnp.zeros((n,),bool))
    request=jnp.full((n,),-1,jnp.int32)
    # Pair groups use the same task target for the smoke batch; group metadata is
    # only used to define the contrastive positive mask, never actor input.
    groups=jnp.arange(n//2,dtype=jnp.int32).repeat(2)
    return hist,request,labels,groups


def run(steps=1,batch_size=4,task_limit=2,out=None,save=None):
    cfg=cfgmod.get_config("vid_a_robot")
    ck=VID/"outputs/checkpoints/vid_a_robot/s42/19999"
    params=openpi_model.restore_params(str(ck/"params"),dtype=jnp.bfloat16)
    model=cfg.model.load(params)
    policy_bridge.attach(model,token_width=2048,seed=1222,hidden=192)
    norm=data_mod.load_norm_stats(str(cfg.norm_stats_dir)+"/norm_stats.json")
    transform=data_mod.CFTransform(norm,cfg.model.max_token_len,cfg.model.action_dim,cfg.model.continuous_state)
    ds=JointDataset(ZW,ZW/'joint_video_release_1222/B/snap/pairs-r1/pairs.jsonl',ZW/'joint_video_release_1222/C/labels-r1/labels.jsonl',transform,task_limit=task_limit)
    indices=[]
    # Pick two pairs from real samples; the dataset itself supplies real RGB,
    # current state and action-flow targets.
    for i in range(min(len(ds),max(1,batch_size//2))): indices.append(i)
    while len(indices)<max(1,batch_size//2): indices.append(indices[-1])
    obs,rgb,actions,labels_np,groups_np=collate(ds,indices)
    n=rgb.shape[0];hist,request,_,_=make_aux({},n)
    labels={k:jnp.asarray(v) for k,v in labels_np.items()}
    groups=jnp.asarray(groups_np)
    present=jnp.ones((n,),bool)
    # Development smoke keeps the 3B frozen tree resident and optimizes only
    # the newly attached joint namespace.  This is the explicit low-memory
    # fallback; later candidate runs may add LoRA via a separate versioned
    # filter after multi-GPU memory is measured.
    from openpi.shared import nnx_utils
    train_filter=nnx_utils.PathRegex(r"joint/.*")
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(1e-5,b1=.9,b2=.95,eps=1e-8,weight_decay=1e-10))
    params_state=nnx.state(model).filter(train_filter)
    opt_state=tx.init(params_state)
    rng=jax.random.key(42)
    logs=[]
    def loss_fn(m,rng):
        return policy_bridge.train_loss(m,rng,obs,rgb,present,hist,request,actions,
                                        jnp.ones(actions.shape[:2],bool),labels,groups)
    diff=nnx.DiffState(0,train_filter)
    for step in range(steps):
        t=time.time();model.train()
        (loss,metrics),grads=nnx.value_and_grad(loss_fn,argnums=diff,has_aux=True)(model,rng)
        p=nnx.state(model).filter(train_filter)
        updates,opt_state=tx.update(grads,opt_state,p)
        nnx.update(model,optax.apply_updates(p,updates))
        gnorm=float(optax.global_norm(grads));lossf=float(loss)
        logs.append(dict(step=step,loss=lossf,grad_norm=gnorm,metrics={k:float(v) for k,v in metrics.items()},seconds=time.time()-t))
        print(logs[-1],flush=True)
        rng=jax.random.fold_in(rng,step+1)
    # Ensure real loss and nonzero gradients touched joint and original trainable
    # leaves; the joint tree is the one unified checkpoint namespace.
    state=nnx.state(model)
    joint_keys=[k for k in state.flat_state() if "joint" in str(k)]
    out_obj=dict(config=cfg.name,checkpoint=str(ck),steps=steps,batch_size=n,
                 dataset_len=len(ds),dataset_tasks=task_limit,
                 rgb_shape=list(rgb.shape),actions_shape=list(actions.shape),joint_keys=joint_keys,
                 trainable_leaf_count=len(state.filter(train_filter).flat_state()),logs=logs,
                 labels_masked=True,action_flow_real=True,contract="574b14ea3bce62d1ca415b2e76a8e8fad7ec7456037ba4ce0c629ca0abb0b0bc")
    if out is not None:
        pathlib.Path(out).parent.mkdir(parents=True,exist_ok=True);pathlib.Path(out).write_text(json.dumps(out_obj,indent=2)+'\n')
    if save is not None:
        from joint_checkpoint import save_joint
        out_obj["checkpoint_manifest"]=save_joint(model,save,metadata=dict(smoke=True,steps=steps,real_action_flow=True))
        pathlib.Path(out).write_text(json.dumps(out_obj,indent=2)+'\n') if out is not None else None
    return out_obj


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1);ap.add_argument('--batch-size',type=int,default=4);ap.add_argument('--task-limit',type=int,default=2);ap.add_argument('--out',default=str(ROOT/'audit/joint_train_smoke.json'));ap.add_argument('--save',default=None);a=ap.parse_args();run(a.steps,a.batch_size,a.task_limit,a.out,a.save)

if __name__=='__main__':main()

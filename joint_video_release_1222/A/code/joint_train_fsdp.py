"""A's real-data joint trainer, derived from video_icl's FSDP trainer.

The first version intentionally trains the new joint namespace while keeping
the 3B base frozen.  The same loss consumes B's video-only dataset; C/D labels
replace the masked auxiliary tensors when their verified adapters are enabled.
"""
from __future__ import annotations
import argparse, dataclasses, functools, json, logging, os, pathlib, sys, time
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import common_utils
import etils.epath as epath

from contextflow import config as cfgmod
from contextflow import train as base
from contextflow.model import merge_pretrained
from joint_data import JointDataset, RetryAngleDataset, collate as joint_collate
from openpi.models import model as openpi_model
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as checkpoints
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
from openpi.training import optimizer as optimizer_mod

ROOT=pathlib.Path(__file__).resolve().parents[2]
ZW=pathlib.Path(os.environ.get("ZW_ROOT","/high_perf_store3/users/fuhu/zero-wam"))
# Make the frozen JV-1222 bridge explicit instead of relying on the caller's
# PYTHONPATH.  The release trainer and the candidate runtime use this same API.
sys.path.insert(0, str(ZW/'joint_video_1222'))
import policy_bridge
VID_CHECKPOINT=ZW/"video_icl/outputs/checkpoints/vid_a_robot/s42/19999"


def train_filter():
    return nnx_utils.PathRegex(r"joint/.*")


def init_state(config, init_rng, mesh, *, resume=False):
    tx=optimizer_mod.create_optimizer(config.optimizer,config.lr_schedule,weight_decay_mask=None)
    filt=train_filter()
    def init(rng,partial=None):
        rng,model_rng=jax.random.split(rng)
        model=config.model.create(model_rng)
        policy_bridge.attach(model,token_width=2048,seed=1222,hidden=192)
        if partial is not None:
            graph,state=nnx.split(model)
            state.replace_by_pure_dict(merge_pretrained(config.model,state.to_pure_dict(),partial))
            model=nnx.merge(graph,state)
        params=nnx.state(model)
        return training_utils.TrainState(step=0,params=params,model_def=nnx.graphdef(model),tx=tx,
                                         opt_state=tx.init(params.filter(filt)),ema_decay=None,ema_params=None)
    shape=jax.eval_shape(init,init_rng)
    state_sharding=sharding.fsdp_sharding(shape,mesh,log=True)
    if resume:return shape,state_sharding
    replicated=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    partial=openpi_model.restore_params(str(VID_CHECKPOINT/"params"),restore_type=np.ndarray)
    state=jax.jit(init,in_shardings=replicated,out_shardings=state_sharding)(init_rng,partial)
    return state,state_sharding


def train_step(config,rng,state,batch):
    model=nnx.merge(state.model_def,state.params);model.train();filt=train_filter()
    if isinstance(batch,dict) and "obs" in batch:
        obs,rgb,present,history,request,actions,step_mask,labels,groups=(batch[k] for k in ("obs","rgb","present","history","request","actions","step_mask","labels","groups"))
        d_history=batch.get("d_history")
        d_angle=batch.get("d_angle")
        d_angle_valid=batch.get("d_angle_valid")
    else:
        obs,actions=batch
        n=actions.shape[0]
        history=(jnp.zeros((n,24,7),jnp.float32),jnp.zeros((n,25,8),jnp.float32),jnp.zeros((n,24),bool))
        request=jnp.full((n,),-1,jnp.int32)
        labels=dict(count0=jnp.full((n,),-1,jnp.int32),segments=jnp.full((n,16),-1,jnp.int32),
                    active=jnp.full((n,),-1,jnp.int32),verbs=jnp.full((n,4),-1,jnp.int32),
                    status=jnp.full((n,2),-1.,jnp.float32),angle_vector=jnp.zeros((n,2)),angle_valid=jnp.zeros((n,),bool))
        groups=jnp.zeros((n,),jnp.int32)
        d_history=(jnp.zeros((n,24,7),jnp.float32),jnp.zeros((n,25,8),jnp.float32),jnp.zeros((n,24),bool))
        d_angle=jnp.zeros((n,2),jnp.float32); d_angle_valid=jnp.zeros((n,),bool)
        rgb=obs.demo_images["video"]
        present=jnp.ones((actions.shape[0],),bool)
        step_mask=jnp.ones(actions.shape[:2],bool)
    def loss_fn(m,rr):
        base_loss,metrics=policy_bridge.train_loss(m,rr,obs,rgb,present,history,request,actions,
                                                   step_mask,labels,groups)
        d_loss=policy_bridge.retry_angle_loss(m,d_history,d_angle,d_angle_valid)
        # D's target is a genuine failure-history angle label, but it has no
        # exact B RGB/target scene key.  Keep it as an explicit auxiliary term
        # instead of silently treating an approximate join as action supervision.
        return base_loss + jnp.float32(.10)*d_loss, dict(metrics,d_angle=d_loss)
    diff=nnx.DiffState(0,filt)
    rng2=jax.random.fold_in(rng,state.step)
    (loss,metrics),grads=nnx.value_and_grad(loss_fn,argnums=diff,has_aux=True)(model,rng2)
    params=nnx.state(model).filter(filt)
    updates,newopt=state.tx.update(grads,state.opt_state,params)
    newparams=optax.apply_updates(params,updates);nnx.update(model,newparams);full=nnx.state(model)
    out=dataclasses.replace(state,step=state.step+1,params=full,opt_state=newopt)
    return out,dict(loss=loss,grad_norm=optax.global_norm(grads),flow=metrics["flow"],align=metrics["align"],d_angle=metrics["d_angle"])


def main(cfg,steps=None):
    base.init_logging();config=cfg
    if steps is not None:config=dataclasses.replace(config,num_train_steps=steps)
    # Smoke/short run defaults are explicit and logged in train_config.json.
    mesh=sharding.make_mesh(config.fsdp_devices)
    data_sharding=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    # Always instantiate the original loader for checkpoint assets; r1 mode
    # replaces its batch stream with B+C verified paired samples.
    asset_config=dataclasses.replace(config,demo_source='robot_video') if config.demo_source=='joint_r1' else config
    data=base.CFDataLoader(asset_config,data_sharding)
    joint_ds=None
    retry_ds=None
    if getattr(config,"demo_source","")=="joint_r1":
        norm=__import__('contextflow.data',fromlist=['load_norm_stats']).load_norm_stats(str(config.norm_stats_dir)+"/norm_stats.json")
        tr=__import__('contextflow.data',fromlist=['CFTransform']).CFTransform(norm,config.model.max_token_len,config.model.action_dim,config.model.continuous_state)
        joint_ds=JointDataset(ZW,ROOT/'B/snap/pairs-r1/pairs.jsonl',ROOT/'C/labels-r1/labels.jsonl',tr,task_limit=config.task_limit)
        retry_ds=RetryAngleDataset(ZW,ROOT/'D/snap/retries-r1-handoff2/retries.jsonl')
        def next_joint(step):
            n_pairs=max(1,config.batch_size//2);ids=[(step*n_pairs+i)%len(joint_ds) for i in range(n_pairs)]
            obs,rgb,actions,labels_np,groups_np=joint_collate(joint_ds,ids);n=rgb.shape[0]
            d_idx=[(step*max(1,config.batch_size)+i)%len(retry_ds) for i in range(n)]
            dh,ds,dhv,dv,da=retry_ds.batch(d_idx)
            return dict(obs=obs,rgb=rgb,present=jnp.ones((n,),bool),
                        history=(jnp.zeros((n,24,7),jnp.float32),jnp.zeros((n,25,8),jnp.float32),jnp.zeros((n,24),bool)),
                        request=jnp.full((n,),-1,jnp.int32),actions=actions,step_mask=jnp.ones(actions.shape[:2],bool),
                        labels={k:jnp.asarray(v) for k,v in labels_np.items()},groups=jnp.asarray(groups_np),
                        d_history=(dh,ds,dhv),d_angle=da,d_angle_valid=dv)
        batch=next_joint(0);it=None
    else:
        it=iter(data);batch=next(it);next_joint=None
    rng=jax.random.key(config.seed);_,init_rng=jax.random.split(rng)
    state,state_sharding=init_state(config,init_rng,mesh,resume=False)
    jitted=jax.jit(functools.partial(train_step,config),in_shardings=(replicated,state_sharding,data_sharding),
                   out_shardings=(state_sharding,replicated),donate_argnums=(1,))
    logs=[];start=time.time()
    for i in range(config.num_train_steps):
        with sharding.set_mesh(mesh):state,info=jitted(rng,state,batch)
        if i%config.log_interval==0 or i==config.num_train_steps-1:
            d=jax.device_get(jax.tree.map(lambda x:float(jnp.mean(x)),info));d["step"]=i;d["wall_s"]=time.time()-start;print(d,flush=True);logs.append(d)
        batch=next_joint(i+1) if next_joint is not None else next(it)
    out=pathlib.Path(config.checkpoint_dir);out.mkdir(parents=True,exist_ok=True)
    manager,_=checkpoints.initialize_checkpoint_dir(out,keep_period=None,overwrite=True,resume=False)
    checkpoints.save_state(manager,state,data,config.num_train_steps)
    manager.wait_until_finished()
    write=ROOT/'audit'/f'joint_train_{config.num_train_steps}.json';write.parent.mkdir(exist_ok=True);write.write_text(json.dumps(dict(config=dataclasses.asdict(config),logs=logs),default=str,indent=2)+'\n')


def cli():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=1);p.add_argument('--fsdp-devices',type=int,default=8);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--task-limit',type=int,default=2);p.add_argument('--exp-name',default='joint-dev-smoke');p.add_argument('--joint-r1',action='store_true')
    a=p.parse_args();cfg=cfgmod.get_config('vid_a_robot');cfg=dataclasses.replace(cfg,init_params=str(VID_CHECKPOINT/'params'),demo_source='joint_r1' if a.joint_r1 else cfg.demo_source,fsdp_devices=a.fsdp_devices,batch_size=a.batch_size,task_limit=a.task_limit,num_train_steps=a.steps,exp_name=a.exp_name,checkpoint_base_dir=str(ROOT/'checkpoints'),overwrite=True,resume=False,num_workers=2,save_interval=max(a.steps,100),log_interval=1,lock_dir=None);main(cfg,a.steps)
if __name__=='__main__':cli()

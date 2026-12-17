"""8-GPU one-step joint loss with real B paired video, C labels and D angle/history."""
from __future__ import annotations
import argparse,dataclasses,functools,json,os,pathlib,sys,time
import jax,jax.numpy as j
import numpy as np
from flax import nnx
import optax
ROOT=pathlib.Path(__file__).resolve().parents[2];ZW=pathlib.Path(os.environ.get('ZW_ROOT','/high_perf_store3/users/fuhu/zero-wam'));VID=ZW/'video_icl'
sys.path[:0]=[str(ROOT),str(VID/'code')]
import policy_bridge
from joint_data import JointDataset,collate
from contextflow import config as cfgmod
from openpi.models import model as openpi_model
from contextflow import train as base
from openpi.shared import nnx_utils
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
from openpi.training import optimizer as optimizer_mod

def init(config,rng,mesh):
 tx=optimizer_mod.create_optimizer(config.optimizer,config.lr_schedule,weight_decay_mask=None);filt=nnx_utils.PathRegex(r'joint/.*')
 def make(rr):
  model=config.model.create(rr);policy_bridge.attach(model,2048,1222,192);return training_utils.TrainState(step=0,params=nnx.state(model),model_def=nnx.graphdef(model),tx=tx,opt_state=tx.init(nnx.state(model).filter(filt)),ema_decay=None,ema_params=None)
 shape=jax.eval_shape(make,rng);ss=sharding.fsdp_sharding(shape,mesh,log=False);rep=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec());partial=openpi_model.restore_params(str(VID/'outputs/checkpoints/vid_a_robot/s42/19999/params'),restore_type=np.ndarray)
 # merge complete old tree into fresh model via existing helper
 from contextflow.model import merge_pretrained
 def make2(rr):
  model=config.model.create(rr);policy_bridge.attach(model,2048,1222,192);g,s=nnx.split(model);s.replace_by_pure_dict(merge_pretrained(config.model,s.to_pure_dict(),partial));model=nnx.merge(g,s);return training_utils.TrainState(step=0,params=nnx.state(model),model_def=nnx.graphdef(model),tx=tx,opt_state=tx.init(nnx.state(model).filter(filt)),ema_decay=None,ema_params=None)
 shape=jax.eval_shape(make2,rng);ss=sharding.fsdp_sharding(shape,mesh,log=False);return jax.jit(make2,in_shardings=rep,out_shardings=ss)(rng),ss

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(ROOT/'audit/joint_train_labeled_fsdp_smoke.json'));a=ap.parse_args()
 cfg=cfgmod.get_config('vid_a_robot');cfg=dataclasses.replace(cfg,fsdp_devices=8,batch_size=4,task_limit=2)
 mesh=sharding.make_mesh(8);rep=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec());data_sharding=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
 norm=__import__('contextflow.data',fromlist=['load_norm_stats']).load_norm_stats(str(cfg.norm_stats_dir)+'/norm_stats.json');tr=__import__('contextflow.data',fromlist=['CFTransform']).CFTransform(norm,cfg.model.max_token_len,cfg.model.action_dim,cfg.model.continuous_state)
 ds=JointDataset(ZW,ROOT/'B/snap/pairs-r1/pairs.jsonl',ROOT/'C/labels-r1/labels.jsonl',tr,task_limit=2);obs,rgb,actions,labels_np,groups_np=collate(ds,[0,1]);n=rgb.shape[0]
 labels={k:j.asarray(v) for k,v in labels_np.items()};hist=(j.zeros((n,24,7),j.float32),j.zeros((n,25,8),j.float32),j.zeros((n,24),bool));req=j.full((n,),-1,j.int32);groups=j.asarray(groups_np);present=j.ones((n,),bool);step_mask=j.ones(actions.shape[:2],bool)
 # Convert C labels to a known D angle label in two rows to exercise angle branch
 labels['angle_vector']=labels['angle_vector'].at[:2].set(j.array([[j.sin(.4),j.cos(.4)],[j.sin(.4),j.cos(.4)]]));labels['angle_valid']=labels['angle_valid'].at[:2].set(True)
 state,ss=init(cfg,jax.random.key(42),mesh)
 def step_fn(st,rr):
  model=nnx.merge(st.model_def,st.params);filt=nnx_utils.PathRegex(r'joint/.*')
  def lf(mm,key):return policy_bridge.train_loss(mm,key,obs,rgb,present,hist,req,actions,step_mask,labels,groups)
  diff=nnx.DiffState(0,filt);(loss,met),gr=nnx.value_and_grad(lf,argnums=diff,has_aux=True)(model,rr);p=nnx.state(model).filter(filt);up,no=st.tx.update(gr,st.opt_state,p);nnx.update(model,optax.apply_updates(p,up));return dataclasses.replace(st,step=st.step+1,params=nnx.state(model),opt_state=no),dict(loss=loss,grad_norm=optax.global_norm(gr),angle=met['angle'],count=met['count'],segment=met['segment'],stage=met['stage'],verb=met['verb'],flow=met['flow'])
 fn=jax.jit(step_fn,in_shardings=(ss,rep),out_shardings=(ss,rep),donate_argnums=(0,));t=time.time();state,met=fn(state,jax.random.key(7));jax.block_until_ready(met['loss']);out=dict(batch=n,real_b_pairs=len(ds),labels_nonmask={k:int(np.asarray(v).size-np.count_nonzero(np.asarray(v)<0)) for k,v in labels.items() if np.asarray(v).dtype.kind in 'if'},metrics={k:float(v) for k,v in jax.device_get(met).items()},seconds=time.time()-t,devices=[str(x) for x in jax.local_devices()],d_approx_join=True)
 pathlib.Path(a.out).parent.mkdir(parents=True,exist_ok=True);pathlib.Path(a.out).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

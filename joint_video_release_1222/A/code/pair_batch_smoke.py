"""Real B r1 paired human/robot support batch through the unified loss."""
from __future__ import annotations
import importlib.util,json,os,pathlib,sys,time
import numpy as np
import jax,jax.numpy as j
from flax import nnx
import optax

ROOT=pathlib.Path(__file__).resolve().parents[2];ZW=pathlib.Path(os.environ.get('ZW_ROOT','/high_perf_store3/users/fuhu/zero-wam'));VID=ZW/'video_icl'
sys.path[:0]=[str(ROOT),str(VID/'code')]
import policy_bridge
from contextflow import config as cfgmod,data as data_mod
from contextflow.model import CFObservation
from openpi.models import model as openpi_model

def load_adapter(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def stack(xs):
 x=xs[0]
 if isinstance(x,dict):return {k:stack([z[k] for z in xs]) for k in x}
 return j.asarray(np.stack(xs))

def main():
 cfg=cfgmod.get_config('vid_a_robot');ck=VID/'outputs/checkpoints/vid_a_robot/s42/19999'
 params=openpi_model.restore_params(str(ck/'params'),dtype=j.bfloat16);model=cfg.model.load(params);policy_bridge.attach(model,2048,1222,192)
 norm=data_mod.load_norm_stats(str(cfg.norm_stats_dir)+'/norm_stats.json');transform=data_mod.CFTransform(norm,cfg.model.max_token_len,cfg.model.action_dim,cfg.model.continuous_state)
 b=load_adapter(ROOT/'B/snap/pairs-r1/code/adapter.py','b_adapter');ds=b.open_dataset(ZW,ROOT/'B/snap/pairs-r1/pairs.jsonl')
 rows=ds.rows[:2]; supports=[];curr=[];acts=[];masks=[];groups=[]
 for row in rows:
  target=ds.target(row['target_key'],0,50)
  cur=transform.current(target['top'],target['wrist'],target['state'],'')
  act=transform.actions(target['actions'])
  # Human and robot supports are two independent forward samples sharing target.
  for source in ('human','robot'):
   supports.append(ds.video(row['human_key'] if source=='human' else row['robot_key']))
   curr.append(cur);acts.append(act);masks.append(np.pad(target['step_mask'],(0,0)))
  groups.extend([row['semantic_group'],row['semantic_group']])
 obs=CFObservation.from_dict(stack(curr));rgb=j.asarray(np.stack(supports));present=j.ones((len(supports),),bool);actions=j.asarray(np.stack(acts));step_mask=j.asarray(np.stack(masks))
 n=len(supports);hist=(j.zeros((n,24,7),j.float32),j.zeros((n,25,8),j.float32),j.zeros((n,24),bool));req=j.full((n,),-1,j.int32)
 labels=dict(count0=j.full((n,),-1,j.int32),segments=j.full((n,16),-1,j.int32),active=j.full((n,),-1,j.int32),verbs=j.full((n,4),-1,j.int32),status=j.full((n,2),-1.),angle_vector=j.zeros((n,2)),angle_valid=j.zeros((n,),bool))
 filt=__import__('openpi.shared.nnx_utils',fromlist=['PathRegex']).PathRegex(r'joint/.*');tx=optax.adamw(1e-5);st=nnx.state(model).filter(filt);os_=tx.init(st);diff=nnx.DiffState(0,filt);rng=jax.random.key(42)
 def lf(mm,rr):return policy_bridge.train_loss(mm,rr,obs,rgb,present,hist,req,actions,step_mask,labels,j.asarray(groups))
 t=time.time();(loss,metrics),gr=nnx.value_and_grad(lf,argnums=diff,has_aux=True)(model,rng);up,os_=tx.update(gr,os_,nnx.state(model).filter(filt));nnx.update(model,optax.apply_updates(nnx.state(model).filter(filt),up))
 out=dict(rows=len(rows),batch=n,rgb_shape=list(rgb.shape),actions_shape=list(actions.shape),semantic_groups=groups,loss=float(loss),grad_norm=float(optax.global_norm(gr)),metrics={k:float(v) for k,v in metrics.items()},seconds=time.time()-t,labels_masked=True,real_b_pair=True)
 (ROOT/'audit/pair_batch_smoke.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

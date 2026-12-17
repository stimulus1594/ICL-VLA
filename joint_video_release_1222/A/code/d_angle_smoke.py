"""D real-failure history/angle supervision smoke with explicit approx_join."""
from __future__ import annotations
import importlib.util,json,os,pathlib,sys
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

def load(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
    cfg=cfgmod.get_config('vid_a_robot');ck=VID/'outputs/checkpoints/vid_a_robot/s42/19999';params=openpi_model.restore_params(str(ck/'params'),dtype=j.bfloat16);model=cfg.model.load(params);policy_bridge.attach(model,2048,1222,192)
    norm=data_mod.load_norm_stats(str(cfg.norm_stats_dir)+'/norm_stats.json');tr=data_mod.CFTransform(norm,cfg.model.max_token_len,cfg.model.action_dim,cfg.model.continuous_state)
    dmod=load(ROOT/'D/snap/retries-r1-handoff2/adapter.py','d_adapter');bmod=load(ROOT/'B/snap/pairs-r1/code/adapter.py','b_adapter')
    dd=dmod.open_dataset(ZW,ROOT/'D/snap/retries-r1-handoff2/retries.jsonl');dr=dd.row(0);prev=dd.previous(dr['failure_key']);sup=dd.supervision(dr['failure_key']);target=dd.target(dr['target_key'],0,50)
    suite,tid=dr['suite'],int(dr['task_id']);bds=bmod.open_dataset(ZW,ROOT/'B/snap/pairs-r1/pairs.jsonl');br=next(x for x in bds.rows if x['suite']==suite and x['task_id']==tid and x['split']=='train')
    bt=bds.target(br['target_key'],0,50);cur=tr.current(bt['top'],bt['wrist'],target['state'],"")
    one=CFObservation.from_dict({k:j.asarray(v)[None] if not isinstance(v,dict) else {kk:j.asarray(vv)[None] for kk,vv in v.items()} for k,v in cur.items()})
    obs=jax.tree.map(lambda x:j.repeat(x,4,axis=0),one)
    rgb=j.repeat(j.asarray(bds.video(br['robot_key']))[None],4,axis=0);present=j.ones((4,),bool);actions=j.repeat(j.asarray(tr.actions(target['actions']))[None],4,axis=0)
    hist_u=np.zeros((24,7),np.float32);hist_s=np.zeros((25,8),np.float32);n=min(24,len(prev['commands']),len(prev['states'])-1);hist_u[:n]=prev['commands'][:n];hist_s[:n+1]=prev['states'][:n+1];hist=(j.repeat(j.asarray(hist_u)[None],4,axis=0),j.repeat(j.asarray(hist_s)[None],4,axis=0),j.repeat(j.asarray(np.arange(24)<n)[None],4,axis=0))
    labels=dict(count0=j.full((4,),-1,j.int32),segments=j.full((4,16),-1,j.int32),active=j.full((4,),-1,j.int32),verbs=j.full((4,4),-1,j.int32),status=j.full((4,2),-1.),angle_vector=j.repeat(j.asarray([sup['angle_vector']],j.float32),4,axis=0),angle_valid=j.full((4,),bool(sup['angle_valid'])))
    req=j.full((4,),-1,j.int32);filt=__import__('openpi.shared.nnx_utils',fromlist=['PathRegex']).PathRegex(r'joint/.*');diff=nnx.DiffState(0,filt)
    def lf(mm,rr):return policy_bridge.train_loss(mm,rr,obs,rgb,present,hist,req,actions,j.ones(actions.shape[:2],bool),labels,j.zeros((4,),j.int32))
    (loss,metrics),gr=nnx.value_and_grad(lf,argnums=diff,has_aux=True)(model,jax.random.key(7))
    out=dict(approx_join=True,d_rows=len(dd),pair_key=dr['pair_key'],suite=suite,task_id=tid,history_steps=n,angle_valid=bool(sup['angle_valid']),loss=float(loss),grad_norm=float(optax.global_norm(gr)),metrics={k:float(v) for k,v in metrics.items()},action_target='D E51 target_arrays',support='B same-task robot RGB; no exact scene join',angle_supervision='D only; excluded from actor inputs')
    (ROOT/'audit/d_angle_smoke.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

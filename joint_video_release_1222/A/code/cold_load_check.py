from __future__ import annotations
import json,os,pathlib,sys,time
import numpy as np
import jax,jax.numpy as j
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'../joint_video_1222'))
from joint_checkpoint import load_joint
import policy_bridge
from contextflow import data as data_mod
from contextflow.model import CFObservation
from libero_icl.episodes import list_episodes

def main():
    base_env=os.environ.get('BASE_CHECKPOINT')
    base=pathlib.Path(base_env) if base_env else None
    cand=pathlib.Path(os.environ.get('JOINT_CKPT',str(ROOT/'checkpoints/vid_a_robot/joint-dev-200/200')))
    t=time.time();model,cfg=load_joint(base,cand)
    print('loaded',time.time()-t,sorted(model.joint),flush=True)
    norm=data_mod.load_norm_stats(str(cfg.norm_stats_dir)+'/norm_stats.json')
    tr=data_mod.CFTransform(norm,cfg.model.max_token_len,cfg.model.action_dim,cfg.model.continuous_state)
    ep=list_episodes(cfg.data_dir,[107])[0]
    d=data_mod.robot_video_demo_arrays(ep,16)
    rgb=j.asarray(d['demo_images']['video'])[None]
    present=j.ones((1,),bool)
    cur=tr.current(np.asarray(ep.load('top_image')[0]),np.asarray(ep.load('wrist_image')[0]),np.asarray(ep.load('state')[0],np.float32),'')
    obs=CFObservation.from_dict({k:j.asarray(v)[None] if not isinstance(v,dict) else {kk:j.asarray(vv)[None] for kk,vv in v.items()} for k,v in cur.items()})
    hist=(j.zeros((1,24,7),j.float32),j.zeros((1,25,8),j.float32),j.zeros((1,24),bool))
    req=j.array([-1],j.int32)
    cache=policy_bridge.prepare(model,rgb,present)
    a,r=policy_bridge.sample(model,jax.random.key(123),obs,cache,hist,req,num_steps=3)
    a=np.asarray(a)
    manifest_path=cand/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'source':'orbax_train_state','checkpoint':str(cand)}
    out={'cold_load':True,'devices':[str(x) for x in jax.local_devices()],'joint_keys':sorted(model.joint),
         'action_shape':list(a.shape),'action_finite':bool(np.isfinite(a).all()),
         'count':np.asarray(r['count']).tolist(),'manifest':manifest}
    (ROOT/'audit/cold_load_check.json').write_text(json.dumps(out,indent=2,default=str)+'\n')
    print(json.dumps(out,indent=2,default=str))

if __name__=='__main__':main()

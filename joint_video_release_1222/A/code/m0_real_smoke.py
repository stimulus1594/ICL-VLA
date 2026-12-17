from __future__ import annotations
import argparse, hashlib, json, os, pathlib, time
import numpy as np
import jax, jax.numpy as jnp
import sys

ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
ZW=pathlib.Path(os.environ.get('ZW_ROOT','/high_perf_store3/users/fuhu/zero-wam'))
VID=ZW/'video_icl'

def sha_bytes(a):
    a=np.ascontiguousarray(np.asarray(a));return hashlib.sha256(a.tobytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',default='0');args=ap.parse_args()
    print('JAX devices',jax.local_devices(),flush=True)
    from contextflow import config as cfgmod, data as data_mod
    from openpi.models import model as openpi_model
    import policy_bridge, joint_core
    cfg=cfgmod.get_config('vid_a_robot')
    ck=VID/'outputs/checkpoints/vid_a_robot/s42/19999'
    params=openpi_model.restore_params(str(ck/'params'),dtype=jnp.bfloat16)
    model=cfg.model.load(params)
    policy_bridge.attach(model,token_width=2048,seed=1222,hidden=192)
    print('joint params',len(model.joint),sorted(model.joint),flush=True)
    norm=data_mod.load_norm_stats(f'{cfg.norm_stats_dir}/norm_stats.json')
    transform=data_mod.CFTransform(norm,cfg.model.max_token_len,cfg.model.action_dim,cfg.model.continuous_state)
    # Use a real converted robot episode and its top-camera video as the support demo.
    suite='libero_goal'; tid=7
    from libero_icl.episodes import list_episodes
    eps=list_episodes(cfg.data_dir,[100+tid])
    ep=eps[0]
    d=data_mod.robot_video_demo_arrays(ep,cfg.model.demo_frames)
    rgb=np.asarray(d['demo_images']['video'],dtype=np.uint8)[None]
    present=np.ones((1,),dtype=bool)
    st=np.asarray(ep.load('state')[0],dtype=np.float32)
    top=np.asarray(ep.load('top_image')[0]); wrist=np.asarray(ep.load('wrist_image')[0])
    cur=transform.current(top,wrist,st,'')
    obs=type(model).fake_obs() if False else None
    from contextflow.model import CFObservation
    obs=CFObservation.from_dict({k:jnp.asarray(v)[None] if not isinstance(v,dict) else {kk:jnp.asarray(vv)[None] for kk,vv in v.items()} for k,v in cur.items()})
    # continuous state transform returns state; current image masks are dicts.
    history=(jnp.zeros((1,24,7),jnp.float32),jnp.zeros((1,25,8),jnp.float32),jnp.zeros((1,24),bool))
    req=jnp.array([-1],jnp.int32)
    t=time.time(); cache=policy_bridge.prepare(model,rgb,present);print('prepare seconds',time.time()-t,flush=True)
    t=time.time();actions,r=policy_bridge.sample(model,jax.random.key(123),obs,cache,history,req,num_steps=3);actions=np.asarray(actions);print('sample seconds',time.time()-t,'shape',actions.shape,flush=True)
    print('read keys',sorted(r), 'count',np.asarray(r['count']).tolist(),'status logits shape',np.asarray(r['status_logits']).shape,flush=True)
    # Readout with non-empty synthetic causal history must alter the same unified sample path.
    h2=(jnp.zeros((1,24,7),jnp.float32).at[:,0,0].set(.1),jnp.zeros((1,25,8),jnp.float32),jnp.array([[True]+[False]*23]))
    t=time.time();a2,_=policy_bridge.sample(model,jax.random.key(123),obs,cache,h2,req,num_steps=3);a2=np.asarray(a2);print('history delta',float(np.max(np.abs(actions-a2))),flush=True)
    out=dict(config=cfg.name,checkpoint=str(ck),checkpoint_params_files=len(list((ck/'params').rglob('*'))),
             devices=[str(x) for x in jax.local_devices()],real_episode_task_id=getattr(ep,'task_id',None),real_episode=getattr(ep,'ep',None),
             rgb_shape=list(rgb.shape),rgb_sha256=sha_bytes(rgb),joint_params=sorted(model.joint),action_shape=list(actions.shape),
             action_sha256=sha_bytes(actions),read_keys=sorted(r),history_action_max_abs=float(np.max(np.abs(actions-a2))),
             contract='574b14ea3bce62d1ca415b2e76a8e8fad7ec7456037ba4ce0c629ca0abb0b0bc')
    (ROOT/'audit').mkdir(parents=True,exist_ok=True)
    (ROOT/'audit'/'m0_real_smoke.json').write_text(json.dumps(out,indent=2,default=str)+'\n')
    print(json.dumps(out,indent=2,default=str))

if __name__=='__main__':main()

"""D development collector: one A candidate, RGB support, real causal transitions.

This does not train or alter the candidate. The policy receives only support RGB,
current RGB/state and its own command/state history. Simulator theta is used only
by the environment wrapper and audit metadata; it is never passed to the policy.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
ZW=Path(os.environ.get('ZW_ROOT','/high_perf_store3/users/fuhu/zero-wam'))
VID=ZW/'video_icl'; JOINT=ROOT/'A/snap/interface-r1'; CAND=ROOT/'A/snap/candidate-dev1'
sys.path.insert(0,str(JOINT)); sys.path.insert(0,str(ROOT.parent.parent/'joint_video_1222'))
from unified_runtime_dev1 import UnifiedPolicy
from latent import RotatedActions, scene_theta
from contextflow import data as data_mod
from libero_icl import common
from libero.libero import benchmark

TASKS={'goal07':('libero_goal',7),'goal08':('libero_goal',8),'object04':('libero_object',4),'object09':('libero_object',9),'spatial04':('libero_spatial',4),'spatial06':('libero_spatial',6)}

def digest(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def load_support(source,suite,tid,rank):
    # Import B's read-only adapter from its r1 code snapshot.
    p=ROOT/'B/snap/pairs-r1/code/adapter.py'; import importlib.util
    sp=importlib.util.spec_from_file_location('b_adapter',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    d=m.open_dataset(str(ZW),ROOT/'B/snap/pairs-r1/pairs.jsonl')
    return d.support(suite,tid,rank,source)

def attempt(policy,suite,tid,init,source,angle,seed,max_steps=None):
    bench=benchmark.get_benchmark_dict()[suite]();task=bench.get_task(tid);states=bench.get_task_init_states(tid)
    from types import SimpleNamespace
    env=common.make_env(task,common.LIBERO_ENV_RESOLUTION,seed=7); l2=RotatedActions(env,abs(angle),False); l2.begin(init); l2.theta=float(angle)
    try:
        policy.commands=[]; policy.states=[]; policy.done_streak=0
        support=load_support(source,suite,tid,init%2);policy.set_demo(support)
        np.random.seed(seed);env.reset();obs=env.set_init_state(states[init]);
        for _ in range(common.NUM_STEPS_WAIT): obs,_,done,_=env.step(common.DUMMY_ACTION)
        sent=[];pre_states=[];post_states=[];statuses=[];step=0;success=False;limit=max_steps or common.MAX_STEPS[suite]
        while step<limit:
            top,wrist=common.obs_to_images(obs);state=common.obs_to_state(obs)
            actions,info=policy.act(top,wrist,state,request=None);statuses.append(info)
            actions=np.asarray(actions,np.float32)
            if actions.ndim!=2 or actions.shape[1]!=7: raise ValueError('candidate action shape')
            for action in actions[:5]:
                pre_states.append(np.asarray(common.obs_to_state(obs),np.float32).tolist())
                obs,_,done,_=env.step(action.tolist());sent.append(np.asarray(action,np.float32).tolist());post_states.append(np.asarray(common.obs_to_state(obs),np.float32).tolist());step+=1
                if done: success=True;break
                if step>=limit:break
            # Replace the policy's optimistic duplicated state buffer with actual causal responses.
            policy.states=(pre_states[-24:]+[post_states[-1]])[-25:]
            policy.commands=sent[-24:]
            if success:break
        end=policy.end_attempt(not success)
        return dict(task=next(k for k,v in TASKS.items() if v==(suite,tid)),suite=suite,task_id=tid,init=init,source=source,angle_abs=abs(angle),angle_requested=float(angle),angle_signed=float(angle),seed=seed,support_sha=digest(support),first_success=success,steps=step,commands=sent,pre_states=pre_states,post_states=post_states,statuses=statuses,end=end,scene_state_sha=digest(np.asarray(pre_states,np.float32)),candidate_tree='1b7f91051471ebf4c94ec2247603300302748e3f39a9660d27cd1b0d9d331f07',policy_input_exclusion=['theta_abs','theta_signed','task_id','suite','init','source','angle_label'])
    finally:env.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',choices=('human','robot'),default='robot');ap.add_argument('--task',choices=tuple(TASKS),default='goal07');ap.add_argument('--init',type=int,default=0);ap.add_argument('--angles',default='0,28,-28');ap.add_argument('--out',type=Path,default=ROOT/'D/runs/dev1_pilot');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    base=VID/'outputs/checkpoints/vid_a_robot/s42/19999';policy=UnifiedPolicy.load(CAND,base,seed=1222);rows=[]
    for z in [int(x) for x in a.angles.split(',')]:
        t=time.time();rows.append(attempt(policy,*TASKS[a.task],a.init,a.source,z,7));print(a.task,a.init,a.source,z,'success',rows[-1]['first_success'],'steps',rows[-1]['steps'],'sec',round(time.time()-t,1),flush=True)
    (a.out/f'{a.source}_{a.task}_{a.init}.json').write_text(json.dumps(rows,allow_nan=False,ensure_ascii=False,indent=2)+'\n')
    print('wrote',len(rows))
if __name__=='__main__':main()

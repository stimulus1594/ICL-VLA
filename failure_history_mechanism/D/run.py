"""Independent eight-worker launch for the D experiment. Never publishes files."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from gain import (ARMS,CHECKPOINT,HERE,PARENT,PREV,THETA,jobs,require,trial,version)
from score import check_attempts,load_cell,path,score
from experiment import ll_root,preflight
from summary import TASKS,save_json
import h20

PY = sys.executable


def execute(out,slot,pilot):
    tag = version()
    cuda = os.environ["CUDA_VISIBLE_DEVICES"]
    m,cm,ev = preflight()
    from contextflow import policy as cf
    cf.ROOT = os.environ["FH_LEROBOT"]
    args = SimpleNamespace(policy="contextflow",config="e51_h",demo="history",seed=7,
        no_prompt=0,checkpoint=str(ll_root()/"outputs/checkpoints/e51_h/run/9999"),
        suite=None,replan_steps=5)
    policy=None
    suites={}
    for cell in jobs(pilot):
        if cell["slot"]!=slot:
            continue
        filename=path(out,cell)
        if filename.exists():
            require(load_cell(out,cell,tag)["cuda"]==cuda, "resume on same slot")
            continue
        name,i=cell["task"],cell["init"]
        suite,tid=TASKS[name]
        args.suite=suite
        np.random.seed(args.seed)
        if policy is None:
            policy=ev.build_policy(args,tid)
        if suite not in suites:
            suites[suite]=cm.get_suite(suite)
        libsuite=suites[suite]
        task=libsuite.get_task(tid)
        states=libsuite.get_task_init_states(tid)
        policy.set_task(suite,tid)
        rows=[]
        for z in THETA:
            np.random.seed(args.seed)
            env=cm.make_env(task,cm.LIBERO_ENV_RESOLUTION,seed=args.seed)
            try:
                opts=m.Options(attempts=2,theta=float(z if i%2==0 else -z))
                l1,l2=m.build_latent(opts,env,suite,tid)
                t=m.Task(env,policy,args,opts,suite,tid,task,states,l1,l2)
                row=trial(m,t,name,i,z)
                check_attempts(row)
                rows.append(row)
                print(name,i,z,"first",row["first"]["success"],
                      {k:int(v["success"]) for k,v in row["arms"].items()},flush=True)
            finally:
                env.close()
        require(rows[0]["first"]["scene"]==rows[1]["first"]["scene"],"sign scene")
        filename.parent.mkdir(exist_ok=True,parents=True)
        save_json(filename,dict(protocol=tag,checkpoint=CHECKPOINT,cell=cell,cuda=cuda,
                                egl=os.environ["MUJOCO_EGL_DEVICE_ID"],rows=rows))
        load_cell(out,cell,tag)


def wave(out,devices,pilot,fd):
    label="pilot" if pilot else "formal"
    procs=[]
    try:
        for j,(gpu,egl) in enumerate(devices):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,MUJOCO_EGL_DEVICE_ID=egl)
            with (out/"logs"/f"{label}_{j}.log").open("a") as log:
                cmd=[PY,str(HERE/"run.py"),"_worker",str(out),str(j),label]
                p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
                procs.append(p)
                print("Started",label,j,p.pid,flush=True)
        failed=[j for j,p in enumerate(procs) if p.wait()!=0]
        require(not failed, f"{label}: check logs for slots {failed}")
        for cell in jobs(pilot):
            load_cell(out,cell,version())
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def check_inputs():
    tok=Path(os.environ["OPENPI_DATA_HOME"])/"big_vision/paligemma_tokenizer.model"
    subprocess.run([PY,str(PARENT/"check_inputs.py"),"--ll",str(ll_root()),
                    "--cf",os.environ["CF_ROOT"],"--tokenizer",str(tok)],check=True)


def main(mode,out):
    tag=version()
    if mode=="plan":
        print("Role D:",tag,"\nArms:",*ARMS)
        for group in ("pilot","test","replica"):
            counts=Counter(j["slot"] for j in jobs(group=="pilot") if j["phase"]==group)
            print(group,"scenes/slot",*[counts[i] for i in range(8)],"signed runs",2*sum(counts.values()))
        print("Formal: 180 + 8 * observed failures; maximum 1620. No training.")
        return
    if mode=="status":
        f=out/"status.json"
        print(f.read_text() if f.exists() else "No run status")
        for name in ("pilot","test","replica"):
            print(name,len(list((out/name).glob("*.json"))))
        return
    if mode=="score":
        require(out.is_dir(),"output directory missing")
        with h20.locked(out):
            return score(out)
    require(mode in ("check8","pilot","h20"),"mode")
    devices=h20.devices(os.environ)
    info=dict(protocol=tag,host=socket.gethostname(),ll=str(ll_root()),
              devices=list(map(list,devices)),checkpoint=CHECKPOINT)
    def status(stage,**kw):
        save_json(out/"status.json",dict(stage=stage,pid=os.getpid(),time=time.time(),**kw))
    def terminate(*_):
        raise SystemExit(143)
    with h20.locked(out) as fd:
        signal.signal(signal.SIGTERM,terminate)
        manifest=out/"launch.json"
        if manifest.exists():
            require(json.loads(manifest.read_text())==info, "use a fresh FHD_OUT for changed inputs")
        else:
            require(not any(path(out,c).exists() for pilot in (True,False) for c in jobs(pilot)),
                    "untracked results")
            save_json(manifest,info)
        try:
            status("preflight")
            check_inputs()
            for f in (PARENT/"test_replay.py",HERE/"test_gain.py"):
                subprocess.run([PY,str(f),"-v"],check=True)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[0][0],MUJOCO_EGL_DEVICE_ID=devices[0][1])
            subprocess.run([PY,str(PREV/"experiment.py"),"check",str(out)],env=env,check=True)
            checks=[dict(slot=j,cuda=g,egl=e) for j,(g,e) in enumerate(devices)]
            h20.run_wave(out,checks,fd,render=True)
            if mode=="check8":
                return status("preflight_ok")
            status("pilot")
            wave(out,devices,True,fd)
            if mode=="pilot":
                return status("pilot_ok")
            status("formal")
            wave(out,devices,False,fd)
            status("scoring")
            score(out)
            check_inputs()
            status("scored")
        except BaseException as exc:
            status("failed",reason=str(exc))
            raise


if __name__=="__main__":
    mode=sys.argv[1]
    out=Path(sys.argv[2]).resolve()
    if mode=="_worker":
        execute(out,int(sys.argv[3]),sys.argv[4]=="pilot")
    else:
        main(mode,out)

"""Launch a single independent eight-worker round 6 role. Never publishes files."""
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
from protocol import (ARMS,GRID,ROLES,CHECKPOINT,HERE,PARENT,PREV,jobs,require,version,
                      conditions,verify_split,TASKS,save_json)
from engine import make_l2,collect
from statistics6 import check_row,load_cell,fileof,score
from experiment import ll_root,preflight
import h20

ROLE=os.environ.get("FHC_ROLE","")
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
    for cell in jobs(ROLE,pilot):
        if cell["slot"]!=slot:
            continue
        filename=fileof(out,cell)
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
        for cond in conditions(cell):
            np.random.seed(args.seed)
            env=cm.make_env(task,cm.LIBERO_ENV_RESOLUTION,seed=args.seed)
            try:
                opts,l2=make_l2(m,env,suite,tid,i,cond,cm.NUM_STEPS_WAIT)
                t=m.Task(env,policy,args,opts,suite,tid,task,states,None,l2)
                row=collect(m,t,ROLE,name,i,cond)
                check_row(ROLE,row,cond)
                rows.append(row)
                print(name,i,cond[0],"first",row["first"]["success"],
                      {k:int(v["success"]) for k,v in row["arms"].items()},flush=True)
            finally:
                env.close()
        require(len({x["first"]["scene"] for x in rows})==1,"condition scene mismatch")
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
        for cell in jobs(ROLE,pilot):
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
    if ROLE=="B":
        verify_split(Path(os.environ["CF_ROOT"])/"data/splits.json")
    tok=Path(os.environ["OPENPI_DATA_HOME"])/"big_vision/paligemma_tokenizer.model"
    subprocess.run([PY,str(PARENT/"check_inputs.py"),"--ll",str(ll_root()),
                    "--cf",os.environ["CF_ROOT"],"--tokenizer",str(tok)],check=True)


def main(mode,out):
    tag=version()
    require(ROLE in ROLES,"use bash run.sh A|B|C|D plan")
    if mode=="plan":
        print(ROLE,tag,ARMS[ROLE],"output",out)
        for group in ("pilot","test","replica"):
            cells=[j for j in jobs(ROLE,group=="pilot") if j["phase"]==group]
            slots=Counter(j["slot"] for j in cells)
            n=sum(len(conditions(j)) for j in cells)
            print(group,"scenes/slot",*[slots[i] for i in range(8)],"first",n,
                  "max executions",n*(1+len(ARMS[ROLE])))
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
            return score(out,ROLE)
    require(mode in ("check8","pilot","h20"),"mode")
    devices=h20.devices(os.environ)
    info=dict(role=ROLE,protocol=tag,host=socket.gethostname(),ll=str(ll_root()),
              devices=list(map(list,devices)),checkpoint=CHECKPOINT)
    def status(stage,**kw):
        save_json(out/"status.json",dict(stage=stage,pid=os.getpid(),time=time.time(),**kw))
    def terminate(*_):
        raise SystemExit(143)
    with h20.locked(out) as fd:
        signal.signal(signal.SIGTERM,terminate)
        manifest=out/"launch.json"
        if manifest.exists():
            require(json.loads(manifest.read_text())==info, "use a fresh FHC_ROOT for changed inputs")
        else:
            require(not any(fileof(out,c).exists() for pilot in (True,False) for c in jobs(ROLE,pilot)),
                    "untracked results")
            save_json(manifest,info)
        try:
            status("preflight")
            check_inputs()
            for f in (PARENT/"test_replay.py",HERE/"test_round.py"):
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
            score(out,ROLE)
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

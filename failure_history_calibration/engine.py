"""Matched simulation retries with no policy updates. No perturbation arguments enter infer()."""
from __future__ import annotations
import hashlib
import math
import random
import time
from collections import deque
import numpy as np

from protocol import ARMS, plan, digest, rotate, turn, require
from experiment import estimate_deg


def fingerprint(key):
    return hashlib.sha256(str(key).encode()).hexdigest()


def transform(commands,theta,scale,delay):
    """Independent offline reference for the XY-only actuator."""
    import latent
    x=np.asarray(commands,dtype=float)
    y=x.copy()
    z=x[:,:2] @ latent.rot_z(theta)[:2,:2].T * scale
    if delay:
        z=np.concatenate((np.zeros((delay,2)),z))[:len(z)]
    y[:,:2]=z
    return y


class Shift:
    """Same L2 API as multi_attempt. Keep all settling steps outside the XY FIFO."""
    compensating=False
    def __init__(self,env,theta,scale,delay,settle):
        self.original=env.step
        self.theta,self.scale,self.delay,self.settle=theta,scale,delay,settle
        self.begin(None)
        env.step=self.step

    def begin(self,_):
        self.left=self.settle
        self.queue=deque([(0.,0.)]*self.delay)
        self.control=[]

    def compensate(self,action):
        return action

    def step(self,cmd):
        import latent
        if self.left:
            self.left-=1
            return self.original(cmd)
        u=np.asarray(latent.rotate_translation(cmd,self.theta),float).copy()
        self.queue.append(tuple(u[:2]*self.scale))
        u[:2]=self.queue.popleft()
        self.control.append(u.tolist())
        self.last_executed=u
        return self.original(u.tolist())


def make_l2(m,env,suite,tid,i,cond,wait):
    _,angle,scale,lag=cond
    opts=m.Options(attempts=2,theta=float(angle if i%2==0 else -angle))
    if scale==1 and lag==0:
        _,l2=m.build_latent(opts,env,suite,tid)
    else:
        l2=Shift(env,angle,scale,lag,wait)
    return opts,l2


def norm5(u):
    return np.linalg.norm(np.asarray(u,dtype=float)[:5,:2].sum(axis=0))


def refresh(name,j,h,last,last_j):
    if name in ("empty","own","fit25","half_fit"):
        return False
    if name=="once":
        return j==0
    if name=="every5":
        return j%5==0
    if name=="adaptive":
        if last is None or j-last_j>=5:
            return True
        drift,low=turn(last,h)
        return (not low and abs(drift)>=30.) or ((last[0,6]>0)!=(h[0,6]>0))
    require(name in ("plus","sham","sign15","xy_residual","residual_fit"),"invalid method")
    return True


def correction(name,h,e,fit,last_degrees):
    """h denotes the base of this arm (empty for empty/fit25, own otherwise)."""
    deg=0.
    if name=="fit25":
        deg=-fit
    elif name=="half_fit":
        deg=float(np.clip(-fit/2.,-15.,15.))
    elif name=="residual_fit":
        delta,low=turn(e,h)
        # Geometric reference supplies an angle estimate from the failed attempt only.
        residual=(-fit-delta+180.)%360.-180.
        deg=0. if low or fit==0. else float(np.clip(residual,-15.,15.))
    elif name=="xy_residual":
        # Match the displacement budget of a 15-degree turn, per XY command.
        out=np.asarray(h,dtype=float).copy()
        step=out[:,:2]-np.asarray(e,dtype=float)[:,:2]
        limit=2*math.sin(math.radians(7.5))*np.linalg.norm(out[:,:2],axis=1)
        out[:,:2]+=step*np.minimum(1.,limit/np.maximum(1e-12,np.linalg.norm(step,axis=1)))[:,None]
        return out,None
    elif name not in ("empty","own","sham"):
        if e is None:
            deg=last_degrees
        else:
            delta,low=turn(e,h)
            deg=float(15*np.sign(delta) if name=="sign15" else np.clip(delta,-15.,15.))
        if norm5(h)<1.e-6:
            deg=0.
    return rotate(h,deg),deg


class Retry:
    # No automatic history setter. The old runner must never replace the frozen cache.
    def __init__(self,m,p,caches,name,fit):
        self.m,self.p,self.cache,self.name=m,p,caches,name
        self.fit=fit if name in ("fit25","half_fit","residual_fit") else 0.
        self.trace=[]
        self.commands=[]
        self.last,self.last_j,self.held=None,-1,0.

    def reseed(self,seed):
        self.m.policy_reseed(self.p,seed)

    def infer(self,image,wrist,state,prompt):
        def predict(cache):
            self.p.cache=self.cache[cache]
            a,_=self.p.infer(image,wrist,state,prompt)
            a=np.asarray(a)
            require(a.ndim==2 and a.shape[0]>=5 and a.shape[1]==7 and np.isfinite(a).all(),"bad chunk")
            return a[:5].copy()
        # Compute H first so the refresh decision never needs the counterfactual E.
        j=len(self.trace)
        key=self.m.policy_rng_get(self.p)
        start=time.perf_counter()
        h=predict("empty" if self.name in ("empty","fit25") else "own")
        after=self.m.policy_rng_get(self.p)
        e=None
        if refresh(self.name,j,h,self.last,self.last_j):
            self.m.policy_rng_set(self.p,key)
            e=predict("empty")
            self.last,self.last_j=h,j
        u,deg=correction(self.name,h,e,self.fit,self.held)
        elapsed=time.perf_counter()-start
        if e is not None:
            require(fingerprint(after)==fingerprint(self.m.policy_rng_get(self.p)),"noise advanced twice")
            self.m.policy_rng_set(self.p,after)
            self.held=deg
        self.trace.append(dict(query=digest((image,wrist,state,np.frombuffer(prompt.encode(),np.uint8))),
                               before=fingerprint(key),after=fingerprint(after),
                               raw=h.tolist(),e=e.tolist() if e is not None else None,
                               applied=deg,sec=elapsed))
        self.commands.extend(u.tolist())
        return u,{}


def collect(m,t,role,task,i,condition):
    name,theta,scale,lag=condition
    require(not t.l2.compensating and t.stop_fn is None and t.args.replan_steps==5,"bad setup")
    seed=plan.seeds(task,i)
    p=t.policy
    before,key=np.random.get_state(),m.policy_rng_get(p)
    n=m.n_property_initializers(t.env)
    def rewind():
        m.truncate_property_initializers(t.env,n)
        np.random.seed(seed["reset"])
    def record_control(rec,commands):
        rec["commands"]=commands
        rec["executed"]=len(rec["eef_path"])-1
        require(len(commands)==rec["executed"] and len(commands)>0,"executed length")
        require(rec["l2"]["theta_deg"]==theta,"angle mismatch")
        if isinstance(t.l2,Shift):
            require(t.l2.left==0,"actuator settling")
            rec["control"]=t.l2.control
            require(np.allclose(rec["control"],transform(commands,theta,scale,lag),
                                rtol=0,atol=1e-10),"FIFO, scale or channel error")
    try:
        rewind()
        first=m.run_attempt(t,i,1,seed["collect"],[],None,None,[])
        raw=t.last_arrays
        record_control(first,raw["actions"].tolist())
        r=dict(task=task,init=i,condition=name,theta=theta,scale=scale,lag=lag,
               seeds=seed,first=first,arms={},source=digest(raw[k] for k in ("top","wrist","state","actions")))
        if first["success"]:
            return r
        fit,bad=estimate_deg(raw["actions"][:25],raw["state"][:25]) if len(raw["state"])>=25 else (0.,True)
        r.update(fit=fit,fallback=bad,fit_states=raw["state"][:25].tolist())
        caches={}
        rng=m.policy_rng_get(p)
        for kind,data in (("empty",None),("own",raw)):
            p.set_context_arrays(data)
            caches[kind]=p.cache
            mask=np.asarray(p.cache[1],bool)
            require(mask.shape==(1,128) and np.all(mask==(kind=="own")),"wrong cache")
        require(fingerprint(rng)==fingerprint(m.policy_rng_get(p)),"cache noise")
        arms=list(ARMS[role])
        random.Random(6216+seed["query"]).shuffle(arms)
        r["order"]=arms
        for arm in arms:
            rewind()
            wrapper=Retry(m,p,caches,arm,fit)
            t.policy=wrapper
            rec=m.run_attempt(t,i,2,seed["query"],[],arm,None,[])
            record_control(rec,wrapper.commands[:len(rec["eef_path"])-1])
            rec["trace"]=wrapper.trace
            r["arms"][arm]=rec
        return r
    finally:
        t.policy=p
        t.l2.begin(i)
        m.truncate_property_initializers(t.env,n)
        np.random.set_state(before)
        m.policy_rng_set(p,key)

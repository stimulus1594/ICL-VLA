"""Role D. Capped heading interventions for E51-H in LIBERO simulation only."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
PREV = PARENT.parent/"failure_history_45"
sys.path[:0] = [str(PARENT), str(PREV)]
import plan
from controls import tensor_hash
from experiment import estimate_deg
from plan import require

ABC = "26326272d49b9934dbbd6dcc59d1401ad541a4452fa62b7a904e46cfe9cb73bc"
MAX_ADDITION = 15.
EPS = 1e-6
ARMS = ("empty","own","sham","plus","minus","early","late","fit25")
TWO = ("sham","plus","minus","early","late")
THETA = (-37,37)
CHECKPOINT = json.loads((PARENT/"inputs.json").read_text())["checkpoint_sha256"]


def version():
    require(plan.fingerprint()==ABC, "A/B/C reference changed; use the released snapshot")
    digest = hashlib.sha256(ABC.encode())
    for name in ("gain.py","score.py","run.py","run.sh","test_gain.py","GOAL.md"):
        digest.update((HERE/name).read_bytes())
    return digest.hexdigest()


def jobs(pilot=False):
    if pilot:
        for slot in range(8):
            yield dict(task=plan.TASKS[slot%6],init=30+slot//6,slot=slot,phase="pilot")
    else:
        for row in plan.cells("C"):
            if row["phase"]=="test":
                yield dict(task=row["task"],init=row["init"],slot=row["slot"],
                           phase="replica" if row["replica"] else "test")


def order(seed):
    arms = list(ARMS)
    random.Random(161216+seed).shuffle(arms)
    return arms


def turn(e, h):
    # e, h are chunks in the same state with exactly the same diffusion noise.
    xy = [np.asarray(a, dtype=float)[:5,:2].sum(axis=0) for a in (e,h)]
    require(np.isfinite(xy).all(), "nonfinite action")
    if min(map(np.linalg.norm, xy)) < EPS:
        return 0., True
    a,b = xy
    return math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0], a @ b)), False


def addition(mode, start, delta):
    require(mode in ARMS and start>=0 and start%5==0, "invalid arm or step")
    capped = min(MAX_ADDITION,max(-MAX_ADDITION,delta))
    if mode=="minus":
        return -capped
    if mode=="plus" or (mode=="early" and start<25) or (mode=="late" and start>=25):
        return capped
    return 0.


def rotate(chunk, deg):
    if deg==0:
        return chunk
    out = np.asarray(chunk, dtype=np.float64).copy()
    c,s = math.cos(math.radians(deg)),math.sin(math.radians(deg))
    out[:5,:2] = out[:5,:2] @ np.array([[c,s],[-s,c]])
    require(np.allclose(np.linalg.norm(out[:5,:2],axis=1),
                        np.linalg.norm(np.asarray(chunk[:5,:2],float),axis=1),rtol=1e-10,atol=1e-12),
            "XY norm changed")
    return out


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(tensor_hash(a).encode())
    return h.hexdigest()


class HeadingPolicy:
    """The wrapper exposes no automatic history setter to multi_attempt."""
    def __init__(self,m,p,caches,arm,fit):
        self.m,self.p,self.caches,self.arm,self.fit = m,p,caches,arm,fit
        self.trace = []
        self.commands = []

    def reseed(self,key):
        self.m.policy_reseed(self.p,key)

    def infer(self,image,wrist,state,prompt):
        start = len(self.trace)*5
        def predict(kind):
            self.p.cache = self.caches[kind]
            a,_ = self.p.infer(image,wrist,state,prompt)
            a = np.asarray(a)
            require(a.ndim==2 and a.shape[0]>=5 and a.shape[1]==7 and
                    np.isfinite(a).all(), "invalid action block")
            return a
        d = 0.
        low = False
        extra = {}
        if self.arm in TWO:
            key = self.m.policy_rng_get(self.p)
            e = predict("empty")
            self.m.policy_rng_set(self.p,key)
            h = predict("own")
            d,low = turn(e,h)
            extra = dict(e=e[:5,:2].tolist(),h=h[:5,:2].tolist())
            applied = addition(self.arm,start,d)
            raw = h
        elif self.arm=="own":
            raw,applied = predict("own"),0.
        else:
            require(self.arm in ("empty","fit25"),"unknown arm")
            raw = predict("empty")
            applied = -self.fit if self.arm=="fit25" else 0.
        block = rotate(raw,applied)
        self.commands.extend(block[:5].tolist())
        self.trace.append(dict(step=start,query=digest([image,wrist,state]),
                               delta=d,low=low,applied=applied,**extra))
        return block,{}


def trial(m,t,task,i,theta):
    """Collect one first attempt, then start every branch from the same scene."""
    require(theta in THETA and t.stop_fn is None and not t.l2.compensating,"L2 job")
    seed = plan.seeds(task,i)
    orig = t.policy
    initial_rng = np.random.get_state()
    initial_key = m.policy_rng_get(orig)
    n = m.n_property_initializers(t.env)
    def rewind():
        m.truncate_property_initializers(t.env,n)
        np.random.seed(seed["reset"])
    try:
        rewind()
        first = m.run_attempt(t,i,1,seed["collect"],[],None,None,[])
        require(first["l2"]["theta_deg"]==theta,"check actual sign")
        row = dict(task=task,init=i,theta=theta,seeds=seed,first=first,arms={})
        raw = t.last_arrays
        require(len(raw["state"]) == len(first["eef_path"])-1, "incorrect first steps")
        row["source"] = digest(raw[k] for k in ("top","wrist","state","actions"))
        if first["success"]:
            return row
        fit, failed = (estimate_deg(raw["actions"][:25],raw["state"][:25])
                       if len(raw["state"])>=25 else (0., True))
        row.update(fit=fit,fallback=failed,order=order(seed["query"]))
        cache = {}
        key = m.policy_rng_get(orig)
        for name,context in (("empty",None),("own",raw)):
            orig.set_context_arrays(context)
            cache[name] = orig.cache
            valid = np.asarray(orig.cache[1],dtype=bool)
            require(valid.shape==(1,128) and np.all(valid==(name=="own")), "cache mask")
        require(m.policy_rng_get(orig) is key, "cache changed policy noise")
        for arm in row["order"]:
            rewind()
            probe = HeadingPolicy(m,orig,cache,arm,fit)
            t.policy = probe
            states = []
            def record(event):
                if event["step"]<25:
                    states.append(m.scene_digest(event["env"]))
                return False
            t.stop_fn = record
            rec = m.run_attempt(t,i,2,seed["query"],[],arm,None,[])
            length = len(rec["eef_path"])-1
            rec.update(executed=length, commands=probe.commands[:length],
                       trace=probe.trace, prefix_states=states,
                       model_calls=len(probe.trace)*(2 if arm in TWO else 1))
            row["arms"][arm] = rec
        return row
    finally:
        t.policy,t.stop_fn = orig,None
        t.l2.begin(i)
        m.truncate_property_initializers(t.env,n)
        np.random.set_state(initial_rng)
        m.policy_rng_set(orig,initial_key)

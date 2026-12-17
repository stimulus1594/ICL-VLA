"""Decode real stage logits and align preverified support and target timelines."""
from pathlib import Path
import sys
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
import runtime


def require(ok,msg):
    if not ok:raise ValueError(msg)


def probabilities(logits):
    x=np.asarray(logits,dtype=float)
    require(np.isfinite(x).all(),"nonfinite scores")
    z=np.exp(x-x.max(axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)


def inspect(result,batch=0):
    """Read output of joint_core.read(hard=True) or policy_bridge.sample, before name resolution."""
    k=int(np.asarray(result["count"])[batch])
    require(1<=k<=4,"invalid predicted count")
    spans=np.asarray(result["spans"])[batch,:k]
    logits=np.asarray(result["verb_logits"])[batch,:k]
    require(spans.shape==(k,2) and logits.shape==(k,len(runtime.NAMES)),"shape")
    labels=probabilities(logits)
    require(np.isfinite(spans).all() and np.all(spans>=-1e-5) and np.all(spans<=1+1e-5)
            and np.all(spans[:,1]>spans[:,0]) and np.allclose(spans[1:,0],spans[:-1,1],atol=1e-5),
            "invalid predicted intervals")
    return [dict(index=i+1,start=float(span[0]),end=float(span[1]),verb=runtime.NAMES[int(x.argmax())],
                 confidence=float(x.max())) for i,(span,x) in enumerate(zip(spans,labels))]


def resolve_request(value,segments):
    require(1<=len(segments)<=4,"no predicted segments")
    return runtime.resolve(value,[s["verb"] for s in segments])


def gate(result,request0,done_streak=0,batch=0):
    """Only use the status head from a forward pass conditioned on the actual request."""
    k=int(np.asarray(result["count"])[batch])
    if not 1<=k<=4 or not -1<=request0<k:
        return "INVALID",0
    if request0>=0:
        chosen=np.asarray(result["selected_weight"])[batch]
        require(np.array_equal(chosen,np.eye(4)[request0]),"request was not routed to the action head")
    logits=np.asarray(result["status_logits"])[batch]
    require(logits.shape==(2,) and np.isfinite(logits).all(),"status")
    ready,done=1./(1.+np.exp(-np.clip(logits,-50,50)))
    return runtime.step_decision(request0,bool(np.asarray(result["request_valid"])[batch]),
                                 float(ready),float(done),done_streak)


def verify_sequence(stages):
    require(1<=len(stages)<=4,"1 to 4 mapped stages required")
    last=0
    for s in stages:
        require(0<=last<=s["frame_start"]<s["frame_end"],"unordered intervals")
        last=s["frame_end"]


def stage_at(stages,t):
    return next((i for i,s in enumerate(stages) if s["frame_start"]<=t<s["frame_end"]),-1)


def supervision(support,target,frame_indices,t,request0,action_mask,*,verified):
    """Training-only. Intervals are zero-based and half open. No heuristic target-ID joins."""
    mask=np.asarray(action_mask,dtype=bool).copy()
    require(mask.ndim==1 and t>=0 and len(frame_indices)==16,"frame or action mask")
    invalid=dict(count0=-1,segments=np.full(16,-1,np.int32),active=-1,
                 verbs=np.full(4,-1,np.int32),status=np.full(2,-1.,np.float32))
    if not verified:
        if request0!=-1:mask[:]=False
        return invalid,mask
    verify_sequence(support);verify_sequence(target)
    require(len(support)==len(target),"semantic stage count")
    require([s["verb"] for s in support]==[s["verb"] for s in target],"stage order")
    verbs=np.full(4,-1,np.int32)
    for i,s in enumerate(support):
        verbs[i]=runtime.NAMES.index(s["verb"]) if s["verb"] in runtime.NAMES else 7
    labels=dict(count0=len(support)-1,verbs=verbs,active=stage_at(target,t),
                segments=np.array([stage_at(support,f) for f in frame_indices],np.int32),
                status=np.full(2,-1.,np.float32))
    if request0==-1:
        return labels,mask
    require(0<=request0<len(target),"do not train a missing slot as AUTO")
    stage=target[request0]
    ready=stage["frame_start"]<=t<stage["frame_end"]
    done=t>=stage["frame_end"]
    labels["status"]=np.array([ready,done],np.float32)
    mask &= ready & (np.arange(len(mask))+t<stage["frame_end"])
    return labels,mask

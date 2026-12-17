"""Policy-facing boundary. No task names, camera source flags or demo metadata."""
from __future__ import annotations
import numpy as np

NAMES = ("grasp","on","in","open","close","turnon","turnoff","other")
ALIASES = {"抓取":"grasp","放到上面":"on","放入":"in","打开":"open",
           "关闭":"close","开启开关":"turnon","关闭开关":"turnoff"}


def pixels(frames):
    """Both video types use the same endpoint-preserving sampling. Do not use labels."""
    x=np.asarray(frames)
    if x.ndim!=4 or x.shape[0]<2 or x.shape[1:]!=(224,224,3) or x.dtype!=np.uint8:
        raise ValueError("expected RGB uint8 [T,224,224,3] with T>=2")
    return x[np.rint(np.linspace(0,len(x)-1,16)).astype(int)].copy()


def history_inputs(commands=None,states=None):
    u=np.zeros((24,7),np.float32)
    q=np.zeros((25,8),np.float32)
    mask=np.zeros(24,bool)
    if commands is None and states is None:
        return u,q,mask
    a,b=np.asarray(commands),np.asarray(states)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=7 or b.shape[1]!=8:
        raise ValueError("own commands [N,7] and observations [N or N+1,8] required")
    if len(b) not in (len(a),len(a)+1) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid causal buffer")
    n=max(0,min(24,len(a),len(b)-1))
    if n:
        u[:n],q[:n+1],mask[:n]=a[:n],b[:n+1],True
    return u,q,mask


def resolve(request, predicted_verbs):
    """External 1-based ordinal or unambiguous predicted verb. None means automatic."""
    if request is None or (isinstance(request,str) and request.upper()=="AUTO"):
        return -1
    if not 1<=len(predicted_verbs)<=4:
        raise ValueError("invalid predicted count")
    if isinstance(request,int) and not isinstance(request,bool) and 1<=request<=len(predicted_verbs):
        return request-1
    if isinstance(request,str):
        key=ALIASES.get(request,request.lower())
        if key in NAMES[:-1] and predicted_verbs.count(key)==1:
            return predicted_verbs.index(key)
    raise ValueError("unknown, repeated or unavailable stage, specify an ordinal")


def step_decision(request_i, valid, ready, done, done_streak,
                  ready_threshold=.60, done_threshold=.70):
    """Single-stage API status. An unavailable target must not fall through to AUTO."""
    if request_i==-1:
        return "AUTO",0
    if not valid or not (0<=request_i<4):
        return "INVALID",0
    if not (0<=ready<=1 and 0<=done<=1):
        raise ValueError("invalid probability")
    if done>=done_threshold:
        return ("DONE" if done_streak>=1 else "CHECK"),done_streak+1
    if ready<ready_threshold:
        return "NOT_READY",0
    return "EXECUTE",0

"""Differentiable components for the *same* video-conditioned ContextFlow policy.

These functions take registered model parameters, never checkpoint paths. The caller
owns the SigLIP trunk, the global demo compressor, action flow, and optimizer.
Shapes, supervision and the NNX integration contract are in INTERFACE.md.
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np

VERBS = ("grasp", "on", "in", "open", "close", "turnon", "turnoff", "other")
K = 4
T = 16


def init(seed, frame_dim, query_dim, token_dim, width=192):
    """Pure initialization. Wrap every returned leaf as one nnx.Param in the policy."""
    rng = np.random.default_rng(seed)
    def matrix(i, o, scale=1.):
        return jnp.asarray(rng.standard_normal((i, o), dtype=np.float32) * np.float32(scale / np.sqrt(i)))
    h = width
    return dict(
        video=matrix(frame_dim, h), change=matrix(frame_dim, h, .4),
        pos=matrix(T, h, .15), query=matrix(query_dim, h),
        count=matrix(h, K), duration=matrix(h, K),
        stage=matrix(h, h), ordinal=matrix(K, h, .25), verb=matrix(h, len(VERBS)),
        status=matrix(3*h, 2), history=matrix(14, h), hist_mix=matrix(h,h),
        hist_gate=matrix(3*h, 1), angle=matrix(h,2),
        local_out=matrix(h, token_dim, .025), hist_out=matrix(h, token_dim, .025),
    )


def unit(x):
    return x * jax.lax.rsqrt(jnp.sum(x*x, axis=-1, keepdims=True) + 1.e-8)


def encode_video(w, features):
    """Shared path for human and robot RGB. No side channel for task or camera."""
    if features.ndim!=3 or features.shape[1]!=T:
        raise ValueError("expected 16 ordered frame features")
    f=features.astype(jnp.float32)
    dx=jnp.diff(f,axis=1,prepend=f[:,:1])
    x=jnp.tanh(f@w["video"] + dx@w["change"] + w["pos"])
    pooled=jnp.mean(x,axis=1)
    count=pooled@w["count"]
    # For each possible number of stages construct strictly ordered, contiguous
    # spans in [0,1]. Marginalise count during training; labels never route actions.
    support=jnp.arange(K)[None,:]<=jnp.arange(K)[:,None]
    duration=pooled@w["duration"]
    widths=jax.nn.softmax(jnp.where(support[None],duration[:,None,:],-1.e4),axis=-1)
    end=jnp.cumsum(widths,axis=-1)
    start=end-widths
    time=(jnp.arange(T,dtype=jnp.float32)+.5)/T
    a=jax.nn.sigmoid((time[None,None,:,None]-start[:,:,None,:])*32.)
    b=jax.nn.sigmoid((time[None,None,:,None]-end[:,:,None,:])*32.)
    weights=jnp.maximum(a-b,0.)*support[None,:,None,:]
    weights=weights/jnp.maximum(weights.sum(axis=-1,keepdims=True),1.e-7)
    return dict(frames=x, global_video=unit(pooled), count_logits=count,
                weights=weights, start=start, end=end)


def history_features(commands, states, valid):
    """First 24 CAUSAL transitions of a previous trial. Raw metric positions."""
    if commands.shape[1:]!=(24,7) or states.shape[1:]!=(25,8) or valid.shape!=commands.shape[:2]:
        raise ValueError("expected [B,24,7] commands, [B,25,8] pre-action states, [B,24] mask")
    u=jnp.where(valid[...,None],commands.astype(jnp.float32),0.)
    dp=jnp.where(valid[...,None],jnp.diff(states[...,:3].astype(jnp.float32),axis=1),0.)
    v=dp*100.
    a,b=unit(u[...,:2]),unit(v[...,:2])
    dot=(a*b).sum(-1)
    cross=a[...,0]*b[...,1]-a[...,1]*b[...,0]
    magnitudes=jnp.stack((jnp.sum(u[...,:2]**2,-1),jnp.sum(v[...,:2]**2,-1)),axis=-1)
    pair=jnp.concatenate((u,v,dot[...,None],cross[...,None],magnitudes),axis=-1)
    return jnp.clip(pair,-5.,5.)


def read(w, video, current, commands, states, valid, request, present,
         *, hard=False, disable_read=False, disable_history=False):
    """request is zero-based; -1 denotes AUTO. No labels accepted by this path."""
    batch=current.shape[0]
    if request.shape!=(batch,) or present.shape!=(batch,):
        raise ValueError("one request and one demo mask per query")
    count_logits=video["count_logits"]
    counts=jnp.argmax(count_logits,axis=-1)+1
    prob=jax.nn.softmax(count_logits)
    if hard:
        prob=jax.nn.one_hot(counts-1,K)
    seg=jnp.einsum("bn,bntk->btk",prob,video["weights"])
    pooled=jnp.einsum("btk,bth->bkh",seg,video["frames"])
    pooled=pooled/jnp.maximum(seg.sum(1)[...,None],1.e-6)
    slots=jnp.tanh(pooled+w["ordinal"])
    q=jnp.tanh(current.astype(jnp.float32)@w["query"])
    active=jnp.cumsum(prob[:,::-1],axis=1)[:,::-1]
    logits=jnp.einsum("bd,bkd->bk",q@w["stage"],slots)/jnp.sqrt(q.shape[-1])
    logits=logits+jnp.log(jnp.maximum(active,1.e-8))
    if hard:
        logits=jnp.where(jnp.arange(K)<counts[:,None],logits,-1.e4)
    auto=jax.nn.softmax(logits,axis=-1)
    manual=jax.nn.one_hot(request,K)
    weights=jnp.where((request==-1)[:,None],auto,manual)
    selected=jnp.einsum("bk,bkd->bd",weights,slots)
    ok=(request>=-1)&(request<counts)
    demo=present.astype(bool)[:,None]
    selected=jnp.where(demo,selected,0.)
    valid=valid.astype(bool)
    if disable_history:
        valid=jnp.zeros_like(valid)
    h=jnp.tanh(history_features(commands,states,valid)@w["history"])
    h=jnp.where(valid[...,None],h,0.).sum(1)/jnp.maximum(valid.sum(1,keepdims=True),1)
    h=jnp.tanh(h@w["hist_mix"])
    with_hist=jnp.any(valid,axis=1)[:,None]
    signal=jnp.concatenate([q,selected,h],axis=-1)
    gate=jax.nn.sigmoid(signal@w["hist_gate"]-1.)
    hist=jnp.where(with_hist,gate*(h@w["hist_out"]),0.)
    local=selected@w["local_out"]
    if disable_read:
        local=jnp.zeros_like(local)
        # Remove the local read from the history gate as well.
        no_selection=jnp.concatenate([q,jnp.zeros_like(selected),h],axis=-1)
        gh=jax.nn.sigmoid(no_selection@w["hist_gate"]-1.)
        hist=jnp.where(with_hist,gh*(h@w["hist_out"]),0.)
    if disable_history:
        hist=jnp.zeros_like(hist)
    residual=local+hist
    pick=(jnp.arange(batch),counts-1)
    return dict(count=counts, count_logits=count_logits, segment_prob=seg,
                stage_logits=logits, auto=auto, selected_weight=weights,
                spans=jnp.stack([video["start"][pick],video["end"][pick]],-1),
                verb_logits=slots@w["verb"], status_logits=signal@w["status"],
                request_valid=ok & present.astype(bool), residual=residual,
                angle_vector=h@w["angle"], video_embedding=video["global_video"])


def inject(current_tokens, current_mask, result):
    """Apply the same residual in training and each replan. Keep all token positions."""
    delta=result["residual"][:,None,:].astype(current_tokens.dtype)
    return current_tokens+jnp.where(current_mask[...,None],delta,0.)


def _average(values, mask):
    return jnp.sum(jnp.where(mask,values,0.))/jnp.maximum(1,jnp.sum(mask))


def _ce(logits, labels):
    labels=jnp.asarray(labels)
    ok=(labels>=0)&(labels<logits.shape[-1])
    onehot=jax.nn.one_hot(labels,logits.shape[-1])
    return _average(-(onehot*jax.nn.log_softmax(logits)).sum(-1),ok)


def losses(r, y):
    """Training-only targets. -1 marks unavailable categorical labels."""
    aux=dict(count=_ce(r["count_logits"],y["count0"]),
             segment=_ce(jnp.log(jnp.maximum(r["segment_prob"],1.e-8)),y["segments"]),
             stage=_ce(r["stage_logits"],y["active"]),
             verb=_ce(r["verb_logits"],y["verbs"]))
    labels=y["status"]
    safe=jnp.maximum(labels,0).astype(jnp.float32)
    aux["status"]=_average(jax.nn.softplus(r["status_logits"])-safe*r["status_logits"],labels>=0)
    diff=jnp.mean((r["angle_vector"]-y["angle_vector"])**2,axis=-1)
    aux["angle"]=_average(diff,y["angle_valid"].astype(bool))
    return aux


def cross_view(human,robot,same,temperature=.10):
    """Two [N,H] matrices for paired training-only embeddings. Multi-positive loss."""
    score=unit(human)@unit(robot).T/temperature
    def one(logits,match):
        numerator=jax.nn.logsumexp(jnp.where(match,logits,-1.e4),axis=1)
        denom=jax.nn.logsumexp(logits,axis=1)
        usable=match.any(1)&(~match).any(1)
        return _average(denom-numerator,usable)
    return .5*(one(score,same)+one(score.T,same.T))


def objective(flow,aux,alignment):
    """One scalar for one training step. flow is the real masked action flow loss."""
    return (flow+.10*aux["count"]+.20*aux["segment"]+.25*aux["stage"]
            +.10*aux["verb"]+.10*aux["status"]+.10*aux["angle"]+.10*alignment)

"""Joint training and cached sampling for video_icl/code/contextflow/model.py.

Attach the new parameters before nnx.split(). Use this loss and this sampler as a pair.
No inference path accepts target slots, scene metadata or simulator transitions.
"""
from __future__ import annotations
import jax
import jax.numpy as j
import joint_core as core


def attach(model, token_width=2048, seed=1222, hidden=192):
    """Use on the actual vid_a_robot graph once. Do not add a second policy."""
    import flax.nnx as nnx
    if hasattr(model,"joint"):
        raise ValueError("joint parameters already attached")
    c=model.cfg
    if not (tuple(c.demo_modalities)==("image",) and tuple(c.demo_cameras)==("video",)
            and c.demo_frames==16 and c.image_queries==64 and c.continuous_state):
        raise ValueError("use video-only vid_a_robot configuration")
    values=core.init(seed,token_width,token_width+8,token_width,hidden)
    model.joint={k:nnx.Param(v) for k,v in values.items()}
    return model


def weights(model):
    return {k:v.value for k,v in model.joint.items()}


def merge_base(new_tree,base_tree):
    """Pure parameter dicts from the *full* old checkpoint and enlarged graph."""
    from flax.traverse_util import flatten_dict,unflatten_dict
    fresh,old=flatten_dict(new_tree),flatten_dict(base_tree)
    required={k for k in fresh if k[0]!="joint"}
    if set(old)!=required or len(required)==len(fresh):
        raise ValueError("wrong key set: compare full parameter trees and remove only the exact wrapper")
    for k in required:
        if old[k].shape!=fresh[k].shape:
            raise ValueError(f"shape mismatch at {k}")
        fresh[k]=old[k]
    return unflatten_dict(fresh)


def mask(valid,ar):
    block=j.cumsum(j.broadcast_to(ar,valid.shape),axis=1)
    return ((block[:,None,:]<=block[:,:,None]) & valid[:,None,:] & valid[:,:,None])


def demo(model,w,rgb,present):
    b=rgb.shape[0]
    if rgb.shape!=(b,16,224,224,3) or rgb.dtype!=j.uint8:
        raise ValueError("uint8 RGB [batch,16,224,224,3] required")
    px=rgb.reshape(b*16,224,224,3).astype(j.float32)/255.*2.-1.
    tokens,_=model.PaliGemma.img(px,train=False)
    if not model.cfg.demo_siglip_grad:
        tokens=jax.lax.stop_gradient(tokens)
    tokens=tokens.reshape(b,16,*tokens.shape[1:])
    global_tokens=model.demo_image_comp(tokens,cam_ids=j.zeros((b,),j.int32))
    if global_tokens.shape[1]!=64:
        raise ValueError("expected 64 global context tokens")
    valid=j.broadcast_to(present[:,None],global_tokens.shape[:2])
    frame_features=tokens.astype(j.float32).mean(axis=2)
    encoded=core.encode_video(w,frame_features)
    return global_tokens, valid, encoded


def current(model,w,obs,images,encoded,present,history,request,hard,
            disable_read=False,disable_history=False):
    tokens,valid,ar=model.embed_current(obs,images)
    n=tokens.shape[1]-obs.tokens.shape[1]
    if n<=0:
        raise ValueError("no current image tokens")
    pooled=j.sum(tokens[:,:n].astype(j.float32)*valid[:,:n,None],axis=1)
    pooled=pooled/j.maximum(1,valid[:,:n].sum(1,keepdims=True))
    q=j.concatenate((pooled,obs.state[:,:8].astype(j.float32)),axis=1)
    r=core.read(w,encoded,q,*history,request,present,hard=hard,
                disable_read=disable_read,disable_history=disable_history)
    return core.inject(tokens,valid,r),valid,ar,r


def train_loss(model,rng,obs,rgb,present,history,request,actions,step_mask,labels,
               semantic_group,*,train=True):
    """One batch with paired halves (human first, robot second); metadata only used in losses."""
    n=rgb.shape[0]
    if n%2 or n<4:
        raise ValueError("use at least two paired examples")
    w=weights(model)
    pre,noise_key,tkey=jax.random.split(rng,3)
    demo_tok,dm,encoded=demo(model,w,rgb,present)
    images=model._current_images(pre,obs,train=train)
    cur,cm,ar,r=current(model,w,obs,images,encoded,present,history,request,False)
    noise=jax.random.normal(noise_key,actions.shape)
    time=jax.random.beta(tkey,1.5,1,(n,))*.999+.001
    t=time[:,None,None]
    xt=t*noise+(1-t)*actions
    st,sm,sa,cond=model._embed_actions(xt,time,obs.state)
    pre_tok=j.concatenate((demo_tok,cur),axis=1)
    valid=j.concatenate((dm,cm,sm),axis=1)
    attn=mask(valid,j.concatenate((j.zeros(dm.shape[1],bool),ar,sa)))
    (_,out),_=model.PaliGemma.llm([pre_tok,st],mask=attn,positions=j.cumsum(valid,axis=1)-1,
                                   adarms_cond=[None,cond])
    vt=model.action_out_proj(out[:,-model.action_horizon:])
    mse=j.mean(j.square((vt-(noise-actions))[...,:model.cfg.loss_dims]),axis=-1)
    flow=core._average(mse,step_mask.astype(bool))
    b=n//2
    emb=r["video_embedding"]
    same=semantic_group[:b,None]==semantic_group[None,b:]
    align=core.cross_view(emb[:b],emb[b:],same)
    aux=core.losses(r,labels)
    loss=core.objective(flow,aux,align)
    return loss,dict(aux,flow=flow,align=align)


def retry_angle_loss(model, history, angle_vector, angle_valid):
    """History-only D supervision with no assumed B scene correspondence.

    D's E51 retries provide causal commands/states and an angle target, but no
    exact converted RGB/target key shared with B.  This loss therefore trains
    only the same history encoder and angle head.  It never feeds D metadata or
    its target arrays through the visual action route.
    """
    commands, states, valid = history
    w = weights(model)
    h = j.tanh(core.history_features(commands, states, valid) @ w["history"])
    h = j.where(valid[..., None], h, 0.).sum(1) / j.maximum(valid.sum(1, keepdims=True), 1)
    h = j.tanh(h @ w["hist_mix"])
    pred = h @ w["angle"]
    diff = j.mean(j.square(pred - angle_vector), axis=-1)
    return core._average(diff, angle_valid.astype(bool))


def prepare(model,rgb,present):
    """Cache only support features. Invalidate on demo or checkpoint change."""
    t,v,enc=demo(model,weights(model),rgb,present)
    _,kv=model.PaliGemma.llm([t,None],mask=mask(v,j.zeros(v.shape[1],bool)),
                             positions=j.cumsum(v,axis=1)-1)
    return kv,v,enc,present


def sample(model,rng,obs,cache,history,request,*,num_steps=10,noise=None,
           disable_read=False,disable_history=False):
    """Returns normalized action chunks and raw index/status outputs. Enforce status before execution."""
    w=weights(model)
    kv0,dm,enc,present=cache
    images=model._current_images(None,obs,train=False)
    tok,cm,ar,r=current(model,w,obs,images,enc,present,history,request,True,
                        disable_read,disable_history)
    attention=j.concatenate((dm[:,None,:]&cm[:,:,None],mask(cm,ar)),axis=-1)
    positions=j.sum(dm,axis=1)[:,None]+j.cumsum(cm,axis=1)-1
    _,kv=model.PaliGemma.llm([tok,None],mask=attention,positions=positions,kv_cache=kv0)
    valid=j.concatenate((dm,cm),axis=1)
    batch=cm.shape[0]
    if noise is None:
        noise=jax.random.normal(rng,(batch,model.action_horizon,model.action_dim))
    dt=-1./num_steps
    def body(carry):
        x,t=carry
        st,sm,sa,c=model._embed_actions(x,j.broadcast_to(t,(batch,)),obs.state)
        full=j.concatenate((j.broadcast_to(valid[:,None,:],(batch,st.shape[1],valid.shape[1])),
                            mask(sm,sa)),axis=-1)
        pos=j.sum(valid,axis=-1)[:,None]+j.cumsum(sm,axis=1)-1
        (_,out),_=model.PaliGemma.llm([None,st],mask=full,positions=pos,kv_cache=kv,
                                       adarms_cond=[None,c])
        return x+dt*model.action_out_proj(out[:,-model.action_horizon:]),t+dt
    x,_=jax.lax.while_loop(lambda carry:carry[1]>=-dt/2,body,(noise,1.))
    return x,r

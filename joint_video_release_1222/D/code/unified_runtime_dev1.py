"""One-policy inference facade for the joint video strategy.

This boundary deliberately accepts only decoded RGB, current robot state, a
short user request, and the strategy's own causal history.  No task id,
filename, source tag, target label, or simulator truth enters the model.
"""
from __future__ import annotations
import pathlib
import numpy as np
import jax
import jax.numpy as jnp

import runtime as api
import policy_bridge
from contextflow import data as data_mod
from contextflow.model import CFObservation
from joint_checkpoint import load_joint


class UnifiedPolicy:
    def __init__(self, model, cfg, *, seed=0):
        self.model,self.cfg=model,cfg
        self.rng=jax.random.key(seed)
        self.norm=data_mod.load_norm_stats(str(cfg.norm_stats_dir)+"/norm_stats.json")
        self.transform=data_mod.CFTransform(self.norm,cfg.model.max_token_len,cfg.model.action_dim,cfg.model.continuous_state)
        self.rgb=None;self.present=jnp.ones((1,),bool);self.cache=None;self.encoded=None
        self.commands=[];self.states=[];self.done_streak=0;self.last_result=None

    @classmethod
    def load(cls,bundle,base_checkpoint,*,seed=0):
        model,cfg=load_joint(base_checkpoint,bundle)
        return cls(model,cfg,seed=seed)

    def set_demo(self,rgb):
        self.rgb=jnp.asarray(api.pixels(rgb))[None]
        self.present=jnp.ones((1,),bool)
        self.cache=policy_bridge.prepare(self.model,self.rgb,self.present)
        self.encoded=self.cache[2]
        return self.inspect_demo()

    def inspect_demo(self):
        if self.encoded is None: raise RuntimeError("set_demo must be called first")
        count=int(np.asarray(jnp.argmax(self.encoded["count_logits"])+1))
        start=np.asarray(self.encoded["start"]).reshape(-1)[:count]
        end=np.asarray(self.encoded["end"]).reshape(-1)[:count]
        # Verb names are readouts, not routing metadata.
        w=policy_bridge.weights(self.model)
        slots=np.asarray(self.encoded["global_video"])[:,None,:]
        # Use an explicit neutral query for inspect; stage names remain model
        # predictions and are not supplied by labels.
        verbs=np.asarray(jax.nn.softmax(self.encoded["global_video"]@w["verb"],axis=-1))[0]
        verb=api.NAMES[int(np.argmax(verbs))]
        return dict(count=count,segments=[dict(index=i+1,start=float(start[i]),end=float(end[i]),verb=verb,confidence=float(np.max(verbs))) for i in range(count)])

    def _obs(self,top,wrist,state):
        cur=self.transform.current(np.asarray(top),np.asarray(wrist),np.asarray(state,np.float32),"")
        return CFObservation.from_dict({k:jnp.asarray(v)[None] if not isinstance(v,dict)
            else {kk:jnp.asarray(vv)[None] for kk,vv in v.items()} for k,v in cur.items()})

    def act(self,top,wrist,state,request=None):
        if self.cache is None: raise RuntimeError("set_demo must be called first")
        info=self.inspect_demo(); verbs=[x["verb"] for x in info["segments"]]
        req=api.resolve(request,verbs)
        status_req=jnp.asarray([req],jnp.int32)
        u,q,mask=api.history_inputs(self.commands,self.states) if self.commands else api.history_inputs(None,None)
        history=(jnp.asarray(u)[None],jnp.asarray(q)[None],jnp.asarray(mask)[None])
        obs=self._obs(top,wrist,state)
        self.rng,key=jax.random.split(self.rng)
        normalized,result=policy_bridge.sample(self.model,key,obs,self.cache,history,status_req,num_steps=10)
        # sample returns the model's padded normalized 32-dimensional actions.
        actions_n=np.asarray(normalized)[0,:,:7]
        actions=data_mod.quantile_unnormalize(actions_n,self.norm["actions"])
        stage=np.asarray(result["stage_logits"])[0];prob=np.asarray(jax.nn.softmax(stage));ready=float(np.max(prob))
        done=float(np.asarray(jax.nn.sigmoid(result["status_logits"])[0,1]))
        decision, self.done_streak=api.step_decision(req,bool(np.asarray(result["request_valid"])[0]),ready,done,self.done_streak)
        if decision in ("INVALID","NOT_READY","CHECK","DONE"):
            actions=np.zeros_like(actions)
        self.last_result=dict(request=req,decision=decision,ready=ready,done=done,segments=info["segments"])
        # Retain only actions actually exposed to the caller.  The caller should
        # append post-action state through the next act call; this is the causal
        # buffer consumed on a future retry.
        if decision in ("AUTO","EXECUTE"):
            self.commands.extend(np.asarray(actions[:5],np.float32).tolist())
            self.states.extend([np.asarray(state,np.float32).tolist()] * 5)
            self.commands=self.commands[-24:];self.states=self.states[-25:]
        return np.asarray(actions,np.float32),dict(self.last_result,model_version="joint-video-1222-v1")

    def end_attempt(self,failed):
        if not failed:
            self.commands=[];self.states=[]
        return dict(failed=bool(failed),history_steps=len(self.commands),history_valid=min(len(self.commands),24))

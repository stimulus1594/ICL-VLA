"""JAX synthetic backbone exercising the joint flow loss and cached sampler.
A real NNX restore and LIBERO replay are separate server release checks.
"""
from types import SimpleNamespace as NS
import unittest

import jax
import jax.numpy as j
import numpy as np

import joint_core as core
import policy_bridge as bridge


class Mini:
    def __init__(self,params):
        self.joint={k:NS(value=v) for k,v in params.items()}
        self.cfg=NS(demo_siglip_grad=True,loss_dims=7)
        self.action_dim=8
        self.action_horizon=5
        self.PaliGemma=NS(img=self.img,llm=self.llm)

    def img(self,x,train):
        return j.tile(x[:,0,0,None,:],(1,1,4)),None

    def demo_image_comp(self,x,cam_ids):
        return j.repeat(x[:,:,0,:],4,axis=1)

    def _current_images(self,rng,obs,train):
        return obs.images

    def embed_current(self,obs,images):
        return images,j.ones(images.shape[:2],bool),j.array([True,False,False,False])

    def _embed_actions(self,x,t,state):
        return x,j.ones(x.shape[:2],bool),j.array([True,False,False,False,False]),t

    def llm(self,xs,mask,positions,kv_cache=None,adarms_cond=None):
        p,s=xs
        prev=0. if kv_cache is None else kv_cache
        if p is not None:
            prev=prev+j.sum(p[:,:,:8]*mask[:,-1:,-(p.shape[1]+(0 if s is None else s.shape[1])):][:,:,:p.shape[1]].transpose(0,2,1),axis=1)
        return (None,None if s is None else s+prev[:,None,:]/10.),prev

    def action_out_proj(self,x):
        return x


class JointFlow(unittest.TestCase):
    def test_training_and_cached_inference(self):
        b=4
        p=core.init(10,12,20,12,12)
        k=jax.random.PRNGKey(123)
        vid=j.broadcast_to(jax.random.randint(k,(b,16,1,1,3),0,255,dtype=j.uint8),(b,16,224,224,3))
        obs=NS(tokens=j.zeros((b,1),j.int32),images=j.ones((b,4,12)),state=j.ones((b,8)))
        hist=(jax.random.normal(k,(b,24,7)),jax.random.normal(k,(b,25,8)),j.ones((b,24),bool))
        pre=j.ones((b,),bool)
        req=j.array([-1,1,-1,0])
        lab=dict(count0=j.ones(b,j.int32),segments=j.tile(j.arange(16)//8,(b,1)),
                 verbs=j.tile(j.array([0,1,-1,-1]),(b,1)),active=j.ones(b,j.int32),
                 status=j.zeros((b,2)),angle_vector=j.ones((b,2)),angle_valid=pre)
        def obj(w):
            loss,metrics=bridge.train_loss(Mini(w),k,obs,vid,pre,hist,req,j.ones((b,5,8)),
                                         j.ones((b,5),bool),lab,j.array([1,2,1,2]))
            return metrics["flow"],loss
        (flow,total),grad=jax.value_and_grad(obj,has_aux=True)(p)
        self.assertTrue(np.isfinite([flow,total]).all())
        for key in ("video","stage","history","hist_out","local_out"):
            self.assertGreater(float(j.linalg.norm(grad[key])),0.,key)
        model=Mini(p)
        cache=bridge.prepare(model,vid,pre)
        plain,_=bridge.sample(model,k,obs,cache,hist,req,num_steps=3,disable_history=True)
        full,res=bridge.sample(model,k,obs,cache,hist,req,num_steps=3)
        self.assertEqual(full.shape,(b,5,8))
        self.assertTrue(np.isfinite(full).all())
        self.assertGreater(float(j.linalg.norm(full-plain)),0.)
        self.assertEqual(res["stage_logits"].shape,(b,4))

    def test_blocking(self):
        mask=bridge.mask(j.array([[1,1,0,1,1,1]],bool),j.array([0,0,0,1,0,1],bool))
        self.assertFalse(bool(mask[0,0,3]))
        self.assertFalse(bool(mask[0,3,5]))
        self.assertFalse(bool(mask[0,:,2].any()))
        self.assertTrue(bool(mask[0,5,0]))


if __name__=="__main__":
    unittest.main()

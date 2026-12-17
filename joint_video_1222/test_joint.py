"""Small differentiable checks on synthetic feature tensors, not benchmark scores."""
import unittest
import numpy as np
import jax
import jax.numpy as j
import joint_core as core
from runtime import pixels,history_inputs,resolve,step_decision,NAMES


class Checks(unittest.TestCase):
    def test_runtime(self):
        self.assertEqual(NAMES,core.VERBS)
        rgb=np.zeros((29,224,224,3),np.uint8)
        rgb[-1]=99
        self.assertEqual(pixels(rgb)[-1,0,0,0],99)
        self.assertRaises(ValueError,pixels,np.zeros((10,8)))
        u,q,m=history_inputs(np.ones((9,7)),np.ones((9,8)))
        self.assertEqual(m.sum(),8)
        self.assertTrue((u[8:]==0).all())
        self.assertEqual(resolve("抓取",["grasp","in"]),0)
        self.assertEqual(resolve(2,["grasp","in"]),1)
        self.assertEqual(resolve("AUTO",[]),-1)
        for arg in ("open",0,False,5,"other"):
            self.assertRaises(ValueError,resolve,arg,["open","open"])
        self.assertEqual(step_decision(1,True,.1,.1,0)[0],"NOT_READY")
        self.assertEqual(step_decision(1,True,.2,.9,1)[0],"DONE")
        self.assertEqual(step_decision(1,False,1.,0.,0)[0],"INVALID")

    def setUp(self):
        self.p=core.init(11,7,9,12,16)
        g=np.random.default_rng(1)
        self.f=j.asarray(g.normal(size=(4,16,7)),j.float32)
        self.q=j.asarray(g.normal(size=(4,9)),j.float32)
        self.u=j.asarray(g.normal(size=(4,24,7)),j.float32)
        self.s=j.asarray(g.normal(size=(4,25,8)),j.float32)
        self.v=j.ones((4,24),bool)
        self.pres=j.ones(4,bool)
        self.ids=j.array([-1,0,1,-1])

    def test_paths(self):
        coded=core.encode_video(self.p,self.f)
        def read(ids=self.ids,valid=self.v,**kw):
            return core.read(self.p,coded,self.q,self.u,self.s,valid,ids,self.pres,**kw)
        x=read()
        np.testing.assert_allclose(x["segment_prob"].sum(-1),1.,atol=1e-5)
        np.testing.assert_allclose(x["auto"].sum(-1),1.,atol=1e-5)
        self.assertTrue(np.all(np.asarray(x["spans"][:,:,1])>=np.asarray(x["spans"][:,:,0])))
        y=read(j.ones(4,dtype=int),hard=True)
        self.assertTrue(np.all(np.asarray(y["request_valid"])==(np.asarray(y["count"])>=2)))
        a=read(j.zeros(4,dtype=int))["residual"]
        b=read(j.ones(4,dtype=int))["residual"]
        self.assertGreater(float(j.linalg.norm(a-b)),0.)
        c=read(valid=~self.v)
        d=read(disable_history=True)
        np.testing.assert_allclose(c["residual"],d["residual"])
        np.testing.assert_allclose(c["status_logits"],d["status_logits"])
        self.assertGreater(float(j.linalg.norm(x["residual"]-c["residual"])),0.)
        z=read(disable_history=True,disable_read=True)
        np.testing.assert_array_equal(z["residual"],0.)
        toks=j.ones((4,3,12))
        mask=j.array([[True,True,False]]*4)
        np.testing.assert_array_equal(core.inject(toks,mask,x)[:,2],toks[:,2])

    def test_gradient(self):
        labels=dict(count0=j.array([1,1,2,3]),segments=j.tile(j.arange(16)//8,(4,1)),
                    active=j.array([1,0,1,-1]),verbs=j.array([[0,2,-1,-1]]*4),
                    status=j.array([[1,0]]*4),angle_vector=j.ones((4,2)),angle_valid=j.array([1,1,1,0]))
        def call(w,auxiliary):
            v=core.encode_video(w,self.f)
            r=core.read(w,v,self.q,self.u,self.s,self.v,self.ids,self.pres)
            # Dummy differentiable output only checks connectivity; the GPU trainer must use actual flow.
            dummy=j.mean((r["residual"]-.5)**2)
            if not auxiliary:
                return dummy
            align=core.cross_view(v["global_video"][:2],v["global_video"][2:],j.eye(2,dtype=bool))
            return core.objective(dummy,core.losses(r,labels),align)
        for both in (False,True):
            loss,g=jax.jit(jax.value_and_grad(lambda w:call(w,both)))(self.p)
            self.assertTrue(j.isfinite(loss))
            for name in (self.p if both else ("video","stage","duration","local_out","history","hist_out","hist_gate")):
                self.assertTrue(0<float(j.linalg.norm(g[name]))<np.inf,name)

if __name__=="__main__":
    unittest.main()

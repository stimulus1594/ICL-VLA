"""Small NNX round-trip smoke check. Requires the server JAX/Flax environment."""
import copy
from types import SimpleNamespace
import unittest
from flax import nnx, serialization
import jax
import jax.numpy as j
import numpy as np
import policy_bridge as bridge
import joint_core as core


class Fixture(nnx.Module):
    def __init__(self):
        self.cfg=SimpleNamespace(demo_modalities=("image",),demo_cameras=("video",),
                                 demo_frames=16,image_queries=64,continuous_state=True)
        self.action=nnx.Param(j.eye(8))


class CheckNNX(unittest.TestCase):
    def test_full_restore(self):
        base=Fixture()
        base.action.value*=2
        old=nnx.state(base).to_pure_dict()
        model=bridge.attach(Fixture(),token_width=8,hidden=12)
        graph,state=nnx.split(model)
        migrated=bridge.merge_base(state.to_pure_dict(),old)
        state.replace_by_pure_dict(migrated)
        model=nnx.merge(graph,state)
        np.testing.assert_array_equal(model.action.value,2*j.eye(8))
        self.assertTrue("joint" in nnx.state(model,nnx.Param).to_pure_dict())
        f=jax.random.normal(jax.random.PRNGKey(17),(2,16,8))
        def evaluate(m):
            w=bridge.weights(m)
            enc=core.encode_video(w,f)
            h=j.ones((2,24,7))
            s=j.arange(25*8,dtype=j.float32).reshape(1,25,8)/500.
            y=core.read(w,enc,j.ones((2,16)),h,j.tile(s,(2,1,1)),j.ones((2,24),bool),
                        j.array([-1,1]),j.ones(2,bool))
            return y["residual"]@m.action.value
        def loss(m):
            return ((evaluate(m)-.2)**2).mean()
        grads=nnx.grad(loss)(model)
        params=nnx.state(model,nnx.Param)
        changed=jax.tree_util.tree_map(lambda a,g:a-.001*g,params,grads)
        before=evaluate(model)
        nnx.update(model,changed)
        after=evaluate(model)
        self.assertGreater(float(j.linalg.norm(before-after)),0)
        # One complete weight tree serialized. No dependency on a source checkpoint.
        snapshot=serialization.msgpack_serialize(jax.device_get(nnx.state(model).to_pure_dict()))
        fresh=bridge.attach(Fixture(),token_width=8,seed=77,hidden=12)
        graph,params=nnx.split(fresh)
        params.replace_by_pure_dict(jax.tree.map(j.asarray,serialization.msgpack_restore(snapshot)))
        np.testing.assert_allclose(after,evaluate(nnx.merge(graph,params)),rtol=1e-6,atol=1e-6)
        wrong=copy.deepcopy(old)
        wrong["action"]=j.ones((8,1))
        self.assertRaises(ValueError,bridge.merge_base,nnx.state(model).to_pure_dict(),wrong)


if __name__=="__main__":
    unittest.main()

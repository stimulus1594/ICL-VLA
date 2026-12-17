import unittest
import numpy as np
import runtime

class TestUnifiedBoundary(unittest.TestCase):
    def test_pixels_and_requests(self):
        x=np.zeros((20,224,224,3),np.uint8);y=runtime.pixels(x)
        self.assertEqual(y.shape,(16,224,224,3));self.assertEqual(runtime.resolve("AUTO",["grasp"]),-1)
        self.assertEqual(runtime.resolve(1,["grasp"]),0)
        self.assertEqual(runtime.resolve("抓取",["grasp"]),0)
        with self.assertRaises(ValueError):runtime.resolve("grasp",["grasp","grasp"])
    def test_history_and_gate(self):
        u,q,m=runtime.history_inputs(np.ones((4,7)),np.ones((5,8)))
        self.assertEqual(int(m.sum()),4);self.assertEqual(u.shape,(24,7));self.assertEqual(q.shape,(25,8))
        self.assertEqual(runtime.step_decision(-1,False,.0,.0,0)[0],"AUTO")
        self.assertEqual(runtime.step_decision(0,True,.8,.1,0)[0],"EXECUTE")
        self.assertEqual(runtime.step_decision(0,True,.8,.8,0)[0],"CHECK")

if __name__=='__main__':unittest.main()

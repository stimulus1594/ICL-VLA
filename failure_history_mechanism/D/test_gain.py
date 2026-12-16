"""CPU tests with the original runner, a fake environment and no model weights."""
import copy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

from gain import (ARMS, addition, jobs, order, plan, rotate, trial, turn)
from score import check_attempts, compare, stable

ll=Path(os.environ["LL_ROOT"])
sys.path[:0]=[str(ll/s) for s in ("lib","code_cf","tests")]
import helpers
import latent
import multi_attempt as m
from libero_icl import common


class Toy:
    def __init__(self):
        self.key=7

    def get_rng_state(self):
        return self.key

    def set_rng_state(self,key):
        self.key=key

    def reseed(self,seed):
        self.key=seed

    def set_context_arrays(self,history):
        active=history is not None
        self.cache=(active,np.full((1,128),active))

    def set_history_arrays(self,items):
        self.set_context_arrays(items[-1] if items else None)
        self.history_info={}

    def infer(self,im,wrist,state,prompt):
        rng=np.random.default_rng(self.key)
        self.key+=1
        a=rng.normal(0.,0.002,(5,7))
        a[:,0]+=.25
        return rotate(a,-22 if self.cache[0] else 0.),{}


def fixture(theta=37,idx=35,goal=10.):
    suite=helpers.FakeSuite(50)
    env=helpers.FakeEnv(goal_dist=goal)
    angle=theta if idx%2==0 else -theta
    t=m.Task(env,Toy(),helpers.args_for("libero_goal",15),
             m.Options(attempts=2,theta=angle),"libero_goal",7,
             suite.get_task(7),suite.get_task_init_states(7),l2=latent.RotatedActions(env,angle))
    t.max_steps=40
    with patch.object(common,"obs_to_images",lambda obs:helpers.fake_images(obs,size=8)):
        row=trial(m,t,"goal07",idx,theta)
    env.close()
    return row


class Checks(unittest.TestCase):
    def test_angle(self):
        a=np.random.default_rng(1).normal(size=(5,7))
        for angle in (-70,-12.,0.,25.):
            h=rotate(a,angle)
            delta,flag=turn(a,h)
            self.assertFalse(flag)
            self.assertAlmostEqual(delta,angle)
            np.testing.assert_array_equal(a[:,2:],h[:,2:])
            np.testing.assert_allclose(np.linalg.norm(a[:,:2],axis=1),np.linalg.norm(h[:,:2],axis=1))
            self.assertAlmostEqual(addition("plus",0,delta),np.clip(angle,-15,15))
            self.assertAlmostEqual(addition("minus",5,delta),-np.clip(angle,-15,15))
        self.assertEqual(turn(a,a*0),(0.,True))

    def test_schedule(self):
        self.assertEqual(addition("late",20,12.),0.)
        self.assertEqual(addition("late",25,12.),12.)
        self.assertEqual(addition("early",20,-19.),-15.)
        self.assertEqual(addition("early",25,-19.),0.)

    def test_cells(self):
        cells=list(jobs())
        full={(j["task"],j["init"]):j["slot"] for j in cells if j["phase"]=="test"}
        self.assertEqual((len(cells),len(full),len(list(jobs(True)))),(94,90,8))
        self.assertEqual(set(full.values()),set(range(8)))
        for j in cells:
            if j["phase"]=="replica":
                self.assertNotEqual(j["slot"],full[j["task"],j["init"]])

    def test_rng_reset_and_prefix(self):
        for z,i in [(-37,35),(37,35),(-37,36),(37,36)]:
            r=fixture(z,i)
            self.assertEqual(set(r["arms"]),set(ARMS))
            check_attempts(r)
            self.assertEqual(stable(r),stable(fixture(z,i)))
            self.assertEqual(r["arms"]["plus"]["trace"][0]["applied"],-15.)
            self.assertEqual(r["arms"]["minus"]["trace"][0]["applied"],15.)
            self.assertAlmostEqual(r["fit"],z,places=4)
            self.assertEqual(r["arms"]["own"]["num_inferences"],8)

    def test_first_success(self):
        r=fixture(goal=.001)
        check_attempts(r)
        self.assertTrue(r["first"]["success"])
        self.assertEqual(r["arms"],{})

    def test_corruption(self):
        r=fixture()
        for arm,field in (("plus","policy_seed"),("own","scene"),("late","np_rng_before_reset")):
            broken=copy.deepcopy(r)
            broken["arms"][arm][field]=None
            with self.assertRaises(ValueError):
                check_attempts(broken)
        r["arms"]["sham"]["commands"][0][3]=1.
        with self.assertRaisesRegex(ValueError,"sham"):
            check_attempts(r)

    def test_grouped_signs(self):
        rows=[]
        for t in plan.TASKS:
            for i in plan.TEST:
                for z in (-37,37):
                    rows.append(dict(task=t,init=i,arms={"own":{"success":z<0},"plus":{"success":z>0}}))
        both=compare(rows,"plus")
        self.assertEqual((both["n"],both["nonzero_scenes"],both["p_raw"]),(180,0,1.))
        self.assertEqual((both["only_intervention"],both["only_own"]),(90,90))


if __name__=="__main__":
    unittest.main()

"""No GPU or checkpoints. Exercise the real multi_attempt loop on deterministic CPU fixtures."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch
import numpy as np

from protocol import (ARMS,GRID,PRIMARY,ROLES,HELD,TASKS,conditions,jobs,rotate,plan,version)
import engine
import statistics6 as stat
from test_gain import Toy, helpers, common, m, latent


def simulate(role,cond,i=35,goal=10,steps=35):
    suite=helpers.FakeSuite(50)
    env=helpers.FakeEnv(goal_dist=goal)
    task=HELD[0] if role=="B" else "goal07"
    s,tid=TASKS[task]
    opts,l2=engine.make_l2(m,env,s,tid,i,cond,10)
    t=m.Task(env,Toy(),helpers.args_for(s,15),opts,s,tid,suite.get_task(tid),
             suite.get_task_init_states(tid),None,l2)
    t.max_steps=steps
    with patch.object(common,"obs_to_images",lambda obs:helpers.fake_images(obs,size=8)):
        row=engine.collect(m,t,role,task,i,cond)
    env.close()
    stat.check_row(role,row,cond)
    return row


def examples(role):
    return [dict(task=c["task"],init=c["init"],condition=name,theta=z,scale=g,lag=k,
                 scene="mock",source="toy",first_success=False,
                 arms={a:a in ("plus","adaptive") for a in ARMS[role]})
            for c in jobs(role) if c["phase"]=="test" for name,z,g,k in GRID[role]]


class TestRound(unittest.TestCase):
    def test_balance(self):
        for r,n in zip(ROLES,(720,360,720,540)):
            records=list(jobs(r))
            formal={(v["task"],v["init"]):v["slot"] for v in records if v["phase"]=="test"}
            self.assertEqual(len(formal)*len(GRID[r]),n)
            self.assertEqual(len(records)-len(formal),4)
            self.assertEqual({v["slot"] for v in jobs(r,True)},set(range(8)))
            for x in records:
                if x["phase"]=="replica":
                    self.assertNotEqual(x["slot"],formal[x["task"],x["init"]])

    def test_phase_and_noise(self):
        for role in ROLES:
            for cond in GRID[role]:
                row=simulate(role,cond)
                self.assertEqual(set(row["arms"]),set(ARMS[role]))
                self.assertEqual(row["first"]["l2"]["theta_deg"],cond[1])
                self.assertAlmostEqual(row["arms"]["plus"]["trace"][0]["applied"],-15.)
                self.assertEqual(stat.identity(row),stat.identity(simulate(role,cond)))

    def test_dynamic_calls(self):
        r=simulate("D",GRID["D"][-1])
        for arm,count in (("own",0),("once",1),("every5",2),("plus",7),("half_fit",0)):
            self.assertEqual(sum(t["e"] is not None for t in r["arms"][arm]["trace"]),count)
        h=np.zeros((5,7))
        h[:,0]=.1
        self.assertTrue(engine.refresh("adaptive",1,rotate(h,40),h,0))
        self.assertFalse(engine.refresh("adaptive",1,rotate(h,20),h,0))
        self.assertTrue(engine.refresh("adaptive",5,h,h,0))

    def test_endpoints(self):
        r=simulate("A",GRID["A"][0],i=36,goal=.00001)
        self.assertEqual(r["arms"],{})
        self.assertTrue(r["first"]["success"])
        r=simulate("D",GRID["D"][3])
        for k in ("fit25","plus","empty","own","sham"):
            self.assertIn(k,r["arms"])
        r["arms"]["plus"]["commands"][0][3]+=1
        with self.assertRaises(ValueError):
            stat.check_row("D",r,GRID["D"][3])

    def test_reference(self):
        e=np.ones((5,7))
        h=rotate(e,-22)
        self.assertAlmostEqual(engine.correction("residual_fit",h,e,42.,0.)[1],-15.)
        self.assertAlmostEqual(engine.correction("residual_fit",h,e,18.,0.)[1],4.)
        self.assertEqual(engine.correction("residual_fit",h,e,0.,0.)[1],0.)
        q=rotate(e,-4)
        self.assertAlmostEqual(engine.correction("sign15",q,e,0.,0.)[1],-15.)
        self.assertAlmostEqual(engine.correction("plus",q,e,0.,0.)[1],-4.)
        out,_=engine.correction("xy_residual",h,e,0.,0.)
        self.assertTrue(np.allclose(out[:,2:],h[:,2:]))
        self.assertTrue(np.all(np.linalg.norm(out[:,:2]-h[:,:2],axis=1) <=
                       2*np.sin(np.deg2rad(7.5))*np.linalg.norm(h[:,:2],axis=1)+1e-10))

    def test_delay(self):
        x=np.arange(7*8,dtype=float).reshape(8,7)
        y=engine.transform(x,0,.7,2)
        np.testing.assert_array_equal(y[:2,:2],0)
        np.testing.assert_allclose(y[2:,:2],x[:-2,:2]*.7)
        np.testing.assert_array_equal(y[:,2:],x[:,2:])
        for z in (-42,42):
            np.testing.assert_allclose(engine.transform(x,z,1,0),[latent.rotate_translation(v,z) for v in x])

    def test_inference(self):
        rows=examples("A")
        result=stat.paired(rows,"plus","own")
        self.assertAlmostEqual(result["p_raw"],2**(-89),places=30)
        self.assertEqual(result["blocks"],90)
        for r in rows:
            r["arms"]["own"]=r["theta"]>0
            r["arms"]["plus"]=r["theta"]<0
        self.assertEqual(stat.paired(rows,"plus","own")["p_raw"],1.)
        with self.assertRaises(ValueError):
            stat.assess("A",rows[:-1])

    def test_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps=[]
            for r in ROLES:
                p=Path(tmp)/r
                p.mkdir()
                rows=examples(r)
                result=stat.assess(r,rows)
                result["replicas"]=4*len(GRID[r])
                (p/"metrics.json").write_text(json.dumps(result))
                (p/"primary.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
                ps.append(p)
            res=stat.combine(ps)
            self.assertEqual(len(res["primary"]),8)
            self.assertEqual(len(res["anchor37"]["mismatches"]),180)
            f=ps[-1]/"primary.jsonl"
            f.write_text(f.read_text().replace('"source": "toy"','"source": "different"',1))
            with self.assertRaisesRegex(ValueError,"overlap mismatch"):
                stat.combine(ps)


if __name__=="__main__":
    unittest.main()

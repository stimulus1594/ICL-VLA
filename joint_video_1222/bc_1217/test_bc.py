"""Run in bc_1217 with NumPy. No real rollout or checkpoint required."""
import unittest, tempfile, hashlib, json
from pathlib import Path
import check_dev
import numpy as np
from dispatch import grid,plan
from bc_batches import repair,choose,examples,check_batch,audit
from bc_slots import inspect,gate,resolve_request,supervision


def mock():
    rows=[]
    for task in (0,1):
        for i in range(8):
            k=f"robot/{task}/ep_{i:02d}"
            rows.append(dict(human_key=f"human/{task}/d{i}",human_sha256="h"+k,
                target_key=k,target_episode=i,target_length=88,split="train" if i<6 else "dev",
                target_source=k,target_source_sha256="s"+k,semantic_group=task,
                suite="libero_goal",task_id=task))
    return rows


class Sample:
    def target(self,key,step,horizon):
        return dict(top=1,wrist=2,state=3,actions=4,step_mask=np.arange(horizon)+step<88)
    def video(self,key):return np.zeros((16,224,224,3),np.uint8)


class TestBC(unittest.TestCase):
    def test_manifest(self):
        for r,n in (("B",120),("C",280)):
            x=grid(r)
            self.assertEqual(sum(len(t["conditions"]) for t in x),n)
            self.assertEqual(set(t["slot"] for t in x),set(range(8)))
            self.assertFalse(any(t["task"] in plan.HELD for t in x))
            self.assertEqual({(v["task"],v["source"],v["init"]) for v in x if v["mode"]!="request"},
                             {(v["task"],v["source"],v["init"]) for v in grid("B")})

    def test_dev_join(self):
        def sha(x):return hashlib.sha256(str(x).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for role in "BC":
                path=Path(tmp)/role
                paths.append(path)
                path.mkdir()
                (path/"meta.json").write_text(json.dumps(dict(role=role,split="dev",contract=plan.fingerprint(),
                                                     model=sha(1),inference_code=sha(2))))
                rows=[]
                for row in grid(role):
                    key=row["init"],row["source"]
                    row.update(support_sha=sha((row["task"],key)),wrong_sha=sha((row.get("wrong_task"),key)),
                               scene_sha=sha(key),first_sha=sha((key,row["task"])),prefix_sha=sha(55),
                               model=sha(1),outcomes={a:False for a in row["conditions"]})
                    rows.append(json.dumps(row))
                f=path/"dev.jsonl"
                f.write_text(chr(10).join(rows))
            self.assertEqual(check_dev.summary(*paths)["matched_dev_auto"],40)
            bad=json.loads(rows[0])
            bad["first_sha"]=sha("different")
            rows[0]=json.dumps(bad)
            f.write_text(chr(10).join(rows))
            self.assertRaisesRegex(ValueError,"AUTO mismatch",check_dev.summary,*paths)

    def test_split(self):
        rows=repair(mock())
        self.assertEqual(audit(rows),dict(train=12,dev=4))
        rows[0]["robot_key"]=rows[-1]["target_key"]
        self.assertRaises(ValueError,audit,rows)
        h=mock();h[0].update(suite="libero_object",task_id=5)
        self.assertRaises(ValueError,repair,h)

    def test_layout(self):
        rows=repair(mock())
        a=choose(rows,0,pairs=4)
        b=examples(Sample(),a)
        check_batch(b)
        self.assertRaises(ValueError,check_batch,[b[i] for i in (0,4,1,5,2,6,3,7)])
        self.assertNotEqual(a,choose(rows,1,pairs=4))

    def test_ghost_verb(self):
        # 775923e: k=2 but the old smoke resolved an inactive fourth slot.
        r=dict(count=[2],spans=[[[0,.35],[.35,1],[1,1],[1,1]]],
               verb_logits=np.eye(8)[[0,0,7,3]][None]*12,
               selected_weight=np.eye(4)[[1]],status_logits=[[7,-7]],request_valid=[True])
        slots=inspect(r)
        self.assertEqual(len(slots),2)
        for value in ("open","grasp",0,3,4):
            self.assertRaises(ValueError,resolve_request,value,slots)
        r["verb_logits"][0,1]=np.eye(8)[2]*10
        self.assertEqual(resolve_request("放入",inspect(r)),1)
        self.assertEqual(gate(r,1)[0],"EXECUTE")
        self.assertEqual(gate(r,3)[0],"INVALID")
        self.assertRaises(ValueError,gate,r,0)
        r["status_logits"]=[[-8,-7]]
        self.assertEqual(gate(r,1)[0],"NOT_READY")

    def test_timelines(self):
        def seq(b):return [dict(frame_start=0,frame_end=b,verb="grasp"),dict(frame_start=b,frame_end=16,verb="in")]
        def at(t,k,checked=True):
            return supervision(seq(3),seq(9),list(range(16)),t,k,[1]*8,verified=checked)
        y,m=at(7,0)
        self.assertEqual(y["segments"][7],1)
        self.assertEqual(y["active"],0)
        self.assertEqual(int(m.sum()),2)
        for t,label in [(4,[0,0]),(10,[1,0]),(16,[0,1])]:
            y,m=at(t,1)
            self.assertEqual(y["status"].tolist(),label)
            self.assertEqual(m.any(),t==10)
        self.assertFalse(at(12,1,False)[1].any())
        self.assertTrue(at(12,-1,False)[1].all())


if __name__=="__main__":unittest.main()

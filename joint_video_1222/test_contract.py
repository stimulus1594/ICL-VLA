"""Exercise handoff integrity and full-size result schemas with synthetic metadata only."""
import json
import tempfile
import unittest
import hashlib
from pathlib import Path

import plan, score, handoff


def digest(*k):
    return hashlib.sha256(str(k).encode()).hexdigest()


class TestContract(unittest.TestCase):
    def test_plan(self):
        for r,n in zip("ABCD",(24,240,240,1500)):
            x=plan.manifest(r)
            self.assertEqual(len(x),n)
            self.assertEqual(len({score.key(y) for y in x}),n)
            self.assertEqual({y["slot"] for y in x},set(range(8)))
        self.assertFalse(set(plan.HELD)&set(plan.SEEN))

    def test_handoff(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            p=root/"A"/"snap"
            p.mkdir(parents=True)
            f=p/"weights"
            f.write_text("frozen")
            doc=handoff.seal(root,"A","candidate","r1","snap")
            self.assertEqual(handoff.verify(root,"candidate-r1.json"),doc)
            self.assertRaises(FileExistsError,handoff.seal,root,"A","candidate","r1","snap")
            self.assertRaises(ValueError,handoff.seal,root,"C","candidate","r2","snap")
            f.write_text("changed")
            self.assertRaises(ValueError,handoff.verify,root,"candidate-r1.json")

    def test_merge(self):
        with tempfile.TemporaryDirectory() as temp:
            folders=[Path(temp)/r for r in "BCD"]
            model=digest("one")
            auto=[]
            for r,d in zip("BCD",folders):
                d.mkdir()
                (d/"meta.json").write_text(json.dumps(dict(role=r,contract=plan.fingerprint(),
                    model=model,no_leakage=True,cold_load=True)))
                records=[]
                for rec in plan.jobs(r):
                    task=rec["task"]
                    i=rec["init"]
                    family=rec["source"],rec["support_rank"]
                    rec.update(support_sha=digest(task,*family),scene_sha=digest(task,i),
                               first_sha=digest(task,i,rec["angle"],*family))
                    if r=="B":
                        rec.update(correct=i%2==0,wrong=False,blank=False,wrong_sha=digest(rec["wrong_task"],*family))
                        auto.append(dict(rec,n=10,correct=8,clock=3))
                    if r=="C":
                        # Use 'requested' for success. 'ordinal' itself is the integer ID.
                        rec.update(requested=True,name=True,wrong_ordinal=False,prefix_sha=digest(task,i,rec["ordinal"]))
                    if r=="D":
                        rec.update(first_success=i%2==0,arms={} if i%2==0 else dict(history=True,reset=False,mismatch=False))
                    records.append(json.dumps(rec))
                (d/"primary.jsonl").write_text("\n".join(records))
            (folders[1]/"auto.jsonl").write_text("\n".join(map(json.dumps,auto)))
            result=score.combine(*folders,model)
            self.assertEqual(result["by_source"]["human"]["auto"]["accuracy"],.8)
            self.assertEqual(result["by_source"]["robot"]["primary"]["request_vs_wrong"]["left_ok"],120)
            self.assertRaises(ValueError,score.combine,*folders,digest("different"))
            f=folders[2]/"primary.jsonl"
            f.write_text("\n".join(f.read_text().splitlines()[1:]))
            self.assertRaises(ValueError,score.combine,*folders,model)


if __name__=="__main__":
    unittest.main()

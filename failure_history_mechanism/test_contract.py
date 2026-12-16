"""Offline checks. Synthetic data never represent measured model results."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

from controls import bands, counter_command, direction_gain, transplant
from plan import ARMS, DONORS, TASKS, TEST, cells, donor_task, fingerprint, source_id
from review import combine, holm, LABELS


def digest(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def arrow(a):
    r = math.radians(a)
    return [[math.cos(r), math.sin(r)]] * 5


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))


def sample(directory):
    roots = [directory/r for r in "ABC"]
    chk = json.loads(Path(__file__).with_name("inputs.json").read_text())["checkpoint_sha256"]
    for r in roots:
        r.mkdir()
        (r/"meta.json").write_text(json.dumps(
            dict(role=r.name,protocol=fingerprint(),checkpoint_sha256=chk)))
    a,b,c = roots
    bank = [dict(task=t,init=i,theta=z,first_success=False,history_sha256=digest((t,i,z)),
                 scene=digest((t,i))) for t in TASKS for i in DONORS for z in (-37,37)]
    write_rows(c/"bank.jsonl",bank)
    ac,bc,cc = [],[],[]
    for t in TASKS:
        for i in TEST:
            x = dict(task=t,init=i,u0=digest((t,i)),query=digest((t,i,'q')),
                     r_minus=digest((t,i,-37)),r_plus=digest((t,i,37)))
            ac.append(dict(x,pred_minus=-37,pred_plus=37))
            bc.append(dict(x,empty=arrow(0),R_minus=arrow(37),R_plus=arrow(-37),
                           U_minus=arrow(0),U_plus=arrow(0)))
            for z in (-37,37):
                src = {}
                for prefix,donor in (("within",t),("cross",donor_task(t)),("late",donor_task(t))):
                    for side,deg in (("same",z),("flip",-z)):
                        src[prefix+"_"+side] = digest((donor,source_id(i,DONORS[:4]),deg))
                ok = i==35 and z==37
                arms = {} if ok else {k:k=="cross_same" for k in ARMS}
                cc.append(dict(task=t,init=i,theta=z,scene=digest((t,i)),first_success=ok,
                               arms=arms,sources={} if ok else src))
    for d,rows in zip(roots,(ac,bc,cc)):
        write_rows(d/"primary.jsonl",rows)
    return roots,ac,bc,cc,bank


class ProtocolTest(unittest.TestCase):
    def test_counts(self):
        for role,total,n in (("A",300,2340),("B",90,540),("C",300,600)):
            formal = [x for x in cells(role) if not x['replica']]
            replicas = [x for x in cells(role) if x['replica']]
            self.assertEqual(len(replicas),4)
            self.assertEqual(len({(x["task"],x["init"]) for x in formal}),total)
            self.assertEqual(sum(len(x["angles"]) for x in formal),n)
            self.assertEqual(set(x['slot'] for x in formal), set(range(8)))
            for r in replicas:
                match = next(x for x in formal if (x['task'],x['init'])==(r['task'],r['init']))
                self.assertNotEqual(r['slot'],match['slot'])
                self.assertEqual(r['seeds'],match['seeds'])
        test = lambda r: [(a['task'],a['init'],a['seeds']) for a in cells(r) if a['phase']=='test']
        self.assertEqual(test('A'),test('B'))

    def test_commands(self):
        x = np.random.default_rng(7).normal(size=(25,7))
        for z in (15,-37,45):
            y = counter_command(x,z)
            self.assertTrue(np.array_equal(x[:,2:],y[:,2:]))
            np.testing.assert_allclose(counter_command(y,-z),x,atol=1e-12)
        self.assertAlmostEqual(direction_gain(arrow(0),arrow(37),arrow(-37))[0],1.)
        self.assertAlmostEqual(direction_gain(arrow(0),arrow(-37),arrow(37))[0],-1.)
        self.assertEqual(direction_gain(np.zeros((5,2)),arrow(37),arrow(0)),(0.,True))

    def test_patch(self):
        a = np.zeros((18,1,128,1,3))
        b = np.ones_like(a)
        mask = np.ones((1,128),dtype=bool)
        src, donor = ((a,a),mask), ((b,b),mask)
        self.assertEqual(bands(18),((0,6),(6,12),(12,18)))
        out = transplant(src,donor,6,12)
        for part in out[0]:
            self.assertTrue(part[6:12].all())
            self.assertFalse(part[:6].any() or part[12:].any())
        self.assertFalse(a.any())
        with self.assertRaises(ValueError):
            transplant(src,((b,b),~mask),0,1)

    def test_holm(self):
        np.testing.assert_allclose(holm([.02,1,.005,.03,.4]),[.08,1,.025,.09,.8])

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            roots,_,_,_,_=sample(Path(d))
            result = combine(roots)
            self.assertTrue(result["complete_family"])
            roles = result["roles"]
            self.assertEqual(roles['A']['sign_accuracy'],1.)
            self.assertAlmostEqual(roles['B']['effects'][LABELS[1]]['estimate'],1.)
            self.assertEqual(roles['B']['effects'][LABELS[2]]['holm5'],1.)
            self.assertEqual(roles['C']['first_failures'],174)
            self.assertEqual(roles['C']['effects'][LABELS[3]]['estimate'],100.)
            self.assertFalse(combine(roots[:1])['complete_family'])

    def test_bad_data(self):
        with tempfile.TemporaryDirectory() as d:
            roots,a,b,c,bank = sample(Path(d))
            c[0]['sources']['cross_flip']='a'*64
            write_rows(roots[2]/"primary.jsonl",c)
            with self.assertRaisesRegex(ValueError,"wrong donor"):
                combine(roots[2:])
            b[0]['query']='0'*64
            write_rows(roots[1]/"primary.jsonl",b)
            with self.assertRaisesRegex(ValueError,"source or query mismatch"):
                combine(roots[:2])
            for invalid in (a[:-1],a+[a[0]]):
                write_rows(roots[0]/"primary.jsonl",invalid)
                with self.assertRaises(ValueError):
                    combine(roots[:1])

    def test_missing_pool(self):
        with tempfile.TemporaryDirectory() as d:
            roots,_,_,rows,bank=sample(Path(d))
            for row in bank:
                row['first_success']=True
            for row in rows:
                row['arms']={k:v for k,v in row['arms'].items() if k in ('own','empty','fit25')}
                row['sources']={}
            write_rows(roots[2]/"primary.jsonl",rows)
            write_rows(roots[2]/"bank.jsonl",bank)
            res=combine(roots[2:])['roles']['C']
            self.assertEqual(res['missing']['cross'],174)
            self.assertEqual(res['arms']['cross_same'],[0,0])
            self.assertFalse(res['effects'][LABELS[3]]['estimable'])


if __name__ == "__main__":
    unittest.main()

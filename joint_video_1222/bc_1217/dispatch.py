"""CPU preparation for the two engineering jobs. Never starts a GPU workload."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import handoff
import plan

# Only training tasks are eligible for today's diagnostic. All supports are dev-only.
SWAP={"spatial04":"spatial06","spatial06":"spatial04","object04":"object09","object09":"object04"}
def tasks(role):
    if role not in ("B","C"):
        raise ValueError(role)
    for source in plan.SOURCES:
        for task in SWAP:
            for init in range(30,35):
                common=dict(source=source,task=task,init=init,dev_rank=init-30,
                            reset_seed=plan.seed(task,init,4),first_seed=plan.seed(task,init,3))
                if role=="B":
                    yield dict(common,mode="video",wrong_task=SWAP[task],conditions=["correct","wrong","blank"])
                else:
                    yield dict(common,mode="auto",conditions=["auto"])
                    for k in (1,2):
                        yield dict(common,mode="request",ordinal=k,conditions=["requested","name","wrong_ordinal"])


def grid(role):
    return [dict(d,slot=i%8,role=role,split="dev") for i,d in enumerate(tasks(role))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=("B","C"))
    p.add_argument("--jsonl",action="store_true")
    p.add_argument("--verify",metavar="MARKER.json",help="read and hash a manifest with the current parent contract")
    a=p.parse_args()
    if a.verify:
        doc=handoff.verify(Path(os.environ["J22_ROOT"]).resolve(),a.verify)
        print(json.dumps({k:doc[k] for k in ("kind","owner","relative","tree_sha256","contract")}))
        return
    rows=grid(a.role)
    if a.jsonl:
        for d in rows:print(json.dumps(d,sort_keys=True))
    else:
        c=Counter()
        for x in rows:c[x["slot"]]+=len(x["conditions"])
        print("contract",plan.fingerprint())
        print("DEV only",a.role,"groups",len(rows),"planned runs",sum(c.values()),"by slot",*[c[i] for i in range(8)])


if __name__=="__main__":main()

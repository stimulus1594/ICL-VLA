"""Pure-stdlib planning and input separation, no GPU or network access."""
from pathlib import Path
import argparse, hashlib, json

HOME=Path(__file__).resolve().parent
BASE="22fd0e47155c2fc3e92c4c78ae7ddf116d4c9e9d"
HELD=("spatial03","spatial08","object07","object05")
SEEN=("goal07","goal08","object04","object09","spatial04","spatial06")
SOURCES=("human","robot")
WRONG=dict(zip(HELD,(HELD[1],HELD[0],HELD[3],HELD[2])))
WEIGHTS="video_icl/outputs/checkpoints/vid_a_robot/s42/19999/params"
OWNERS={"base":"A","pairs":"B","labels":"C","retries":"D","interface":"A",
        "candidate":"A","video":"B","index":"C","history":"D","release":"A"}
KEYS=("GOAL.md","INTERFACE.md","A/GOAL.md","B/GOAL.md","C/GOAL.md","D/GOAL.md",
      "joint_core.py","policy_bridge.py","runtime.py","plan.py","score.py","handoff.py",
      "test_joint.py","test_bridge.py","test_nnx.py","test_contract.py")
def require(test,msg):
    if not test: raise ValueError(msg)


def fingerprint():
    h=hashlib.sha256(BASE.encode())
    for file in KEYS:
        h.update(file.encode()+b"\0"+(HOME/file).read_bytes())
    return h.hexdigest()


def seed(task,init,attempt):
    suite={"goal":3,"object":2,"spatial":1}[task[:-2]]
    return 10_000_000*suite+100_000*int(task[-2:])+100*init+attempt


def scene(t,i,src,z=0):
    # Support *rank*, not a target ID. B maps it to an independent RGB asset once.
    return dict(task=t,init=i,source=src,angle=z,support_rank=i%2,
                reset_seed=seed(t,i,4),first_seed=seed(t,i,3),retry_seed=seed(t,i,2))


def jobs(role):
    if role=="B":
        for src in SOURCES:
            for t in HELD:
                for i in range(20,50):
                    yield dict(scene(t,i,src),wrong_task=WRONG[t],conditions=["correct","wrong","blank"])
    elif role=="C":
        for src in SOURCES:
            for t in HELD:
                for i in range(35,50):
                    for k in (1,2):
                        yield dict(scene(t,i,src),ordinal=k,conditions=["requested","name","wrong_ordinal"])
    elif role=="D":
        for src in SOURCES:
            for t in (*HELD,*SEEN):
                for i in range(35,50):
                    for z in (0,-18,18,-42,42):
                        yield dict(scene(t,i,src,z),retries=["history","reset","mismatch"])
    elif role=="A":
        # Train-only engineering cells for one-checkpoint cold start and shape checks.
        for src in SOURCES:
            for t in SEEN:
                for i in (30,31):
                    yield scene(t,i,src)
    else:
        raise ValueError("role A, B, C or D")


def manifest(role):
    return [dict(row,slot=j%8) for j,row in enumerate(jobs(role))]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=(*"ABCD","all"))
    cli.add_argument("--jsonl",action="store_true")
    ns=cli.parse_args()
    for role in ("ABCD" if ns.role=="all" else ns.role):
        rows=manifest(role)
        if ns.jsonl:
            for x in rows: print(json.dumps(dict(x,role=role),sort_keys=True))
        else:
            print(role, "cells",len(rows),"per slot",*[sum(x["slot"]==j for x in rows) for j in range(8)])
    if not ns.jsonl: print("contract",fingerprint())


if __name__=="__main__": main()

"""Round 6 fixed design. No model import or network access."""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "failure_history_mechanism"
PREV = HERE.parent / "failure_history_45"
sys.path[:0] = [str(PARENT / "D"), str(PARENT), str(PREV)]
from gain import CHECKPOINT, turn, rotate, plan, require, digest, version as previous_version
from summary import TASKS as BASE_TASKS, save_json, save_text, save_csv

BASE = "f16c373e420ebc1f81d01df22ba7662ce47576b9"
OLD = "1cf962c22e7b4caabda338a6488f86274e911c4ab501e9538c87c32bbcabcbe9"
HELD = ("spatial03", "spatial08", "object07", "object05")
TRANSFER = ("spatial00", "spatial02", "object00", "object02")
TASKS = dict(BASE_TASKS)
TASKS.update({t: ("libero_"+t[:-2],int(t[-2:])) for t in HELD+TRANSFER})
ROLES = ("A","B","C","D")
CORE = ("empty","own","plus","fit25")
ARMS = {"A": CORE+("sign15","xy_residual"), "B": CORE+("sham",),
        "C": CORE+("xy_residual",), "D": CORE+("once","every5","adaptive","half_fit","residual_fit","sham")}
# A tuple is (name, signed rotation in degrees, XY multiplier, lag in executed steps).
def rotations(*degrees):
    return [(f"rot{z:+d}",z,1.0,0) for d in degrees for z in (-d,d)]

GRID = {
    "A": rotations(18,28,42,52),
    "B": [("clean",0,1.,0)]+rotations(42),
    "C": [("gain070",0,.7,0),("gain130",0,1.3,0),("lag2",0,1.,2),("lag4",0,1.,4)]
         +[(f"{name}{z:+d}",z,k,d) for name,k,d in (("gain070",.7,0),("lag2",1.,2)) for z in (-42,42)],
    "D": rotations(18,37,42)
}
# Eight primary effects. B's two task sets and C's pure and mixed settings stay separate.
PRIMARY = {
    "A": (("outer","plus","own"),("outer","plus","sign15")),
    "B": (("held","plus","own"),("transfer","plus","own")),
    "C": (("mixed","plus","own"),("pure","plus","own")),
    "D": (("new","adaptive","plus"),("new","adaptive","own"))
}

def stratum(role,t,z):
    if role=="A":
        return "outer" if abs(z) in (42,52) else "inner"
    if role=="B":
        return "clean" if z==0 else ("held" if t in HELD else "transfer")
    if role=="C":
        return "mixed" if z else "pure"
    require(role=="D","unknown role")
    return "anchor" if abs(z)==37 else "new"


def version():
    require(previous_version()==OLD, "wrong previous code. Use released sibling folders")
    h=hashlib.sha256(OLD.encode())
    for name in ("protocol.py","engine.py","run.py","run.sh","statistics6.py","test_round.py",
                 "GOAL.md","A/GOAL.md","B/GOAL.md","C/GOAL.md","D/GOAL.md","anchor37.jsonl"):
        h.update(name.encode()+b"\0"+(HERE/name).read_bytes())
    return h.hexdigest()


def jobs(role,pilot=False):
    require(role in ROLES,"choose A, B, C or D")
    tasks=HELD+TRANSFER if role=="B" else tuple(BASE_TASKS)
    if pilot:
        for j in range(8):
            yield dict(role=role,task=tasks[j%len(tasks)],init=30+j//len(tasks),slot=j,phase="pilot")
        return
    for j,t in enumerate(tasks):
        for i in range(35,50):
            slot=(j*15+i-35)%8
            a=dict(role=role,task=t,init=i,slot=slot,phase="test")
            yield a
            if t in (tasks[0],tasks[4]) and i in (35,36):
                yield dict(a,slot=(slot+4)%8,phase="replica")


def conditions(cell):
    grid=GRID[cell["role"]]
    if cell["phase"]!="pilot":
        return grid
    # Include every implementation in the pilot. The grid and scene IDs remain disjoint.
    if cell["role"]=="C":
        return grid
    if cell["role"]=="B":
        return grid
    return rotations(42)


def verify_split(path):
    s=json.loads(Path(path).read_text())
    held={(item["suite"],item["suite_task_id"]) for item in s["held_out"].values()}
    require(held=={TASKS[t] for t in HELD},"held-out task IDs do not match splits.json")
    mapping=json.loads((Path(path).parent/"libero4/suite_map.json").read_text())
    indices={(r["suite"],r["suite_task_id"]):r["task_index"] for r in mapping}
    train=set(s["text_train_task_indices"])
    for t in HELD+TRANSFER:
        require((indices[TASKS[t]] in train)==(t in TRANSFER),"wrong training split "+t)

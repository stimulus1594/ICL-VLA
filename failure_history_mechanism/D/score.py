"""Verify raw D trajectories and score predeclared paired comparisons."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from gain import (ARMS, TWO, THETA, CHECKPOINT, addition, jobs, order, plan,
                  require, rotate, turn, version)
from review import effect, holm
from summary import save_json, save_text, save_csv


def check_attempts(row):
    first = row["first"]
    seed = plan.seeds(row["task"],row["init"])
    require(row["seeds"]==seed and first["policy_seed"]==seed["collect"],"collection seed")
    require(first["l2"]["theta_deg"]==row["theta"] and not first["l2"]["compensate"],"angle")
    require(type(first["success"]) is bool,"invalid first outcome")
    arms = row["arms"]
    if first["success"]:
        require(arms=={}, "second attempt after success")
        return
    require(set(arms)==set(ARMS) and row["order"]==order(seed["query"]), "unpaired arms")
    for name,r in arms.items():
        n = len(r["eef_path"])-1
        require(n==r["executed"]==len(r["commands"]) and n>0, "command length")
        require(type(r["success"]) is bool and r["ended_by"] in ("success","max_steps")
                and r["success"]==(r["ended_by"]=="success"), "not a complete retry")
        require(r["policy_seed"]==seed["query"] and r["l2"]["theta_deg"]==row["theta"]
                and not r["l2"]["compensate"], "seed or angle drift")
        for x in ("scene","np_rng_before_reset"):
            require(r[x]==first[x], "reset drift: "+x)
        require(r["eef_path"][0]==first["eef_path"][0],"pose drift")
        require(len(r["trace"])==r["num_inferences"]==(n+4)//5, "replanning")
        require(r["model_calls"]==len(r["trace"])*(2 if name in TWO else 1),"pass count")
        require(r["trace"][0]["query"]==arms["own"]["trace"][0]["query"],"start query")
        for j,c in enumerate(r["trace"]):
            k = 5*j
            require(c["step"]==k,"trace index")
            if name in TWO:
                d,low = turn(c["e"],c["h"])
                require(d==c["delta"] and low==c["low"] and c["applied"]==addition(name,k,d),
                        "invalid gain trace")
                if j==0:
                    for key,anchor in [("e","empty"),("h","own")]:
                        ref = np.array(arms[anchor]["commands"])[:5,:2]
                        require(np.array_equal(ref,np.array(c[key])[:len(ref)]),"anchor mismatch")
                target = rotate(np.array(c["h"]),c["applied"])
                xy = np.array(r["commands"][k:k+5])[:,:2]
                require(np.allclose(target[:len(xy)],xy,rtol=0,atol=1e-10),"wrong output heading")
            else:
                require(c["applied"]==(-row["fit"] if name=="fit25" else 0.),"control gain")
    for key in ("success","commands","eef_path","prefix_states"):
        require(arms["own"][key]==arms["sham"][key],"two-call sham drift: "+key)
    require([c["query"] for c in arms["own"]["trace"]]==[c["query"] for c in arms["sham"]["trace"]],
            "two-call observation drift")
    for a,b in (("own","late"),("plus","early")):
        x,y=arms[a],arms[b]
        require(x["commands"][:25]==y["commands"][:25] and x["prefix_states"]==y["prefix_states"]
                and x["eef_path"][:26]==y["eef_path"][:26] and
                [t["query"] for t in x["trace"][:6]]==[t["query"] for t in y["trace"][:6]],
                "switch prefix mismatch")
        if min(x["executed"],y["executed"])<=25:
            require((x["executed"],x["success"])==(y["executed"],y["success"]),"early termination")


def path(out, cell):
    return out/cell["phase"]/(cell["task"]+"_"+str(cell["init"])+".json")


def load_cell(out, cell, tag):
    d=json.loads(path(out,cell).read_text())
    require(d["cell"]==cell and d["protocol"]==tag and d["checkpoint"]==CHECKPOINT,
            "wrong cell, program or checkpoint")
    require([r["theta"] for r in d["rows"]]==list(THETA),"signs")
    for row in d["rows"]:
        require(row["task"]==cell["task"] and row["init"]==cell["init"],"wrong sample")
        check_attempts(row)
    x,y = d["rows"]
    require(x["first"]["scene"]==y["first"]["scene"], "initialization differs by sign")
    return d


def stable(row):
    def strip(d):
        return {k:v for k,v in d.items() if k!="seconds"}
    return (row["source"],strip(row["first"]),{k:strip(v) for k,v in row["arms"].items()})


def compare(rows,arm):
    blocks={(t,i):[0,0] for t in plan.TASKS for i in plan.TEST}
    wins=losses=0
    for r in rows:
        if not r["arms"]:
            continue
        delta=int(r["arms"][arm]["success"])-int(r["arms"]["own"]["success"])
        wins+=int(delta>0)
        losses+=int(delta<0)
        b=blocks[r["task"],r["init"]]
        b[0]+=100*delta
        b[1]+=1
    return dict(effect(blocks),only_intervention=wins,only_own=losses)


def summarize(rows):
    require(len(rows)==180 and len({(r["task"],r["init"],r["theta"]) for r in rows})==180,
            "need 180 unique targets")
    failures=[r for r in rows if r["arms"]]
    primary={arm:compare(rows,arm) for arm in ("plus","minus")}
    for item,p in zip(primary.values(),holm([v["p_raw"] for v in primary.values()])):
        item["holm2"]=p
    by=[]
    for group in ("all",*plan.TASKS,"-37","+37"):
        sub=[r for r in rows if group in ("all",r["task"],f'{r["theta"]:+d}')]
        f=[r for r in sub if r["arms"]]
        by.append(dict(group=group,n=len(sub),first_fail=len(f),
                       **{k:sum(r["arms"][k]["success"] for r in f) for k in ARMS}))
    return dict(primary=primary,counts=by,first_fail=len(failures),
                executions=180+len(ARMS)*len(failures),protocol=version())


def score(out):
    tag=version()
    main={}
    replicates=[]
    for cell in jobs():
        d=load_cell(out,cell,tag)
        for r in d["rows"]:
            key=(r["task"],r["init"],r["theta"])
            if cell["phase"]=="replica":
                ref,device=main[key]
                require(device!=d["cuda"] and stable(r)==stable(ref),"replica drift "+str(key))
                replicates.append(key)
            else:
                require(key not in main,"duplicate")
                main[key]=(r,d["cuda"])
    require(len(replicates)==8,"missing replicas")
    rows=[r for r,_ in main.values()]
    report=summarize(rows)
    report["replicas"]=replicates
    result=out/"report"
    result.mkdir(exist_ok=True)
    save_json(result/"metrics.json", report)
    save_csv(result/"counts.csv",report["counts"])
    records=[]
    for r in rows:
        arms=r["arms"]
        s=arms["sham"]["trace"] if arms else []
        records.append(dict(task=r["task"],init=r["init"],theta=r["theta"],scene=r["first"]["scene"],
                     first_success=r["first"]["success"],source=r["source"],fit=r.get("fit"),
                     fallback=r.get("fallback"),first_delta=s[0]["delta"] if s else None,
                     first_guard=s[0]["low"] if s else None,
                     arms={k:v["success"] for k,v in arms.items()}))
    save_text(result/"primary.jsonl","".join(json.dumps(r,allow_nan=False)+"\n" for r in records))
    print(json.dumps(report,indent=2,allow_nan=False))

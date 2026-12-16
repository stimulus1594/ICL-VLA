"""Paired validation and inference. Pilot and replicated scenes never enter estimates."""
from __future__ import annotations
from collections import Counter,defaultdict
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

from protocol import (ARMS,CHECKPOINT,GRID,HERE,PRIMARY,ROLES,conditions,jobs,
                      plan,require,save_json,save_text,stratum,version)
from engine import refresh,correction,transform,estimate_deg
from review import holm
from summary import save_csv


def fileof(out,job):
    return out/job["phase"]/f'{job["task"]}_{job["init"]}.json'


def check_row(role,r,cond):
    name,z,scale,lag=cond
    require((r["condition"],r["theta"],r["scale"],r["lag"])==tuple(cond),"condition")
    first=r["first"]
    keys=plan.seeds(r["task"],r["init"])
    require(keys==r["seeds"] and first["policy_seed"]==keys["collect"],"seed")
    arms=r["arms"]
    require(set(arms)==(set() if first["success"] else set(ARMS[role])),"missing/unexpected arm")
    for a in [first,*arms.values()]:
        n=len(a["commands"])
        require(n==a["executed"]==len(a["eef_path"])-1 and n>0,"execution length")
        require(a["scene"]==first["scene"] and a["np_rng_before_reset"]==first["np_rng_before_reset"]
                and a["eef_path"][0]==first["eef_path"][0],"reset drift")
        require(a["l2"]["theta_deg"]==z and not a["l2"]["compensate"],"wrong environment")
        require(type(a["success"]) is bool and a["ended_by"] in ("success","max_steps")
                and a["success"]==(a["ended_by"]=="success"),"invalid termination")
        if scale!=1. or lag:
            require(np.allclose(a["control"],transform(a["commands"],z,scale,lag),atol=1e-10,rtol=0),
                    "gain/lag drift")
    if first["success"]:
        return
    fit,bad=estimate_deg(first["commands"][:25],r["fit_states"]) if first["executed"]>=25 else (0.,True)
    require(abs(fit-r["fit"])<1e-8 and bad==r["fallback"],"bad calibration reference")
    for arm,a in arms.items():
        tr=a["trace"]
        require(a["policy_seed"]==keys["query"] and len(tr)==(a["executed"]+4)//5==a["num_inferences"],"retry")
        require(tr[0]["query"]==arms["own"]["trace"][0]["query"],"first input")
        last,last_j,held=None,-1,0.
        for j,t in enumerate(tr):
            h=np.array(t["raw"])
            e=None if t["e"] is None else np.array(t["e"])
            require(h.shape==(5,7) and (e is None or e.shape==(5,7)), "shape")
            require(refresh(arm,j,h,last,last_j)==(e is not None),"refresh schedule")
            require(0<=t["sec"]<float("inf") and (not j or tr[j-1]["after"]==t["before"]),"time or RNG")
            if j<len(arms["own"]["trace"]):
                base=arms["own"]["trace"][j]
                require((base["before"],base["after"])==(t["before"],t["after"]),"noise drift")
            if j==0:
                ref="empty" if arm in ("empty","fit25") else "own"
                require(np.array_equal(h,arms[ref]["trace"][0]["raw"]),"first block changed")
                if e is not None:
                    require(np.array_equal(e,arms["empty"]["trace"][0]["raw"]),"empty anchor")
            u,d=correction(arm,h,e,fit,held)
            if e is not None:
                last,last_j,held=h,j,d
            require((d is None and t["applied"] is None) or
                    (d is not None and abs(t["applied"]-d)<1e-8),"angle")
            actual=np.asarray(a["commands"][j*5:j*5+5])
            require(np.allclose(actual,u[:len(actual)],atol=1e-9,rtol=0)
                    and np.array_equal(actual[:,2:],h[:len(actual),2:]),"wrong 7D command")
    if "sham" in arms:
        for k in ("commands","eef_path","success"):
            require(arms["sham"][k]==arms["own"][k],"sham mismatch")
    if role=="D":
        for arm in ("once","every5","adaptive"):
            require(arms[arm]["commands"][:5]==arms["plus"]["commands"][:5],"first refresh drift")


def load_cell(out,cell,tag):
    data=json.loads(fileof(out,cell).read_text())
    require(data["cell"]==cell and data["protocol"]==tag and data["checkpoint"]==CHECKPOINT,"identity")
    rows=data["rows"]
    require(len(rows)==len(conditions(cell)) and len({r["first"]["scene"] for r in rows})==1,"reset/coverage")
    for cond,r in zip(conditions(cell),rows):
        require(r["task"]==cell["task"] and r["init"]==cell["init"],"cell")
        check_row(cell["role"],r,cond)
    return data


def compact(r):
    arms=r["arms"]
    sums={}
    for a,v in arms.items():
        tm=[u["sec"]*1000 for u in v["trace"]]
        sums[a]=dict(plans=len(tm),calls=len(tm)+sum(u["e"] is not None for u in v["trace"]),
                     total_ms=sum(tm),warm_ms=sum(tm[1:]),warm_n=len(tm)-1)
    output={k:r[k] for k in ("task","init","condition","theta","scale","lag","source")}
    return dict(output,scene=r["first"]["scene"],first_success=r["first"]["success"],
                arms={a:v["success"] for a,v in arms.items()},timing=sums)


def identity(r):
    def exclude(x):
        if isinstance(x,dict):
            return {k:exclude(v) for k,v in x.items() if k not in ("sec","seconds")}
        if isinstance(x,list):
            return [exclude(v) for v in x]
        return x
    return hashlib.sha256(json.dumps(exclude(r),sort_keys=True,allow_nan=False).encode()).hexdigest()


def paired(rows,left,right):
    groups=defaultdict(dict)
    win=loss=0
    for row in rows:
        pair=groups[row["task"]].setdefault(row["init"],[0,0])
        if not row["first_success"]:
            diff=int(row["arms"][left])-int(row["arms"][right])
            win+=int(diff>0)
            loss+=int(diff<0)
            pair[0]+=diff
            pair[1]+=1
    matrix=np.asarray([[g[k] for k in sorted(g)] for _,g in sorted(groups.items())],float)
    x,n=matrix[:,:,0],matrix[:,:,1]
    cnt=int(n.sum())
    result=dict(left=left,right=right,only_left=win,only_right=loss,n=cnt,blocks=int(n.size))
    if cnt==0:
        return dict(result,estimate_pp=None,ci95=None,p_raw=1.,estimable=False)
    rng=np.random.default_rng(61642)
    ix=rng.integers(0,n.shape[1],size=(5000,*n.shape))
    y,d=(v[np.arange(n.shape[0])[None,:,None],ix].sum(axis=(1,2)) for v in (x,n))
    valid=d>0
    ci=np.percentile(100*y[valid]/d[valid],[2.5,97.5]).tolist() if valid.any() else None
    nz=x[x!=0].astype(int)
    # Exact distribution for the absolute paired sum under independent scene sign flips.
    ways={0:1}
    for v in nz:
        nxt=defaultdict(int)
        for a,b in ways.items():
            nxt[a+int(v)]+=b
            nxt[a-int(v)]+=b
        ways=nxt
    hits=sum(count for total,count in ways.items() if abs(total)>=abs(win-loss))
    return dict(result,estimate_pp=100*(win-loss)/cnt,ci95=ci,boot_valid=int(valid.sum()),
                nonzero_blocks=len(nz),p_raw=hits/(2**len(nz)),estimable=True)


def select(role,rows,group):
    return [r for r in rows if stratum(role,r["task"],r["theta"])==group]


def assess(role,rows):
    expected={(j["task"],j["init"],name) for j in jobs(role) if j["phase"]=="test"
              for name,_,_,_ in GRID[role]}
    actual={(r["task"],r["init"],r["condition"]) for r in rows}
    require(len(rows)==len(expected) and expected==actual,"missing, repeated or foreign samples")
    config={c[0]:c[1:] for c in GRID[role]}
    scenes=defaultdict(set)
    for r in rows:
        require((r["theta"],r["scale"],r["lag"])==config[r["condition"]],"wrong condition")
        scenes[r["task"],r["init"]].add(r["scene"])
        require(type(r["first_success"]) is bool and all(type(v)is bool for v in r["arms"].values()),"bool")
        require(set(r["arms"])==(set() if r["first_success"] else set(ARMS[role])),"branches")
    require(all(len(v)==1 for v in scenes.values()),"scene mismatch")
    tests=[]
    for group,a,b in PRIMARY[role]:
        sub=select(role,rows,group)
        tests.append(dict(group=group,**paired(sub,a,b)))
    counts={}
    for group in sorted({stratum(role,r["task"],r["theta"]) for r in rows}):
        sub=select(role,rows,group)
        fail=[r for r in sub if r["arms"]]
        counts[group]=dict(total=len(sub),first_fail=len(fail),success={
            a:sum(r["arms"][a] for r in fail) for a in ARMS[role]})
    return dict(role=role,protocol=version(),checkpoint=CHECKPOINT,primary=tests,counts=counts)


def anchors(rows):
    old={(r["task"],r["init"],r["theta"]):r for r in
         map(json.loads,(HERE/"anchor37.jsonl").read_text().splitlines())}
    bad=[]
    for x in rows:
        key=(x["task"],x["init"],x["theta"])
        y=old[key]
        if not (all(y[k]==x[k] for k in ("scene","source","first_success"))
                and all(x["arms"].get(a)==v for a,v in y["arms"].items())):
            bad.append(key)
    return dict(n=len(rows),mismatches=bad)


def describe(rows,role):
    for label in sorted({r["condition"] for r in rows}):
        subset=[r for r in rows if r["condition"]==label]
        for task in ["all"]+sorted({r["task"] for r in subset}):
            targets=[r for r in subset if task=="all" or r["task"]==task]
            failures=[r for r in targets if r["arms"]]
            n=len(failures)
            for a in ARMS[role]:
                win=sum(r["arms"][a] and not r["arms"]["own"] for r in failures)
                loss=sum(r["arms"]["own"] and not r["arms"][a] for r in failures)
                count=sum(r["arms"][a] for r in failures)
                costs=Counter()
                for r in failures:
                    costs.update(r["timing"][a])
                yield dict(condition=label,task=task,arm=a,targets=len(targets),first_fail=n,
                           success=count,retry_rate=count/n if n else None,
                           cumulative_rate=(len(targets)-n+count)/len(targets),rescued=win,lost=loss,
                           gain_pp=100*(win-loss)/n if n else None,
                           calls_per_plan=costs["calls"]/costs["plans"] if n else None,
                           warm_plan_ms=costs["warm_ms"]/costs["warm_n"] if costs["warm_n"] else None,
                           total_plan_ms_per_retry=costs["total_ms"]/n if n else None)


def score(out,role):
    tag=version()
    report=out/"report"
    report.mkdir(exist_ok=True)
    rows=[]
    checks={}
    copies=0
    for cell in jobs(role):
        data=load_cell(out,cell,tag)
        for r in data["rows"]:
            k=r["task"],r["init"],r["condition"]
            ref=identity(r)
            if cell["phase"]=="replica":
                prior,gpu=checks[k]
                require(prior==ref and gpu!=data["cuda"],"replica drift "+str(k))
                copies+=1
            else:
                checks[k]=(ref,data["cuda"])
                rows.append(compact(r))
    metrics=assess(role,rows)
    metrics["replicas"]=copies
    if role=="D":
        metrics["anchor37"]=anchors(select(role,rows,"anchor"))
    save_text(report/"primary.jsonl","".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    save_csv(report/"by_condition.csv",list(describe(rows,role)))
    save_json(report/"metrics.json",metrics)
    print(json.dumps(metrics,indent=2,allow_nan=False))


def combine(roots):
    by_role={}
    for root in roots:
        d=json.loads((root/"metrics.json").read_text())
        role=d["role"]
        require(role in ROLES and role not in by_role,"duplicate or invalid role")
        rows=[json.loads(line) for line in (root/"primary.jsonl").read_text().splitlines()]
        new=assess(role,rows)
        require(d["checkpoint"]==CHECKPOINT and d["protocol"]==version(),"identity")
        require(d["counts"]==new["counts"] and d["replicas"]==4*len(GRID[role]),"counts/checks")
        by_role[role]=(new,rows)
    require(set(by_role)==set(ROLES),"all roles required")
    def shared(role):
        return {(r["task"],r["init"],r["theta"]):(r["scene"],r["source"],r["first_success"],
            {k:r["arms"].get(k) for k in ("empty","own","fit25","plus")})
            for r in by_role[role][1] if abs(r["theta"]) in (18,42)}
    a,d=shared("A"),shared("D")
    require(len(a)==360 and a==d,"A/D 18/42 overlap mismatch; diagnose before pooling")
    results=[dict(role=k,**t) for k in ROLES for t in by_role[k][0]["primary"]]
    for t,v in zip(results,holm([t["p_raw"] for t in results])):
        t["holm8"]=v
    return dict(protocol=version(),checkpoint=CHECKPOINT,shared_AD=len(a),primary=results,
                anchor37=anchors(select("D",by_role["D"][1],"anchor")))


if __name__=="__main__":
    print(json.dumps(combine([Path(p) for p in sys.argv[1:]]),indent=2,allow_nan=False))

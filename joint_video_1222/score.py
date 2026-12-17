"""Combine three independent evaluations of one release. No GPU required."""
from pathlib import Path
import collections
import json
import random
import sys
from plan import HELD,SEEN,SOURCES,jobs,require,fingerprint


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def valid_sha(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def key(r):
    return r["source"],r["task"],r["init"],r["angle"],r.get("ordinal",0)


def boolean(x):
    require(type(x) is bool,"outcome must be JSON boolean")
    return int(x)


def interval(rs,a,b):
    # A scene is one block, including every ordinal/direction in it.
    # For retry rates retain zero-failure blocks with [0,0] contribution.
    grouped=collections.defaultdict(dict)
    for r in rs:
        v=grouped[r["task"]].setdefault(r["init"],[0,0])
        if a in r and b in r:
            v[0]+=int(r[a])-int(r[b])
            v[1]+=1
    groups=[[g[k] for k in sorted(g)] for _,g in sorted(grouped.items())]
    rng=random.Random(1222)
    values=[]
    for _ in range(5000):
        gain=n=0
        for group in groups:
            for x,y in rng.choices(group,k=len(group)):
                gain+=x
                n+=y
        if n:values.append(100*gain/n)
    values.sort()
    return ([values[round((len(values)-1)*f)] for f in (.025,.975)] if values else None,len(values))


def paired(rs,a,b,blocks=None):
    diff=collections.Counter()
    x=y=win=loss=0
    for row in rs:
        i,k=boolean(row[a]),boolean(row[b])
        x+=i;y+=k;win+=int(i>k);loss+=int(k>i)
        diff[row["task"],row["init"]]+=i-k
    ways={0:1}
    for v in diff.values():
        if not v: continue
        updated=collections.Counter()
        for k,n in ways.items():
            updated[k+v]+=n
            updated[k-v]+=n
        ways=updated
    p=sum(n for k,n in ways.items() if abs(k)>=abs(win-loss))/sum(ways.values())
    primary=a in ("correct","requested") or (a=="history" and b=="reset")
    ci,nboot=interval(blocks if blocks is not None else rs,a,b) if primary else (None,0)
    return dict(left=a,right=b,ci95_pp=ci,valid_boot=nboot,n=len(rs),left_ok=x,right_ok=y,only_left=win,only_right=loss,
                delta_pp=100*(x-y)/len(rs) if rs else None,blocks=len(diff),p=p)


def read_role(directory,role,model):
    m=json.loads((directory/"meta.json").read_text())
    require(m["role"]==role and m["model"]==model and m["contract"]==fingerprint(),"model or protocol")
    require(m["no_leakage"] is True and m["cold_load"] is True,"missing execution audit")
    records=rows(directory/"primary.jsonl")
    expected={key(q):q for q in jobs(role)}
    require(len(records)==len(expected) and {key(r) for r in records}==set(expected),"coverage "+role)
    for r in records:
        target=expected[key(r)]
        require(all(r[k]==target[k] for k in ("reset_seed","first_seed","retry_seed","support_rank")),"seeds")
        require(valid_sha(r["support_sha"]) and valid_sha(r["scene_sha"]),"scene or support")
        if role in ("B","D"):
            require(valid_sha(r["first_sha"]),"first attempt")
        if role=="B":
            require(r["wrong_task"]==target["wrong_task"] and valid_sha(r["wrong_sha"])
                    and r["wrong_sha"]!=r["support_sha"],"bad wrong-video control")
            for a in target["conditions"]:boolean(r[a])
        elif role=="C":
            for a in target["conditions"]:boolean(r[a])
            require(valid_sha(r["prefix_sha"]) and type(r["ordinal"]) is int,"prefix or ordinal")
        else:
            success=boolean(r["first_success"])
            require(set(r["arms"])==(set() if success else set(target["retries"])),"retry set")
            for v in r["arms"].values():boolean(v)
    return records


def auto_score(path,source,reference):
    allrows=[x for x in rows(path) if x["source"]==source]
    lookup={key(x):x for x in reference if x["source"]==source}
    require(len(lookup)==len(allrows) and {key(r) for r in allrows}==set(lookup),"auto coverage")
    n=good=clock=0
    for r in allrows:
        b=lookup[key(r)]
        require(r["first_sha"]==b["first_sha"] and r["support_sha"]==b["support_sha"],"auto replay")
        for k in ("n","correct","clock"):
            require(type(r[k]) is int and 0<=r[k]<=r["n"],"frame counts")
        require(r["n"]>0,"missing labeled queries")
        n+=r["n"];good+=r["correct"];clock+=r["clock"]
    return dict(episodes=len(allrows),queries=n,correct=good,clock=clock,
                accuracy=good/n,clock_accuracy=clock/n)


def combine(root_b,root_c,root_d,model):
    require(valid_sha(model),"use the immutable candidate SHA256")
    video,index,hist=[read_role(d,r,model) for r,d in zip("BCD",(root_b,root_c,root_d))]
    overlap={key(r):r for r in video}
    seen_support={}
    for r in video+index+hist:
        h=r["source"],r["task"],r["support_rank"]
        require(seen_support.setdefault(h,r["support_sha"])==r["support_sha"],"support changed")
    for v in video:
        require(seen_support[v["source"],v["wrong_task"],v["support_rank"]]==v["wrong_sha"],"wrong clip")
    for t in HELD:
        for src in SOURCES:
            require(seen_support[src,t,0]!=seen_support[src,t,1],"two distinct supports required")
    for r in hist:
        if key(r) in overlap:
            b=overlap[key(r)]
            require(b["correct"]==r["first_success"] and b["first_sha"]==r["first_sha"]
                    and b["scene_sha"]==r["scene_sha"],"B/D overlap")
    results={"model":model,"contract":fingerprint(),"by_source":{}}
    tests=[]
    for src in SOURCES:
        b=[r for r in video if r["source"]==src]
        c=[r for r in index if r["source"]==src]
        d=[r for r in hist if r["source"]==src]
        primary={"video_vs_wrong":paired(b,"correct","wrong"),
                 "video_vs_blank":paired(b,"correct","blank"),
                 "request_vs_wrong":paired(c,"requested","wrong_ordinal")}
        by={}
        for group,tasks in (("held",HELD),("seen",SEEN)):
            for angle in (0,18,42):
                sub=[r for r in d if r["task"] in tasks and abs(r["angle"])==angle]
                retries=[dict(r,**r["arms"]) for r in sub if not r["first_success"]]
                p=paired(retries,"history","reset",[dict(r,**r["arms"]) for r in sub])
                by[f"{group}_{angle}"]=dict(first_ok=len(sub)-len(retries),queries=len(sub),
                    effect=p,mismatch=paired(retries,"history","mismatch"),
                    cumulative_history=len(sub)-len(retries)+p["left_ok"],
                    cumulative_reset=len(sub)-len(retries)+p["right_ok"])
                if angle==42:primary["retry_"+group]=p
        results["by_source"][src]=dict(primary=primary,auto=auto_score(root_c/"auto.jsonl",src,video),
            named_success=sum(boolean(r["name"]) for r in c),named_total=len(c),history=by,
            video_per_task={task:paired([r for r in b if r["task"]==task],"correct","wrong") for task in HELD})
        tests.extend(primary.values())
    adj=0.
    for i,t in enumerate(sorted(tests,key=lambda x:x["p"])):
        adj=max(adj,min(1.,(len(tests)-i)*t["p"]))
        t["holm10"]=adj
    results["notice"]="Coverage and paired counts only. Inspect AUTO, localized spans, control quality and all failures separately."
    return results


if __name__=="__main__":
    if len(sys.argv)!=5:raise SystemExit("python score.py B_folder C_folder D_folder candidate_sha256")
    print(json.dumps(combine(*map(Path,sys.argv[1:4]),sys.argv[4]),ensure_ascii=False,allow_nan=False,indent=2))

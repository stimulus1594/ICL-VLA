"""Utilities for re-pairing B's frozen manifest and building independent one-video examples."""
from collections import Counter,defaultdict
import hashlib
import json
import random
from pathlib import Path
import numpy as np


def require(ok,msg):
    if not ok:raise ValueError(msg)


def repair(rows):
    """Recompute episode membership from target keys and rebuild references. Returns NEW rows."""
    bins=defaultdict(list)
    seen=set()
    human_split={}
    for r in rows:
        sp=r["split"]
        require(sp in ("train","dev"),"unsupported split")
        require((r["suite"],r["task_id"]) not in {("libero_spatial",3),("libero_spatial",8),
                ("libero_object",5),("libero_object",7)}, "held task")
        require(r["target_key"] not in seen,"duplicate robot target")
        seen.add(r["target_key"])
        require(human_split.setdefault(r["human_key"],sp)==sp,"human split overlap")
        require(r["target_length"]>0 and r["target_episode"]>=0,"invalid target")
        bins[sp,r["suite"],r["task_id"]].append(r)
    result=[]
    for key,pool in sorted(bins.items()):
        require(len(pool)>1,"need two distinct episodes in split: "+str(key))
        pool=sorted(pool,key=lambda r:r["target_episode"])
        for i,r in enumerate(pool):
            s=pool[(i+1)%len(pool)]
            require(r["target_key"]!=s["target_key"] and
                    r["target_source_sha256"]!=s["target_source_sha256"],"support duplication")
            # Replacing only the key would leave stale content and audit hashes.
            result.append(dict(r,robot_key=s["target_key"],support_episode=s["target_episode"],
                robot_source=s["target_source"],robot_source_sha256=s["target_source_sha256"],
                negative_key=None,hard_negative_key=None,strict_pair=False,
                strict_reason="unverified; establish separately from actual scene and observation"))
    audit(result)
    return result


def audit(rows):
    split_by_key={}
    stats=Counter()
    for r in rows:
        require(r["robot_key"]!=r["target_key"],"same episode")
        for k in ("target_key","robot_key","human_key","target_source_sha256","robot_source_sha256","human_sha256"):
            require(r.get(k) and split_by_key.setdefault(r[k],r["split"])==r["split"],"split overlap at "+k)
        stats[r["split"]]+=1
    return dict(stats)


def choose(rows,step,pairs=16,seed=1222):
    """Select balanced goals and a new query time on each visit. Never pass these IDs to the actor."""
    groups=defaultdict(list)
    for r in rows:
        if r["split"]=="train":groups[r["semantic_group"]].append(r)
    require(len(groups)>=2 and pairs>=2,"at least two semantic groups")
    rng=random.Random(seed+1000003*step)
    answer=[]
    keys=sorted(groups)
    while len(answer)<pairs:
        rng.shuffle(keys)
        for g in keys:
            r=rng.choice(groups[g])
            answer.append((r,rng.randrange(r["target_length"])))
            if len(answer)==pairs:break
    return answer


def examples(dataset,selected,horizon=50):
    """An internal batch builder. Metadata stays on the loader side, never concatenate two clips."""
    hs=[];rs=[]
    for row,step in selected:
        require(row["split"]=="train","dev cannot enter training")
        target=dataset.target(row["target_key"],step,horizon)
        mask=np.asarray(target["step_mask"],dtype=bool)
        require(mask.shape==(horizon,) and np.array_equal(mask,np.arange(horizon)+step<row["target_length"]),
                "true step mask required")
        for key,block in [("human_key",hs),("robot_key",rs)]:
            rgb=dataset.video(row[key])
            require(rgb.shape==(16,224,224,3) and rgb.dtype==np.uint8,"RGB-only input")
            block.append(dict(rgb=rgb,target=target,video_key=row[key],target_key=row["target_key"],
                              step=step,semantic_group=row["semantic_group"]))
    return hs+rs


def check_batch(items):
    n=len(items)//2
    require(n>=2 and len(items)==2*n,"batch shape")
    for h,r in zip(items[:n],items[n:]):
        require(h["video_key"].startswith("human/") and r["video_key"].startswith("robot/"),"modality order")
        require(all(h[k]==r[k] for k in ("target_key","step","semantic_group")),"positive pair mismatch")
        for k in ("top","wrist","state","actions","step_mask"):
            require(np.array_equal(h["target"][k],r["target"][k]),"paired target differs: "+k)
    require(len({h["semantic_group"] for h in items[:n]})>=2,"all-positive batch")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("pairs",type=Path)
    p.add_argument("new_file",type=Path)
    args=p.parse_args()
    rows=[json.loads(x) for x in args.pairs.read_text().splitlines() if x.strip()]
    before={r["target_key"]:r["split"] for r in rows}
    repaired=repair(rows)
    with args.new_file.open("x") as f:
        for r in repaired:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    print("source_sha256",hashlib.sha256(args.pairs.read_bytes()).hexdigest())
    print("old cross-split support references",sum(before.get(r["robot_key"])!=r["split"] for r in rows))
    print("new",audit(repaired),"new_file_sha256",hashlib.sha256(args.new_file.read_bytes()).hexdigest())

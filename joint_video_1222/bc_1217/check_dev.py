"""Offline check of the two DEV reports. Does not produce formal benchmark scores."""
from pathlib import Path
import json
import sys
from dispatch import grid,plan


def rowkey(r):
    return r['source'],r['task'],r['init'],r['mode'],r.get('ordinal',0)


def read(path,role):
    root=Path(path)
    meta=json.loads((root/'meta.json').read_text())
    rows=[json.loads(x) for x in (root/'dev.jsonl').read_text().splitlines()]
    expected={rowkey(x):x for x in grid(role)}
    require=plan.require
    require(meta['role']==role and meta['split']=='dev' and meta['contract']==plan.fingerprint(),"role/contract")
    def sha(s):
        return isinstance(s,str) and len(s)==64 and all(x in '0123456789abcdef' for x in s)
    require(sha(meta['model']) and sha(meta['inference_code']),"candidate or implementation hash")
    require(len(rows)==len(expected) and set(map(rowkey,rows))==set(expected),"incomplete/duplicate")
    support={}
    for r in rows:
        spec=expected[rowkey(r)]
        require(all(r[k]==v for k,v in spec.items()),"plan changed")
        require(r["model"]==meta["model"] and sha(r["support_sha"]) and sha(r["scene_sha"]),"identity")
        tag=r["task"],r["source"],r["dev_rank"]
        require(support.setdefault(tag,r["support_sha"])==r["support_sha"],"inconsistent support")
        require(set(r['outcomes'])==set(spec["conditions"]) and
                all(type(x)is bool for x in r['outcomes'].values()),"outcome error")
        if r['mode']!="request":require(sha(r['first_sha']),"missing AUTO trace")
        if role=="B":require(sha(r["wrong_sha"]) and r["wrong_sha"]!=r["support_sha"],"wrong support SHA")
        if r["mode"]=="request":require(sha(r["prefix_sha"]),"missing prefix")
    if role=="B":
        for r in rows:require(r["wrong_sha"]==support[r["wrong_task"],r["source"],r["dev_rank"]],"wrong pairing")
    return meta,rows


def summary(*paths):
    bundles={}
    results={}
    for path in paths:
        role=json.loads((Path(path)/"meta.json").read_text())["role"]
        plan.require(role in ("B","C") and role not in bundles,"role")
        m,records=read(path,role)
        bundles[role]=(m,records)
        totals={}
        for mode in sorted({x["mode"] for x in records}):
            for src in ("human","robot"):
                sub=[r for r in records if r["source"]==src and r["mode"]==mode]
                totals[src+"_"+mode]=dict(n=len(sub),success={k:sum(x["outcomes"][k] for x in sub) for k in sub[0]["conditions"]})
        results[role]=totals
    if set(bundles)=={"B","C"}:
        by=lambda rs:{(r["task"],r["init"],r["source"]):r for r in rs if r["mode"]!="request"}
        bm,cm=[bundles[k][0] for k in "BC"]
        plan.require(bm["model"]==cm["model"],"mixed weights")
        b,c=[by(bundles[k][1]) for k in "BC"]
        plan.require(set(b)==set(c) and len(b)==40,"AUTO intersection")
        for k in b:
            plan.require(all(b[k][f]==c[k][f] for f in ("support_sha","scene_sha","first_sha"))
                         and b[k]["outcomes"]["correct"]==c[k]["outcomes"]["auto"],"AUTO mismatch "+str(k))
        results["matched_dev_auto"]=40
    return results


if __name__=="__main__":
    if not 2<=len(sys.argv)<=3:raise SystemExit("python check_dev.py B_report [C_report]")
    print(json.dumps(summary(*sys.argv[1:]),indent=2))

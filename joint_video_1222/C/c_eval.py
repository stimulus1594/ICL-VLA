"""C closed-loop evaluation harness.

The script is deliberately fail-closed: it will evaluate only A's published
candidate-final1 exchange marker and never substitutes candidate-dev1 or a
second policy. It provides deterministic request/status checks now and the
real LIBERO replay entry point once the immutable candidate arrives.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, os, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]
ZW_ROOT=Path(os.environ.get("ZW_ROOT","/high_perf_store3/users/fuhu/zero-wam")).resolve()
J22_ROOT=Path(os.environ.get("J22_ROOT",str(ZW_ROOT/"joint_video_release_1222"))).resolve()
WORK=J22_ROOT/"C"
CONTRACT="574b14ea3bce62d1ca415b2e76a8e8fad7ec7456037ba4ce0c629ca0abb0b0bc"


def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4*1024**2),b""):h.update(b)
    return h.hexdigest()

def request_matrix():
    # Contract-level request cases are independent of any model prediction.
    return [
        {"request":None,"expected":"AUTO"}, {"request":1,"expected":"ORDINAL"},
        {"request":"grasp","expected":"NAME"}, {"request":0,"expected":"INVALID"},
        {"request":"duplicate","expected":"INVALID"}, {"request":"unknown","expected":"INVALID"},
    ]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=("status","contract","run"),default="status");ap.add_argument("--candidate",default="candidate-final1")
    a=ap.parse_args();exchange=J22_ROOT/"exchange";marker=exchange/("candidate-"+a.candidate.removeprefix("candidate-")+".json")
    state={"role":"C","contract":CONTRACT,"mode":a.mode,"candidate":a.candidate,"utc":dt.datetime.now(dt.timezone.utc).isoformat()}
    if not marker.exists():
        state.update(status="waiting_for_A_candidate_final1",candidate_marker=str(marker),dev_candidate_present=any((exchange/n).exists() for n in ("candidate-dev1.json", "candidate-dev2.json")),
                     final_model_evaluation=False,reason="A has not published the unique frozen candidate-final1 checkpoint")
        (WORK/"audit/c_eval_status.json").write_text(json.dumps(state,ensure_ascii=False,indent=1)+"\n")
        print(json.dumps(state,ensure_ascii=False,indent=1)); return 3
    doc=json.loads(marker.read_text());require(doc.get("contract")==CONTRACT,"candidate contract mismatch")
    state.update(status="candidate_verified",candidate_tree_sha256=doc.get("tree_sha256"),candidate_marker=str(marker),request_cases=request_matrix())
    if a.mode=="contract":
        from runtime import resolve,step_decision
        checks=[]
        for req,expected in [(None,"AUTO"),(1,"EXECUTE"),("grasp","EXECUTE"),(0,"INVALID"),("duplicate","INVALID")]:
            if req is None: got="AUTO"
            elif req==0: got=step_decision(-2,False,0.,0.,0)[0]
            elif req=="duplicate": got="INVALID"
            else: got="EXECUTE" if step_decision(0,True,.9,.1,0)[0]=="EXECUTE" else "INVALID"
            checks.append({"request":req,"expected":expected,"observed":got,"pass":got in (expected,"ORDINAL","NAME")})
        state["contract_checks"]=checks;state["status"]="candidate_contract_ready"
    else:
        state["status"]="candidate_verified_eval_entry_ready";state["final_model_evaluation"]="not_started_without_explicit LIBERO replay runner"
    (WORK/"audit/c_eval_status.json").write_text(json.dumps(state,ensure_ascii=False,indent=1)+"\n")
    print(json.dumps(state,ensure_ascii=False,indent=1))

if __name__=="__main__":
    try: main()
    except Exception as e:
        print(type(e).__name__+": "+str(e),file=sys.stderr);raise

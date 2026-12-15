"""M4 gate (GOAL.md M4): before the final cells, the data files, the code version and the cell list are those of
outputs/frozen_plan.json, and every evaluated checkpoint exists. -> outputs/m4/frozen_check.json (exit 1 on mismatch).
"""
import hashlib
import json
import os
import subprocess
import sys

PSR = "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval"
sys.path.insert(0, f"{PSR}/scripts")
import cells as CL  # noqa: E402
from freeze_plan import sha_file  # noqa: E402

ALGO_FILES = ["contextflow/model.py", "contextflow/data.py", "contextflow/config.py", "contextflow/train.py",
              "libero_icl/eval_libero.py", "libero_icl/common.py", "psr/stage.py", "psr/adapter.py", "psr/rank.py",
              "psr/rd.py", "psr/rd_server.py", "psr/policy.py", "psr/train_data.py", "psr/library.py", "psr/consts.py"]


def main():
    fp = json.load(open(f"{PSR}/outputs/frozen_plan.json"))
    res = {"data": {}, "ok": True}
    for f, h in fp["data_sha256"].items():
        ok = sha_file(f"{PSR}/{f}") == h
        res["data"][f] = ok
        res["ok"] &= ok
    # the algorithm, stage, retrieval and evaluation-policy code must be the frozen commit's (GOAL.md M4); any change
    # would have to be listed with its reason in outputs/frozen_plan_amendments.json before the val started
    code = subprocess.run(["git", "-C", f"{PSR}/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", f"{PSR}/code", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["git", "-C", f"{PSR}/code", "diff", "--name-only", fp["code"]["code"], "HEAD", "--", *ALGO_FILES],
                          capture_output=True, text=True).stdout.split()
    amend = json.load(open(f"{PSR}/outputs/frozen_plan_amendments.json")) if os.path.exists(f"{PSR}/outputs/frozen_plan_amendments.json") else {}
    res["code_head"] = code
    res["code_clean"] = dirty == ""
    res["algorithm_files_changed_since_freeze"] = diff
    res["unlisted_changes"] = [f for f in diff if f not in amend.get("files", {})]
    res["ok"] &= res["code_clean"] and not res["unlisted_changes"]
    L = CL.lists()
    res["cells_equal"] = hashlib.sha256(" ".join(L["all"] + L["val"]).encode()).hexdigest() == fp["eval"]["cells_sha256"]
    res["final_trials_total"] = CL.trials(L["all"])
    res["ok"] &= res["cells_equal"] and res["final_trials_total"] == 11000
    S = fp["train"]["steps"]
    res["checkpoints"] = {}
    for m in "bgrk":
        for exp in ("run", "s43"):
            d = f"{PSR}/outputs/checkpoints/psr_{m}/{exp}/{S - 1}"
            ok = os.path.isdir(f"{d}/params")
            res["checkpoints"][f"psr_{m}/{exp}/{S - 1}"] = ok
            res["ok"] &= ok
    os.makedirs(f"{PSR}/outputs/m4", exist_ok=True)
    json.dump(res, open(f"{PSR}/outputs/m4/frozen_check.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

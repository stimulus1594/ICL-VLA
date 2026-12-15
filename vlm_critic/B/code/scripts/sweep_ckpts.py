"""Checkpoint selection of a GRPO run on val (GOAL.md 5.4): every saved checkpoint is merged into the run's starting model,
scored in reasoning mode on the last-frame done queries of rollout val (all that AUC_end needs), and the checkpoint
with the highest rollout val AUC_end is chosen (ties: the earlier step).

  python scripts/sweep_ckpts.py --run rl_base [--steps 50 100 ...] [--queries rollout_val_done]

Writes outputs/sweeps/<run>/summary.json (per step: AUC_end, balanced accuracy at 0.5, status counts, mean answer
length) and the predictions under outputs/sweeps/<run>/predictions/<run>@<step>/. Merged checkpoints are deleted after
scoring except the chosen one (kept as models/<run>).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

VB = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/B"


def auc_end(method: str, root: str, query_name: str) -> dict:
    from vc import score as SC

    set_name, role = query_name.split("_val_")[0], "val"
    preds = SC.load_predictions(method, set_name, role, "done", root)
    done = SC.episode_done(set_name, role, preds)
    ids = sorted(e for e, d in done.items() if "end" in d)
    a = SC.m_auc(ids, done)
    y = [done[e]["label_end"] for e in ids]
    s = [done[e]["end"] for e in ids]
    pos = [si >= 0.5 for si, yi in zip(s, y) if yi == 1]
    neg = [si < 0.5 for si, yi in zip(s, y) if yi == 0]
    ba = 0.5 * (sum(pos) / max(1, len(pos)) + sum(neg) / max(1, len(neg)))
    return {"auc_end": a, "balanced_acc@0.5": ba, "n_episodes": len(ids), "n_success": int(sum(y))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", nargs="*", type=int, default=None)
    ap.add_argument("--queries", default="rollout_val_done")
    ap.add_argument("--keep_all", action="store_true")
    args = ap.parse_args()
    from vcb import guard
    from vcb import paths as P

    guard.install("val")
    run_dir = f"{P.CHECKPOINTS}/{args.run}"
    ck = {int(os.path.basename(d).split("-")[1]): d for d in glob.glob(f"{run_dir}/checkpoint-*")}
    steps = sorted(args.steps or ck)
    out = f"{P.OUTPUTS}/sweeps/{args.run}"
    os.makedirs(out, exist_ok=True)
    sp = f"{out}/summary.json"
    summ = json.load(open(sp)) if os.path.exists(sp) else {"run": args.run, "queries": args.queries, "steps": {}}
    S = f"{VB}/code/scripts"
    for st in steps:
        if str(st) in summ["steps"]:
            continue
        mdir = f"{P.MODELS}/_sweep/{args.run}_{st}"
        if not os.path.exists(f"{mdir}/SHA256SUMS"):
            subprocess.run([sys.executable, f"{S}/merge_lora.py", "--adapter", ck[st], "--out", mdir], check=True)
        method = f"{args.run}@{st}"
        subprocess.run([sys.executable, f"{S}/infer.py", "--method", method, "--model_dir", mdir, "--mode", "reason",
                        "--queries", args.queries, "--subset", "last_done", "--out_root", f"{out}/predictions"],
                       check=True)
        r = auc_end(method, f"{out}/predictions", args.queries)
        rows = [json.loads(line) for line in open(f"{out}/predictions/{method}/{args.queries}.jsonl")]
        st_counts = {}
        for x in rows:
            st_counts[x["status"]] = st_counts.get(x["status"], 0) + 1
        r.update({"status": st_counts, "mean_tokens": sum(x.get("n_tokens", 0) for x in rows) / max(1, len(rows)),
                  "model_dir": mdir})
        summ["steps"][str(st)] = r
        print(st, json.dumps(r), flush=True)
        with open(sp, "w") as f:
            json.dump(summ, f, indent=1)
    best = max(sorted(summ["steps"], key=int), key=lambda k: (summ["steps"][k]["auc_end"], -int(k)))
    summ["chosen_step"] = int(best)
    summ["rule"] = "highest rollout val AUC_end (last-frame done, reasoning mode); ties -> earlier step"
    with open(sp, "w") as f:
        json.dump(summ, f, indent=1)
    print("chosen", best, flush=True)
    if not args.keep_all:
        for st in summ["steps"]:
            d = f"{P.MODELS}/_sweep/{args.run}_{st}"
            if int(st) != int(best) and os.path.isdir(d):
                shutil.rmtree(d)


if __name__ == "__main__":
    main()

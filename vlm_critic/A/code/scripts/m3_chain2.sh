#!/bin/bash
# M3, the two zero-shot methods that failed in m3_chain.sh (logs/m3/chain.log, PROGRESS.md M3):
#   Robometer-4B: every worker died on its first batch (RBM stacks per-frame head outputs, a batch mixed trajectories
#     of different lengths); no prediction was written, val or test. Fixed in run_robometer.py (batches of one length).
#   Qwen3.5-9B: vLLM compiled FlashInfer's GDN prefill kernel with the system nvcc 11.8 (no -std=c++20) and the engine
#     died in the throughput test; no prediction was written. Fixed in run_vlm.py (vLLM's Triton/FLA GDN kernel).
# Same order as m3_chain.sh: val first, the subset fraction from the val throughput (estimate_time.py, written before the
# test run), then every test query file once. The gate is stricter than m3_chain.sh's (which let Robometer's empty val
# through): the newest run must have every worker exit 0 and every val query scored, and at most 30% unreadable.
# usage: m3_chain2.sh
VA=/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A
source $VA/code/env_vlm.sh
cd $VA/code
G=0,1,2,3,4,5,6,7
ts() { date -u '+%F %T'; }
echo "$(ts) chain2 start ($(git -C $VA/code describe --tags --always --dirty))"
TEST_DONE="demo_gx_test_unseen_done rollout_test_unseen_done branch_test_unseen_done demo_gx_test_seen_done rollout_test_seen_done branch_test_seen_done"
TEST_SUB="demo_gx_test_unseen_sub rollout_test_unseen_sub demo_gx_test_seen_sub rollout_test_seen_sub"
VAL_DONE="demo_gx_val_done branch_val_done rollout_val_done"
VAL_SUB="demo_gx_val_sub rollout_val_sub"
run() { local m=$1 f=$2; shift 2; echo "$(ts) run $m f=$f: $*"; python scripts/run_vlm.py --method $m --queries "$@" --gpus $G --gpu_mem 0.85 --fraction $f >> $VA/logs/m3/${m}.log 2>&1; echo "$(ts) exit $? $m"; }
speed() { local m=$1 n=$2; shift 2; python scripts/run_vlm.py --method $m --queries "$@" --gpus $G --gpu_mem 0.85 --limit $n --tag speed >> $VA/logs/m3/${m}_speed.log 2>&1; echo "$(ts) exit $? $m speed"; }
frac() { python -c "import json; print(json.load(open('$VA/outputs/m3/estimate_$1.json'))['fraction'])"; }
gate() {
  python - "$1" <<'EOF'
import glob, json, os, sys
m = sys.argv[1]
root = f"/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/outputs/predictions/{m}"
metas = sorted(glob.glob(f"{root}/run_*.meta.json"))
meta = json.load(open(metas[-1])) if metas else {}
vals = {k: v for k, v in meta.get("files", {}).items() if "_val_" in k}
ok = bool(vals) and all(rc == 0 for rc in meta.get("worker_rcs", [1])) and all(
    v["scored"] == v["queries"] for v in vals.values())
n = bad = 0
for name in vals:
    for line in open(f"{root}/{name}.jsonl"):
        r = json.loads(line)
        n += 1
        bad += r.get("status", "ok") != "ok"
share = bad / n if n else 1.0
ok = ok and share <= 0.30
print(f"{m} gate: newest run {os.path.basename(metas[-1]) if metas else None}, val files {sorted(vals)}, "
      f"predictions {n}, unreadable share {share:.4f}, {'pass' if ok else 'STOPPED before its test run'}")
sys.exit(0 if ok else 1)
EOF
}
score() { ( source $VA/env.sh; cd $VA/code; python scripts/score_all.py --methods "$@" >> $VA/logs/m3/score_$1.log 2>&1; echo "$(ts) scored $* exit $?" ) ; }
robometer() { ( export VIRTUAL_ENV=$VA/envs/robometer PATH=$VA/envs/robometer/bin:$PATH PYTHONPATH=$VA/code:$VA/envs/src/robometer
  python scripts/run_robometer.py --queries "$@" --gpus $G >> $VA/logs/m3/zs_robometer.log 2>&1 ); echo "$(ts) exit $? zs_robometer"; }

# 1 Robometer-4B (done only, its own environment)
echo "$(ts) run zs_robometer val: $VAL_DONE"
robometer $VAL_DONE
if gate zs_robometer; then
  python scripts/estimate_time.py --method zs_robometer --rate $(python scripts/rate_from_logs.py $VA/outputs/predictions/zs_robometer) --types done >> $VA/logs/m3/estimates.log 2>&1
  F=$(frac zs_robometer); echo "$(ts) zs_robometer fraction $F"
  if [ "$F" = "1.0" ]; then
    echo "$(ts) run zs_robometer test: $TEST_DONE"
    robometer $TEST_DONE
    score zs_robometer zs_robometer@progress &
  else
    echo "$(ts) zs_robometer fraction $F < 1: run_robometer.py has no --fraction, not run"
  fi
fi

# 2 Qwen3.5-9B answer mode (cut first when time is short)
speed zs_qwen35_9b 1600 demo_gx_val_done demo_gx_val_sub
if grep -q '"scored": 1600' $VA/logs/m3/zs_qwen35_9b_speed.log; then
  python scripts/estimate_time.py --method zs_qwen35_9b --rate $(python scripts/rate_from_logs.py $VA/outputs/predictions/_runs/zs_qwen35_9b_speed) >> $VA/logs/m3/estimates.log 2>&1
  F=$(frac zs_qwen35_9b); echo "$(ts) zs_qwen35_9b fraction $F"
  run zs_qwen35_9b $F $VAL_DONE $VAL_SUB
  gate zs_qwen35_9b && run zs_qwen35_9b $F $TEST_DONE $TEST_SUB && score zs_qwen35_9b
else
  echo "$(ts) zs_qwen35_9b throughput test incomplete: skipped (GOAL.md 4.4: cut first)"
fi
wait
echo "$(ts) chain2 done"

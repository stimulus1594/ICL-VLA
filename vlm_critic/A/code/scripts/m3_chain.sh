#!/bin/bash
# M3 zero-shot runs after zs_qwen3vl8b (GOAL.md 4.4, 8 A-M3): per method its val runs first, then the subset fraction
# from its val throughput (scripts/estimate_time.py -> outputs/m3/estimate_<method>.json, written before its test run),
# then every test query file once. A method whose val outputs have more than 30% unreadable answers stops before its
# test run (a bug to look at). Every step is logged to logs/m3/.
# usage: m3_chain.sh [WAIT_PID]
VA=/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A
source $VA/code/env_vlm.sh
cd $VA/code
G=0,1,2,3,4,5,6,7
ts() { date -u '+%F %T'; }
if [ -n "${1:-}" ]; then while kill -0 "$1" 2>/dev/null; do sleep 60; done; fi
echo "$(ts) chain start"
TEST_DONE="demo_gx_test_unseen_done rollout_test_unseen_done branch_test_unseen_done demo_gx_test_seen_done rollout_test_seen_done branch_test_seen_done"
TEST_SUB="demo_gx_test_unseen_sub rollout_test_unseen_sub demo_gx_test_seen_sub rollout_test_seen_sub"
VAL_DONE="demo_gx_val_done branch_val_done rollout_val_done"
VAL_SUB="demo_gx_val_sub rollout_val_sub"
run() { local m=$1 f=$2; shift 2; echo "$(ts) run $m f=$f: $*"; python scripts/run_vlm.py --method $m --queries "$@" --gpus $G --gpu_mem 0.85 --fraction $f >> $VA/logs/m3/${m}.log 2>&1; echo "$(ts) exit $? $m"; }
speed() { local m=$1 n=$2; shift 2; python scripts/run_vlm.py --method $m --queries "$@" --gpus $G --gpu_mem 0.85 --limit $n --tag speed >> $VA/logs/m3/${m}_speed.log 2>&1; }
frac() { python -c "import json; print(json.load(open('$VA/outputs/m3/estimate_$1.json'))['fraction'])"; }
badshare() {
  python - "$1" <<'EOF'
import glob, json, sys
n = bad = 0
for p in glob.glob(f"/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/outputs/predictions/{sys.argv[1]}/*_val_*.jsonl"):
    if ".shard" in p or p.endswith("_episodes.jsonl"):
        continue
    for line in open(p):
        r = json.loads(line); n += 1; bad += r.get("status", "ok") != "ok"
print(round(bad / max(1, n), 4))
EOF
}
gate() { local b; b=$(badshare $1); echo "$(ts) $1 val unreadable share $b"; python -c "import sys; sys.exit(0 if float('$b') <= 0.30 else 1)" || echo "$(ts) $1 STOPPED before its test run"; python -c "import sys; sys.exit(0 if float('$b') <= 0.30 else 1)"; }

# 1 RoboReward-8B (done only; val throughput from its demo_gx / branch / rollout val runs)
run zs_roboreward 1.0 rollout_val_done
python scripts/estimate_time.py --method zs_roboreward --rate $(python scripts/rate_from_logs.py $VA/outputs/predictions/zs_roboreward) --types done >> $VA/logs/m3/estimates.log 2>&1
gate zs_roboreward && run zs_roboreward $(frac zs_roboreward) $TEST_DONE

# 2 Qwen3-VL-8B reasoning mode (f = 1/2, fixed in DONE_DATA.json)
run zs_qwen3vl8b_cot 0.5 rollout_val_done rollout_val_sub
gate zs_qwen3vl8b_cot && run zs_qwen3vl8b_cot 0.5 $TEST_DONE $TEST_SUB

# 3 SOLE-R1-8B (done only)
speed zs_sole 2000 demo_gx_val_done
python scripts/estimate_time.py --method zs_sole --rate $(python scripts/rate_from_logs.py $VA/outputs/predictions/_runs/zs_sole_speed) --types done >> $VA/logs/m3/estimates.log 2>&1
F=$(frac zs_sole); echo "$(ts) zs_sole fraction $F"
run zs_sole $F $VAL_DONE
gate zs_sole && run zs_sole $F $TEST_DONE

# 4 Robometer-4B (done only, its own environment)
echo "$(ts) run zs_robometer val"
( export VIRTUAL_ENV=$VA/envs/robometer PATH=$VA/envs/robometer/bin:$PATH PYTHONPATH=$VA/code:$VA/envs/src/robometer
  python scripts/run_robometer.py --queries $VAL_DONE --gpus $G >> $VA/logs/m3/zs_robometer.log 2>&1 )
python scripts/estimate_time.py --method zs_robometer --rate $(python scripts/rate_from_logs.py $VA/outputs/predictions/zs_robometer) --types done >> $VA/logs/m3/estimates.log 2>&1
F=$(frac zs_robometer); echo "$(ts) zs_robometer fraction $F"
if gate zs_robometer; then
  ( export VIRTUAL_ENV=$VA/envs/robometer PATH=$VA/envs/robometer/bin:$PATH PYTHONPATH=$VA/code:$VA/envs/src/robometer
    if [ "$F" = "1.0" ]; then python scripts/run_robometer.py --queries $TEST_DONE --gpus $G >> $VA/logs/m3/zs_robometer.log 2>&1
    else echo "robometer fraction $F < 1 not supported by run_robometer.py"; fi )
  echo "$(ts) exit robometer test"
fi

# 5 GVL (test_unseen gvl only; no val by design, GOAL.md 3.6)
run zs_gvl 1.0 demo_gx_test_unseen_gvl rollout_test_unseen_gvl

# 6 Qwen3.5-9B answer mode (cut first when time is short)
speed zs_qwen35_9b 1600 demo_gx_val_done demo_gx_val_sub
if grep -q '"scored": 1600' $VA/logs/m3/zs_qwen35_9b_speed.log; then
  python scripts/estimate_time.py --method zs_qwen35_9b --rate $(python scripts/rate_from_logs.py $VA/outputs/predictions/_runs/zs_qwen35_9b_speed) >> $VA/logs/m3/estimates.log 2>&1
  F=$(frac zs_qwen35_9b); echo "$(ts) zs_qwen35_9b fraction $F"
  run zs_qwen35_9b $F $VAL_DONE $VAL_SUB
  gate zs_qwen35_9b && run zs_qwen35_9b $F $TEST_DONE $TEST_SUB
else
  echo "$(ts) zs_qwen35_9b did not run in vLLM 0.19.1: skipped (GOAL.md 4.4: cut first)"
fi
echo "$(ts) chain done"

#!/usr/bin/env bash
# M4 (GOAL.md 5.5): one model on every test query file of A (done and sub of demo_gx, branch and rollout; test_seen and
# test_unseen), once, with the subset fraction of its plan (outputs/plans/<method>.json; test_unseen never reduced),
# then the metrics of all roles with vc.score.
#   run_tests.sh <method> <model dir> <answer|reason>
set -euo pipefail
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B/code/env.sh
method=$1; model_dir=$2; mode=$3
S=$VB_ROOT/code/scripts
f=$(python -c "import json; print(json.load(open('$VB_ROOT/outputs/plans/$method.json'))['fraction'])")
files="demo_gx_test_seen_done demo_gx_test_seen_sub demo_gx_test_unseen_done demo_gx_test_unseen_sub \
branch_test_seen_done branch_test_unseen_done \
rollout_test_seen_done rollout_test_seen_sub rollout_test_unseen_done rollout_test_unseen_sub"
echo "$(date -u '+%F %T') tests $method $model_dir $mode fraction $f"
python $S/infer.py --method "$method" --model_dir "$model_dir" --mode "$mode" --fraction "$f" --queries $files
python $S/score.py --methods "$method" --test
echo "$(date -u '+%F %T') tests done $method"

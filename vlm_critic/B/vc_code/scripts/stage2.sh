#!/bin/bash
# Stage 2 (GOAL.md 8 A-M2) after all rollout cells are done: reproduction check, rollout index and subtask labels with the
# grasp-rule check, rollout query files, frame cache of their references, unit tests. Stops (exit 3) on a GOAL.md 9 stop
# condition; tagging vc_a_m2 and DONE_DATA.json are separate steps after reading the outputs.
set -u
VA=/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A
source $VA/env.sh
cd $VA/code
ts() { date -u '+%F %T'; }
echo "$(ts) stage 2 start on $(hostname)"
python scripts/repro_check.py --out $VA/outputs/m2/repro_check.json > $VA/logs/m2_repro.log 2>&1 || { echo "repro failed"; exit 2; }
python - <<'EOF' || exit 3
import json, sys
r = json.load(open("/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/outputs/m2/repro_check.json"))
t = r["summary"]["test"]
print("repro:", t)
if t["compared"] != 48 or r["stop_rule"]["more_than_24_trials"] or r["stop_rule"]["cell_off_by_2_or_more"]:
    print("STOP: reproduction check (GOAL.md 9)"); sys.exit(3)
EOF
echo "$(ts) build rollout index"
python scripts/build_rollouts.py --workers 48 > $VA/logs/m2_build_rollouts.log 2>&1 || { echo "build failed"; exit 2; }
python - <<'EOF' || exit 3
import json, sys
VA = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A"
g = json.load(open(f"{VA}/outputs/m2/grasp_rule_check.json"))
c = json.load(open(f"{VA}/outputs/m2/rollout_counts.json"))
print("grasp:", {k: v for k, v in g.items() if k not in ("single_failures", "multi_examples")})
print("rollouts:", c["rollouts"], "train:", c["counts"]["train"])
if c["rollouts"] != 16800:
    print("STOP: not 16800 rollouts"); sys.exit(3)
if not g["pass"]:
    print("STOP: grasp rule check below 95% (GOAL.md 9)"); sys.exit(3)
if c["counts"]["train"]["failure"] < 1000:
    print("STOP: fewer than 1000 train-role failures (GOAL.md 9)"); sys.exit(3)
EOF
echo "$(ts) rollout queries"
python scripts/make_queries.py --sets rollout > $VA/logs/m2_make_queries.log 2>&1 || { echo "queries failed"; exit 2; }
cat $VA/logs/m2_make_queries.log
python scripts/cache_frames.py --queries rollout_val_sub rollout_test_seen_sub rollout_test_unseen_sub --workers 48 \
  > $VA/logs/m2_cache_frames.log 2>&1 || { echo "cache failed"; exit 2; }
tail -1 $VA/logs/m2_cache_frames.log
echo "$(ts) unit tests"
python -m pytest -p no:cacheprovider -q tests/ > $VA/outputs/m2/pytest_stage2.log 2>&1
rc=$?
tail -3 $VA/outputs/m2/pytest_stage2.log
[ $rc -eq 0 ] || { echo "STOP: unit tests failed"; exit 3; }
echo "$(ts) stage 2 checks passed"

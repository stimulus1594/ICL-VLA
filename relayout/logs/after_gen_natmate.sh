#!/bin/bash
# After relayout.gen_natmate (v9) has written all eight task summaries: merge the lenient spot-mate groups (ids 0-39) and
# the natural-look groups (ids 300-339) into data/relayout_mate_nat_v1 (scripts/merge_groups.py, symlinks), run the data
# tests of the v9 config (CPU), and keep the merged directory only if they pass (logs/next_after_rl_cpl_s43.sh trains v9
# if the directory exists, v8 otherwise). Summary appended to PROGRESS.md.
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
for t in 120 121 122 123 124 126 127 129; do
  while [ ! -f $RL/data/relayout_natmate_v1/task_$t/summary.json ]; do sleep 60; done
done
source $RL/env.sh
cd $RL/code
python $RL/scripts/merge_groups.py $RL/data/relayout_mate_nat_v1 $RL/data/relayout_mate_held_v1 $RL/data/relayout_natmate_v1 > $RL/logs/merge_mate_nat.log 2>&1
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" timeout 1800 python -m pytest relayout/tests/test_data.py -q -k "nat_groups or shuffle_groups" > $RL/logs/test_nat_groups.log 2>&1
rc=$?
STATS=$(python - <<PY
import json, glob
rows = []
for t in (120, 121, 122, 123, 124, 126, 127, 129):
    s = json.load(open(f"$RL/data/relayout_natmate_v1/task_{t}/summary.json"))
    rows.append((s["num_success"], s["num_tried"]))
g = [d for d in glob.glob("$RL/data/relayout_natmate_v1/task_1*/g*") if len(glob.glob(d + "/m*_s*")) >= 2]
print(f"{sum(a for a, _ in rows)}/{sum(b for _, b in rows)} executions, {len(g)} groups with at least two layouts")
PY
)
if [ $rc -ne 0 ]; then
  mv $RL/data/relayout_mate_nat_v1 $RL/data/relayout_mate_nat_v1.failed_test
fi
{
  echo
  echo "## $(ts) v9 natural-look groups generated and merged (auto: logs/after_gen_natmate.sh, $(hostname))"
  echo "- relayout.gen_natmate: $STATS (logs/gen_natmate.log); merged into data/relayout_mate_nat_v1 with the lenient spot-mate groups (logs/merge_mate_nat.log)"
  echo "- pytest relayout/tests/test_data.py -k 'nat_groups or shuffle_groups': exit $rc ($(tail -1 $RL/logs/test_nat_groups.log)); $([ $rc -eq 0 ] && echo 'merged directory kept, v9 trains next on GPUs 4-7' || echo 'merged directory moved to .failed_test, v8 trains instead')"
} >> $RL/PROGRESS.md
echo "$(ts) done (tests exit $rc)"

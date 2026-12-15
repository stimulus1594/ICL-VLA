#!/bin/bash
# v10 (PROGRESS.md 2026-12-05 13:10): after relayout.gen_natretex has written all eight task summaries, merge v9's
# natural-look groups (data/relayout_natmate_v1, ids 300-339) and the re-textured natural-mesh groups
# (data/relayout_natretex_v1, ids 400-439) into data/relayout_mate_rtx_v1 (scripts/merge_groups.py, symlinks), run the
# data test of the v10 config (CPU) and keep the merged directory only if it passes. Then wait until the evaluation of
# v9's seed 43 on GPUs 0-3 is done (logs/train_eval_rl_mate_nat_shf_s43.log: "rl_mate_nat_shf_s43 evaluated") and run
# v10 on GPUs 0-3 with scripts/chain_v7.sh (training, 10k checks, evaluation, probes). Summaries go to PROGRESS.md.
# start: setsid nohup bash $RL/logs/launch_rtx.sh >> $RL/logs/launch_rtx.log 2>&1 < /dev/null &
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
for t in 120 121 122 123 124 126 127 129; do
  while [ ! -f $RL/data/relayout_natretex_v1/task_$t/summary.json ]; do sleep 60; done
done
source $RL/env.sh
cd $RL/code
python $RL/scripts/merge_groups.py $RL/data/relayout_mate_rtx_v1 $RL/data/relayout_natmate_v1 $RL/data/relayout_natretex_v1 \
  > $RL/logs/merge_mate_rtx.log 2>&1
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" timeout 3600 python -m pytest relayout/tests/test_data.py -q -k "rtx_groups" \
  > $RL/logs/test_rtx_groups.log 2>&1
rc=$?
STATS=$(python - <<PY
import json, glob
rows = []
for t in (120, 121, 122, 123, 124, 126, 127, 129):
    s = json.load(open(f"$RL/data/relayout_natretex_v1/task_{t}/summary.json"))
    rows.append((s["num_success"], s["num_tried"]))
g = [d for d in glob.glob("$RL/data/relayout_natretex_v1/task_1*/g*") if len(glob.glob(d + "/m*_s*")) >= 2]
print(f"{sum(a for a, _ in rows)}/{sum(b for _, b in rows)} executions, {len(g)} groups with at least two layouts")
PY
)
if [ $rc -ne 0 ]; then
  mv $RL/data/relayout_mate_rtx_v1 $RL/data/relayout_mate_rtx_v1.failed_test
fi
{
  echo
  echo "## $(ts) v10 re-textured natural-mesh groups generated and merged (auto: logs/launch_rtx.sh, $(hostname))"
  echo "- relayout.gen_natretex: $STATS (logs/gen_natretex.log); merged with v9's natural-look groups into data/relayout_mate_rtx_v1 (logs/merge_mate_rtx.log)"
  echo "- pytest relayout/tests/test_data.py -k rtx_groups: exit $rc ($(tail -1 $RL/logs/test_rtx_groups.log)); $([ $rc -eq 0 ] && echo 'merged directory kept; v10 trains on GPUs 0-3 after the evaluation of rl_mate_nat_shf_s43' || echo 'merged directory moved to .failed_test; v10 not started')"
} >> $RL/PROGRESS.md
[ $rc -eq 0 ] || exit 1
echo "$(ts) data ready; waiting for the rl_mate_nat_shf_s43 evaluation"
until grep -q "rl_mate_nat_shf_s43 evaluated" $RL/logs/train_eval_rl_mate_nat_shf_s43.log 2>/dev/null; do sleep 120; done
sleep 120
echo "$(ts) starting v10 on GPUs 0-3"
echo "- $(ts) GPUs 0-3 (logs/launch_rtx.sh): rl_mate_rtx_shf (v10) starts after the rl_mate_nat_shf_s43 evaluation" >> $RL/PROGRESS.md
bash $RL/scripts/chain_v7.sh rl_mate_rtx_shf "0 1 2 3" "v10: re-textured natural-mesh groups" >> $RL/logs/chain_v7_rl_mate_rtx_shf.log 2>&1
echo "$(ts) done"

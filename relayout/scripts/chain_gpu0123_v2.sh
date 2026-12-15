#!/bin/bash
# GPUs 0-3 (replaces chain_gpu0123.sh, 2026-12-02 18:20): rl_app's texture-only appearance groups did not transfer to the
# new objects, so the shape-and-appearance run rl_shape starts right after rl_app's final evaluation; its evaluation
# (scripts/chain_after_rl_shape.sh) then hands over to logs/after_shape_next.sh (the R8 / R9 cells of the earlier models,
# B1 cells, re-test, then the rl_dec seed-43 training).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
echo "$(ts) $(hostname) waiting for the rl_app final evaluation"
while ! grep -q "done (run_cells exit" $RL/logs/after_rl_app.log 2>/dev/null; do sleep 60; done
echo "$(ts) starting rl_shape on GPUs 0-3"
GPUS=0,1,2,3 bash $RL/logs/launch_rl_shape.sh
sleep 120
bash $RL/scripts/chain_after_rl_shape.sh $RL/logs/after_shape_next.sh

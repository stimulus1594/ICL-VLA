#!/bin/bash
# Called by scripts/chain_gpu4567.sh at its end (GPUs 4-7 free): the rest of rl_app8_np's layout cells (held-out shift5,
# training tasks), the reports, then the rl_cpl seed-43 training (logs/launch_rl_cpl_s43_train.sh, the former content).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
C=""; for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5; do C="$C rl_app8_np:shift5:$T"; done
for T in libero_object:9 libero_object:4; do for P in none shift5 shift10 swap; do C="$C rl_app8_np:$P:$T"; done; done
CELLS="$C" GPUS="4 5 6 7" PER_GPU=3 bash $RL/scripts/run_cells.sh >> $RL/logs/run_cells_rl_app8_np_rest.log 2>&1
bash $RL/scripts/reports_r8r9.sh "rl_app8_np: held-out shift5 and training-task cells evaluated (auto: logs/launch_rl_cpl_s43.sh, $(hostname))"
# 2026-12-02 19:00 decision: rl_shape8 (shape-and-appearance groups, share 0.8) before the rl_cpl seed-43 run
# 2026-12-02 21:20 decision (PROGRESS.md): rl_same (same-shape groups, v4) instead of rl_shape8; the toy model says the
# share does not matter once every identity cue is re-drawn, and a kept cue blocks transfer at any share
GPUS=4,5,6,7 bash $RL/logs/launch_rl_same.sh
sleep 120
# 21:40: after rl_same is evaluated, logs/after_rl_same_next.sh decides between rl_same seed 43 and rl_cpl seed 43
bash $RL/scripts/chain_after_rl_same.sh $RL/logs/after_rl_same_next.sh

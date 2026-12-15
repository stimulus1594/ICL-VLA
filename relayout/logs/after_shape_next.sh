#!/bin/bash
# GPUs 0-3 after rl_shape has been trained and evaluated (scripts/chain_after_rl_shape.sh): the R9 / R8 cells of the
# earlier models (formerly run by chain_gpu0123.sh right after the rl_app evaluation), the reports, then
# logs/launch_rl_dec_s43.sh (b1n, b1l, the rest of rl_app_np, the CF* re-test, then the rl_dec seed-43 training).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
C1="$(bash $RL/scripts/novel_cells.sh b0 cf_a2 cf_a2_np rl_dec rl_dec_np rl_app rl_app_np)"
C2="$(bash $RL/scripts/l90_cells.sh b0 cf_a2 cf_a2_np rl_cpl rl_dec rl_app_np)"
CELLS="$C1" GPUS="0 1 2 3" PER_GPU=4 N=50 OUT=$RL/outputs/eval_novel LD=$RL/logs/eval_novel bash $RL/scripts/run_cells.sh
CELLS="$C2" GPUS="0 1 2 3" PER_GPU=4 N=20 OUT=$RL/outputs/eval_l90 LD=$RL/logs/eval_l90 bash $RL/scripts/run_cells.sh
bash $RL/scripts/reports_r8r9.sh "R8 / R9 cells of the earlier models evaluated (auto: logs/after_shape_next.sh, $(hostname))"
bash $RL/logs/launch_rl_dec_s43.sh

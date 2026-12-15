#!/bin/bash
# Called by scripts/chain_gpu0123.sh at its end (GPUs 0-3 free): first the B1 cells of R9 (b1n: B1 fine-tuned on each
# novel-object demonstration, scripts/b1_novel_train.sh), the reports, then the rl_dec seed-43 training
# (logs/launch_rl_dec_s43_train.sh, the former content of this file).
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
if [ -d $RL/outputs/checkpoints/b1_novel/N3/99/params ]; then
  CELLS="$(bash $RL/scripts/novel_cells.sh b1n)" GPUS="0 1 2 3" PER_GPU=3 N=50 OUT=$RL/outputs/eval_novel LD=$RL/logs/eval_novel \
    bash $RL/scripts/run_cells.sh >> $RL/logs/run_cells_novel_b1n.log 2>&1
  bash $RL/scripts/reports_r8r9.sh "R9 B1 (b1n) evaluated (auto: logs/launch_rl_dec_s43.sh, $(hostname))"
fi
if [ -d $RL/outputs/checkpoints/b1_novel/L54/99/params ]; then
  CELLS="$(bash $RL/scripts/l90_cells.sh b1l)" GPUS="0 1 2 3" PER_GPU=3 N=20 OUT=$RL/outputs/eval_l90 LD=$RL/logs/eval_l90 \
    bash $RL/scripts/run_cells.sh >> $RL/logs/run_cells_l90_b1l.log 2>&1
  bash $RL/scripts/reports_r8r9.sh "R8 B1 (b1l) evaluated (auto: logs/launch_rl_dec_s43.sh, $(hostname))"
fi
# the rest of rl_app_np's layout cells (held-out shift5, training tasks), so that its rows in the main table are complete
C=""; for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5; do C="$C rl_app_np:shift5:$T"; done
for T in libero_object:9 libero_object:4; do for P in none shift5 shift10 swap; do C="$C rl_app_np:$P:$T"; done; done
# test-retest: CF* (cf_a2, the same checkpoint and demonstration as in layout_test) on the held-out tasks, unperturbed
for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5; do C="$C cf_a2_retest:none:$T"; done
CELLS="$C" GPUS="0 1 2 3" PER_GPU=3 bash $RL/scripts/run_cells.sh >> $RL/logs/run_cells_rl_app_np_rest.log 2>&1
bash $RL/scripts/reports_r8r9.sh "rl_app_np: held-out shift5 and training-task cells evaluated (auto: logs/launch_rl_dec_s43.sh, $(hostname))"
bash $RL/logs/launch_rl_dec_s43_train.sh

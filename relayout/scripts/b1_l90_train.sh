#!/bin/bash
# B1 on the R8 LIBERO-90 tasks: b0/run/29999 fine-tuned for 100 steps (config b1_novel: b1_paper's recipe, checkpoints in
# relayout) on each task's test demonstration (data/l90_demos/task_90_XX/ep_demo); one GPU, sequential.
# usage: GPU=3 b1_l90_train.sh   -> outputs/checkpoints/b1_novel/L{46..54 without 51}/99
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
source $RL/env.sh
cd $RL/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
for T in 46 47 48 49 50 52 53 54; do
  [ -d $RL/outputs/checkpoints/b1_novel/L$T/99/params ] && continue
  echo "$(date -u '+%F %T') fine-tuning L$T on GPU ${GPU:-3}"
  CUDA_VISIBLE_DEVICES=${GPU:-3} python -m contextflow.train --config b1_novel --exp_name L$T \
    --init_params $CF_ROOT/outputs/checkpoints/b0/run/29999/params --b1_episode_dir $RL/data/l90_demos/task_90_$T/ep_demo \
    --overwrite > $RL/logs/train_b1_l90_L$T.log 2>&1
  echo "$(date -u '+%F %T') L$T exit $?"
done

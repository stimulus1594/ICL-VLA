#!/bin/bash
# B1 on the R9 novel-object tasks: b0/run/29999 fine-tuned for 100 steps (batch 2, lr 2.5e-6, config b1_novel = b1_paper
# with checkpoints in relayout) on each task's test demonstration (data/novel/task_novel_0X/ep_demo); one GPU, sequential.
# usage: GPU=3 b1_novel_train.sh   -> outputs/checkpoints/b1_novel/N{1,2,3}/99
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
source $RL/env.sh
cd $RL/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
for T in 1 2 3; do
  [ -d $RL/outputs/checkpoints/b1_novel/N$T/99/params ] && continue
  echo "$(date -u '+%F %T') fine-tuning N$T on GPU ${GPU:-3}"
  CUDA_VISIBLE_DEVICES=${GPU:-3} python -m contextflow.train --config b1_novel --exp_name N$T \
    --init_params $CF_ROOT/outputs/checkpoints/b0/run/29999/params --b1_episode_dir $RL/data/novel/task_novel_0$T/ep_demo \
    --overwrite > $RL/logs/train_b1_novel_N$T.log 2>&1
  echo "$(date -u '+%F %T') N$T exit $?"
done

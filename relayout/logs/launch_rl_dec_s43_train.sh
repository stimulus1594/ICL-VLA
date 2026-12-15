#!/bin/bash
# rl_dec, second training seed (43): same config and data as the seed-42 run; checkpoints outputs/checkpoints/rl_dec/s43; rerun to resume.
# Revised 2026-12-04 10:50 (PROGRESS.md 2026-12-04 10:50): the v7 run rl_mate_held_shf_sw trains on GPUs 0-3 first
# (scripts/chain_v7.sh), so this script waits until that run has been evaluated. It is called twice (at the end of
# logs/launch_rl_dec_s43.sh and as NEXT of the v7 chain); the lock directory makes the second call a no-op.
# The evaluation of rl_dec_s43 is done by the scripts/after_final.sh waiter started on 2026-12-02.
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
mkdir $RL/logs/launch_rl_dec_s43.lock 2>/dev/null || { echo "$(ts) rl_dec s43 launch already claimed; nothing to do"; exit 0; }
echo "$(ts) waiting for 'rl_mate_held_shf_sw evaluated' in logs/train_eval_rl_mate_held_shf_sw.log"
while ! grep -q "rl_mate_held_shf_sw evaluated" $RL/logs/train_eval_rl_mate_held_shf_sw.log 2>/dev/null; do sleep 300; done
echo "$(ts) launching rl_dec s43 on GPUs 0-3"
source $RL/env.sh
cd $RL/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid nohup python -m contextflow.train --config rl_dec --exp_name s43 --seed 43 --fsdp_devices 4 --resume >> $RL/logs/train_rl_dec_s43.log 2>&1 < /dev/null &
echo $! > $RL/logs/train_rl_dec_s43.pid

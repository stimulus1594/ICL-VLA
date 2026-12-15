#!/usr/bin/env bash
# after sft_s (pid $1): M2 evals (sft_s on every val file, sft_demo and sft_x on rollout val)
while kill -0 $1 2>/dev/null; do sleep 20; done
cd /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B
S=code/scripts
bash $S/eval_model.sh sft_s outputs/checkpoints/sft_s/final answer demo_gx_val_done demo_gx_val_sub branch_val_done rollout_val_done rollout_val_sub >> logs/m2/eval_sft_s.log 2>&1
bash $S/eval_model.sh sft_demo outputs/checkpoints/sft_demo/final answer rollout_val_done rollout_val_sub >> logs/m2/eval_sft_demo_rollout.log 2>&1
bash $S/eval_model.sh sft_x outputs/checkpoints/sft_x/final answer rollout_val_done rollout_val_sub >> logs/m2/eval_sft_x_rollout.log 2>&1
echo "$(date -u '+%F %T') evals done"

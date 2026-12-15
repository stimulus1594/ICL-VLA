#!/usr/bin/env bash
# wait for the sft_demo val eval (pid $1) to exit, then train sft_demo_full (full fine-tuning, M1 LoRA-vs-full decision)
while kill -0 $1 2>/dev/null; do sleep 20; done
cd /high_perf_store3/users/fuhu/zero-wam/vlm_critic/B
MASTER_PORT=29531 bash code/scripts/run_sft.sh sft_demo_full data/train_queries/sft_demo.jsonl --full --lr 1e-5 >> logs/m1/sft_demo_full.log 2>&1

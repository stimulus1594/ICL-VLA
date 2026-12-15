#!/bin/bash
# M5 (GOAL_train.md section 5): the queue driver on logs/queue_train.txt, at most 3 cells per GPU, cell logs in logs/train/eval
source /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/env.sh
cd /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/lib
python -m driver --queue /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/logs/queue_train.txt --per_gpu 3 --log_dir /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/logs/train/eval

#!/bin/bash
# Parallel ranged downloads from hf-mirror (code/scripts/dl_hf.py), pinned commits seen on 2026-12-07.
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/code/env_vlm.sh
export HF_HUB_OFFLINE=0
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
M=$VA_ROOT/models
dl() { echo "$(date -u '+%F %T') start $1@$2"; python $VC_CODE/scripts/dl_hf.py "$1" "$2" "$M/$3" --workers ${4:-32}; echo "$(date -u '+%F %T') exit $? $1"; }
dl Qwen/Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b Qwen3-VL-8B-Instruct 48
dl teetone/RoboReward-8B 3a185b4fce2b1253643105be1f234ae618b9732f RoboReward-8B 48
dl Philip-MIT/SOLE-R1-8B 4b322fbbff3a6b9815fc13b70803cdcb8884616b SOLE-R1-8B 48
dl robometer/Robometer-4B beef63bc914c5c189329d49c6d712d96d632aa34 Robometer-4B 48
dl Qwen/Qwen3-VL-4B-Instruct main Qwen3-VL-4B-Instruct 48
dl Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a Qwen3.5-9B 48
echo "$(date -u '+%F %T') all downloads finished"

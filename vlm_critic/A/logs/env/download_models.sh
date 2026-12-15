#!/bin/bash
# Download the zero-shot models from hf-mirror (GOAL.md 2: HF_ENDPOINT=https://hf-mirror.com, HF_HUB_OFFLINE=0 only here,
# no token) into vlm_critic/A/models/<name>, pinned to the commit seen on 2026-12-07, then sha256 of every file.
source /high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/code/env_vlm.sh
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
M=$VA_ROOT/models
dl() {  # repo revision name
  echo "$(date -u '+%F %T') start $1@$2 -> $M/$3"
  for a in 1 2 3; do
    hf download "$1" --revision "$2" --local-dir "$M/$3" --max-workers 8 > /dev/null 2>> $VA_ROOT/logs/env/download_$3.err && break
    echo "$(date -u '+%F %T') attempt $a failed for $1"; sleep 30
  done
  (cd "$M/$3" && find . -type f -not -path "./.cache/*" | sort | xargs sha256sum > "$M/$3.sha256")
  echo "$(date -u '+%F %T') done $1: $(du -sb "$M/$3" | cut -f1) bytes, $(wc -l < "$M/$3.sha256") files"
}
dl Qwen/Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b Qwen3-VL-8B-Instruct
dl teetone/RoboReward-8B 3a185b4fce2b1253643105be1f234ae618b9732f RoboReward-8B
dl Philip-MIT/SOLE-R1-8B 4b322fbbff3a6b9815fc13b70803cdcb8884616b SOLE-R1-8B
dl robometer/Robometer-4B beef63bc914c5c189329d49c6d712d96d632aa34 Robometer-4B
dl Qwen/Qwen3-VL-4B-Instruct main Qwen3-VL-4B-Instruct
dl Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a Qwen3.5-9B
echo "$(date -u '+%F %T') all downloads finished"

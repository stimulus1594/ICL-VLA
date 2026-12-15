#!/usr/bin/env bash
# M4 (GOAL.md 5, 8). After the freeze check (scripts/freeze.py --verify: HEAD is iv_m3, clean, every sha256 equal),
# the 2,680 test cells of outputs/cells/m4.json (scripts/make_cells.py m4; the VLA-0 check's 40 ran in M1) on 8 GPUs
# x 3 slots: one server per GPU holds R1, R2, R3 (step S of outputs/m3/freeze.json), the RD-Encoder and the VLM
# planner, with the frozen thresholds; then the cell check -> outputs/report/cells_check_m4.json.
#   setsid nohup bash scripts/m4.sh >> logs/m4/m4.log 2>&1 < /dev/null &
set -uo pipefail
IV=/high_perf_store3/users/fuhu/zero-wam/ici_vla
cd $IV
mkdir -p $IV/logs/m4
echo "[m4] $(date -u) freeze check"
python3 $IV/scripts/freeze.py --verify || { echo "[m4] freeze check failed: stop"; exit 5; }
read S T2 T3 < <(python3 -c "import json; f = json.load(open('$IV/outputs/m3/freeze.json')); print(f['steps'], f['thresholds']['r2'], f['thresholds']['r3'])")
P=$IV/outputs/policy
python3 $IV/scripts/make_cells.py m4 > $IV/outputs/cells/m4.json
echo "[m4] $(date -u) queue: S=$S, thresholds r2=$T2 r3=$T3"
python3 $IV/scripts/run_queue.py --cells $IV/outputs/cells/m4.json --gpus 0,1,2,3,4,5,6,7 --slots 3 --tag m4 \
  --policy r1=$P/r1/step_$S --policy r2=$P/r2/step_$S --policy r3=$P/r3/step_$S \
  --encoder $IV/outputs/retriever/round_1 --threshold 0.65 --model_threshold r2=$T2 --model_threshold r3=$T3 \
  --base_port 8300
echo "[m4] $(date -u) cell check"
python3 $IV/scripts/check_cells.py --cells $IV/outputs/cells/m4.json --out $IV/outputs/report/cells_check_m4.json \
  --expect_iv iv_m3 --checkpoint r1=$P/r1/step_$S --checkpoint r2=$P/r2/step_$S --checkpoint r3=$P/r3/step_$S \
  --threshold r2=$T2 --threshold r3=$T3
echo "[m4] $(date -u) done"

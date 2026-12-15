#!/usr/bin/env bash
# M3 (GOAL.md 4.4, 8): train R3 -> closed-loop val R3 -> train R1 -> val R1 -> train R2 -> val R2, all with the same
# S and batch; each model's val (8 training tasks x init states 40-44) runs right after its training on the 8 GPUs.
# A training run that stops without its final checkpoint is resumed at most twice (its resume checkpoint); a
# non-finite loss (outputs/policy/<run>/ALERT_nonfinite) stops the chain.
#   setsid nohup bash scripts/m3_chain.sh <S> >> logs/m3/chain.log 2>&1 < /dev/null &
set -uo pipefail
IV=/high_perf_store3/users/fuhu/zero-wam/ici_vla
S=$1
ENC=$IV/outputs/retriever/round_1
cd $IV
train() {  # kind
  local kind=$1
  for attempt in 1 2 3; do
    echo "[chain] $(date -u) train $kind attempt $attempt"
    bash $IV/scripts/train.sh $kind $S $kind --micro_batch 8 --resume_every 500
    if [ -f $IV/outputs/policy/$kind/ALERT_nonfinite ]; then echo "[chain] non-finite loss in $kind: stop"; exit 3; fi
    if [ -f $IV/outputs/policy/$kind/step_$S/model.safetensors.index.json ] || \
       [ -f $IV/outputs/policy/$kind/step_$S/model.safetensors ]; then return 0; fi
  done
  echo "[chain] $kind did not finish after 3 attempts: stop"; exit 4
}
val() {  # kind
  local kind=$1
  python3 $IV/scripts/make_cells.py val --models $kind > $IV/outputs/cells/val_$kind.json
  local extra=""
  [ $kind != r1 ] && extra="--encoder $ENC"
  echo "[chain] $(date -u) val $kind"
  python3 $IV/scripts/run_queue.py --cells $IV/outputs/cells/val_$kind.json --gpus 0,1,2,3,4,5,6,7 --slots 1 \
    --tag val_$kind --policy $kind=$IV/outputs/policy/$kind/step_$S $extra --threshold 0.65 \
    --base_port 8400
  python3 $IV/scripts/val_summary.py --models $kind --out $IV/outputs/m3/val_$kind.json
}
train r3
val r3
train r1
val r1
train r2
val r2
python3 $IV/scripts/val_summary.py --models r3,r1,r2 --out $IV/outputs/m3/val_summary.json
echo "[chain] $(date -u) M3 chain done"

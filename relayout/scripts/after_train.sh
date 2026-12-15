#!/bin/bash
# Wait until a training run has written checkpoint STEP and (for the final step) its process has exited, then run its
# evaluation cells (scripts/run_cells.sh) on the given GPUs and append a summary to PROGRESS.md.
# usage: after_train.sh MODEL STEP "GPUS" "CELLS-or-empty" TAG
#   MODEL rl_dec / rl_cpl; STEP 19999 (final) or 10000 (the kept intermediate checkpoint; evaluated as model MODEL_10000)
#   CELLS empty = the 22 cells of the model (held-out and training tasks x perturbations); plus, for rl_dec at the final
#   step, the demonstration controls rl_dec_c2 / rl_dec_c3 (held-out, none)
# Start: setsid nohup bash $RL/scripts/after_train.sh rl_dec 19999 "0 1 2 3" "" final >> $RL/logs/after_rl_dec.log 2>&1 < /dev/null &
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
M=$1; STEP=$2; GPUS_=$3; CELLS_=$4; TAG=$5
CK=$RL/outputs/checkpoints/$M/run/$STEP
ts() { date -u '+%F %T'; }
echo "$(ts) waiting for $CK"
while [ ! -d $CK/params ]; do sleep 120; done
if [ $STEP = 19999 ]; then
  pid=$(cat $RL/logs/train_$M.pid)
  while kill -0 $pid 2>/dev/null; do sleep 60; done
fi
sleep 60  # let the checkpoint finish writing
EM=$M; [ $STEP = 19999 ] || EM=${M}_$STEP
if [ -z "$CELLS_" ]; then
  CELLS_=""
  for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5 libero_object:9 libero_object:4; do
    S=${T%%:*}
    for P in none shift5 shift10 $([ $S = libero_object ] && echo swap); do CELLS_="$CELLS_ $EM:$P:$T"; done
  done
  if [ $M = rl_dec ] && [ $STEP = 19999 ]; then
    for C in rl_dec_c2 rl_dec_c3; do for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5; do
      CELLS_="$CELLS_ $C:none:$T"; done; done
  fi
fi
echo "$(ts) evaluating $EM: $(echo $CELLS_ | wc -w) cells on GPUs $GPUS_"
CELLS="$CELLS_" GPUS="$GPUS_" PER_GPU=${PER_GPU:-3} bash $RL/scripts/run_cells.sh
rc=$?
source $RL/env.sh
cd $RL/code
python -m relayout.report --models cf_a2,cf_a2_demo_siglip,vid_a_robot,b1,b0,replay_open,replay_state,rl_cpl,rl_dec,$EM \
  --out $RL/outputs/report/layout_tables.json --md $RL/outputs/report/LAYOUT.md > /dev/null 2>&1
{
  echo
  echo "## $(ts) $TAG: $EM evaluated (auto: scripts/after_train.sh, $(hostname))"
  echo "- checkpoint $CK; $(echo $CELLS_ | wc -w) cells, run_cells exit $rc; tables outputs/report/LAYOUT.md"
  python - <<EOF
import json
t = json.load(open("$RL/outputs/report/layout_tables.json"))["tables"]
for g in ("held", "train"):
    row = []
    for p in ("none", "shift5", "shift10", "swap"):
        a = t.get(f"$EM|{g}|{p}")
        if a:
            row.append(f"{p} {a['success']}/{a['n']}")
    if row:
        print(f"- {g}: " + ", ".join(row))
for c in ("rl_dec_c2", "rl_dec_c3"):
    a = t.get(f"{c}|held|none")
    if a and "$EM" == "rl_dec":
        print(f"- {c} held none {a['success']}/{a['n']}")
EOF
} >> $RL/PROGRESS.md
echo "$(ts) done"

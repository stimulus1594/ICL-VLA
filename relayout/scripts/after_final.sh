#!/bin/bash
# Wait until training run MODEL (experiment EXP, default run) has written its final checkpoint 19999 and its process has
# exited, evaluate CELLS on GPUS (scripts/run_cells.sh, PER_GPU from the environment, default 3), regenerate the report
# with every model (REPORT_MODELS overrides the list), append a summary of the evaluated models to PROGRESS.md, and then
# run the launch script NEXT if one is given (e.g. the next training run on the GPUs that just became free).
# A copy of after_train.sh for final checkpoints (after_train.sh is left as it is: a watcher was running it).
# usage: after_final.sh MODEL "GPUS" "CELLS" TAG [NEXT]
# Start: setsid nohup bash $RL/scripts/after_final.sh rl_app "0 1 2 3" "<cells>" "final" $RL/logs/launch_x.sh \
#          >> $RL/logs/after_rl_app.log 2>&1 < /dev/null &
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
M=$1; GPUS_=$2; CELLS_=$3; TAG=$4; NEXT=$5
EXP=${EXP:-run}
PIDF=${PIDF:-$RL/logs/train_$M.pid}
CK=$RL/outputs/checkpoints/$M/$EXP/19999
ALL_MODELS=cf_a2,cf_a2_demo_siglip,vid_a_robot,b1,b0,b0h,replay_open,replay_state,track_oracle,track_dino,rl_cpl,rl_dec,rl_dec_c2,rl_dec_c3,rl_dec_10000,rl_app_10000,rl_app,rl_app_np,rl_app_c2,rl_app_c3,rl_app8,rl_app8_np,rl_dec_s43,rl_cpl_s43,rl_app_s43,rl_app8_s43
REPORT_MODELS=${REPORT_MODELS:-$ALL_MODELS}
ts() { date -u '+%F %T'; }
echo "$(ts) $(hostname) waiting for $CK and the exit of pid $(cat $PIDF)"
while [ ! -d $CK/params ]; do sleep 120; done
pid=$(cat $PIDF)
while kill -0 $pid 2>/dev/null; do sleep 60; done
sleep 60  # let the checkpoint finish writing
echo "$(ts) evaluating: $(echo $CELLS_ | wc -w) cells on GPUs $GPUS_"
CELLS="$CELLS_" GPUS="$GPUS_" PER_GPU=${PER_GPU:-3} bash $RL/scripts/run_cells.sh
rc=$?
source $RL/env.sh
cd $RL/code
python -m relayout.report --models $REPORT_MODELS --out $RL/outputs/report/layout_tables.json \
  --md $RL/outputs/report/LAYOUT.md > /dev/null 2>&1
EVAL_MODELS=$(for c in $CELLS_; do echo ${c%%:*}; done | sort -u | tr '\n' ' ')
{
  echo
  echo "## $(ts) $TAG: $EVAL_MODELS evaluated (auto: scripts/after_final.sh, $(hostname))"
  echo "- checkpoint $CK; $(echo $CELLS_ | wc -w) cells, run_cells exit $rc; tables outputs/report/LAYOUT.md"
  python - <<EOF
import json
t = json.load(open("$RL/outputs/report/layout_tables.json"))["tables"]
for m in "$EVAL_MODELS".split():
    for g in ("held", "train"):
        row = []
        for p in ("none", "shift5", "shift10", "swap"):
            a = t.get(f"{m}|{g}|{p}")
            if a:
                row.append(f"{p} {a['success']}/{a['n']} ({', '.join(f'{k} {v}' for k, v in a['per_task'].items())})")
        if row:
            print(f"- {m} {g}: " + "; ".join(row))
EOF
} >> $RL/PROGRESS.md
echo "$(ts) done (run_cells exit $rc)"
if [ -n "$NEXT" ]; then
  echo "$(ts) $(hostname) starting $NEXT"
  bash $NEXT
fi

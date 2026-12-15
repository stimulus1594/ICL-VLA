#!/bin/bash
# Mid-training check: wait for checkpoint STEP of MODEL, evaluate the given cells (scripts/run_cells.sh) on the given GPUs,
# rewrite the layout report with every model (the list of scripts/reports_r8r9.sh plus the checked ones), and append a
# summary to PROGRESS.md. Unlike after_train.sh it never rewrites layout_tables.json with a subset of the models.
# usage: [PER_GPU=1] mid_check.sh MODEL STEP "GPUS" "CELLS" TITLE
# Start: setsid nohup bash $RL/scripts/mid_check.sh rl_same 10000 "4 5 6 7" "rl_same_10000:none:libero_object:7 ..." \
#          "rl_same 10k check" >> $RL/logs/mid_rl_same_10000.log 2>&1 < /dev/null &
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
M=$1; STEP=$2; GPUS_=$3; CELLS_=$4; TITLE=$5
CK=$RL/outputs/checkpoints/$M/run/$STEP
ts() { date -u '+%F %T'; }
echo "$(ts) $(hostname) waiting for $CK"
while [ ! -d $CK/params ]; do sleep 120; done
sleep 120  # let the checkpoint finish writing
echo "$(ts) evaluating $(echo $CELLS_ | wc -w) cells on GPUs $GPUS_"
CELLS="$CELLS_" GPUS="$GPUS_" PER_GPU=${PER_GPU:-1} bash $RL/scripts/run_cells.sh
rc=$?
EXTRA=$(for c in $CELLS_; do echo ${c%%:*}; done | sort -u | paste -sd, -)
ALL=$(grep -m1 '^ALL=' $RL/scripts/reports_r8r9.sh | cut -d= -f2)
source $RL/env.sh
cd $RL/code
python -m relayout.report --models $ALL,$EXTRA --out $RL/outputs/report/layout_tables.json \
  --md $RL/outputs/report/LAYOUT.md > /dev/null 2>&1
{
  echo
  echo "## $(ts) $TITLE (auto: scripts/mid_check.sh, $(hostname))"
  echo "- checkpoint $CK; $(echo $CELLS_ | wc -w) cells, run_cells exit $rc; tables outputs/report/LAYOUT.md"
  python - <<EOF
import json
t = json.load(open("$RL/outputs/report/layout_tables.json"))["tables"]
for m in "$EXTRA".split(","):
    for g in ("held", "train"):
        row = []
        for p in ("none", "shift5", "shift10", "swap"):
            a = t.get(f"{m}|{g}|{p}")
            if a:
                row.append(f"{p} {a['success']}/{a['n']} (" + ", ".join(f"{k} {v}" for k, v in a["per_task"].items()) + ")")
        if row:
            print(f"- {m} {g}: " + "; ".join(row))
EOF
  # per cell (relayout.report has no held-out row for models with only some of the four tasks): success and first grasps
  python -m relayout.grasps --models $EXTRA --tasks O1,O2,S1,S2,TO1,TO2 --perturbs none,shift10,swap 2>/dev/null | sed 's/^/- /'
} >> $RL/PROGRESS.md
echo "$(ts) done"

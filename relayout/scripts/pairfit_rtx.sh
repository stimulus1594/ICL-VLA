#!/bin/bash
# Offline fit (relayout.pairfit) on the v10 re-textured natural-mesh groups (data/relayout_natretex_v1, ids 400-439) and,
# for comparison, on v9's natural-look groups (data/relayout_natmate_v1), for models trained without the re-textured
# groups (PROGRESS.md 2026-12-05 13:25): do policies that match in their own groups already find the target in natural
# meshes with looks they never saw? Shuffled-scene groups as in training (data/relayout_shuffle_v1, instruction kept).
# usage: GPU=4 pairfit_rtx.sh "NAME:CONFIG:CHECKPOINT ..."   results outputs/report/pairfit_rtx/<NAME>.json and
#        outputs/report/pairfit_nat/<NAME>.json (skipped if present)
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
source $RL/env.sh
cd $RL/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 CUDA_VISIBLE_DEVICES=${GPU:-4}
mkdir -p $RL/outputs/report/pairfit_rtx $RL/outputs/report/pairfit_nat
ts() { date -u '+%F %T'; }
for spec in $1; do
  IFS=: read -r NAME CFG CK <<< "$spec"
  for KIND in rtx nat; do
    APP=$RL/data/relayout_natretex_v1; [ $KIND = nat ] && APP=$RL/data/relayout_natmate_v1
    OUTF=$RL/outputs/report/pairfit_$KIND/$NAME.json
    [ -f $OUTF ] && { echo "$(ts) $OUTF exists"; continue; }
    echo "$(ts) $NAME ($CFG, $CK) on $APP"
    python -m relayout.pairfit --config $CFG --checkpoint $CK --out $OUTF --shuffled_prompt task \
      --app_dir $APP --shf_dir $RL/data/relayout_shuffle_v1 2>&1 | grep -E "^(identity|shuffled)\|"
  done
done
echo "$(ts) done"

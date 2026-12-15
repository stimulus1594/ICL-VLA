#!/bin/bash
# GPUs 4-7 after rl_same's evaluation (scripts/chain_after_rl_same.sh). Revised 2026-12-03 07:10 (PROGRESS.md 07:10;
# earlier versions .v1-.v3): if rl_same transfers to the held-out Object tasks (O1+O2 unperturbed >= 25/100 with or
# without instruction), train its second seed and then rl_cpl's seed 43 as before. Otherwise train rl_mate_held (the
# lenient spot-mate groups without shuffled scenes): the ablation of the shuffled scenes of rl_mate_held_shf (GPUs 0-3);
# in the two-dimensional model task-specific scenes do not block transfer once every identity cue is re-drawn
# (toy/runs/tsmix0.4_*: 99-100%), while in LIBERO the decoupled policies read the task from the scene (probe). Then
# rl_cpl's seed 43.
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
ts() { date -u '+%F %T'; }
bash $RL/scripts/reports_r8r9.sh "rl_same: reports regenerated before the decision (auto: logs/after_rl_same_next.sh, $(hostname))"
source $RL/env.sh
OK=$(python - <<PY
import json
t = json.load(open("$RL/outputs/report/layout_tables.json"))["tables"]
best = 0
for m in ("rl_same", "rl_same_np"):
    a = t.get(f"{m}|held|none")
    if a:
        best = max(best, a["per_task"].get("O1", 0) + a["per_task"].get("O2", 0))
print(1 if best >= 25 else 0, best)
PY
)
TOY=$(python - <<PY
import glob, json
def mean(pat):
    v = []
    for f in glob.glob("$RL/toy/runs/" + pat):
        try:
            v.append(json.load(open(f))["evals"][-1]["held_tasks/none"]["success"])
        except Exception:
            pass
    return (sum(v) / len(v), len(v)) if v else (None, 0)
blk, nb = mean("tsmix0.4_s*_10k.json")
fix, nf = max([mean("tsmix0.4_shuf1.0_s*_10k.json"), mean("tsmix0.4_shuf0.4_s*_10k.json")], key=lambda x: -1 if x[0] is None else x[0])
scene = blk is not None and fix is not None and blk < 0.5 and fix >= 0.8
print(1 if scene else 0, f"tsmix0.4 {blk} (n={nb}), best shuffled {fix} (n={nf})")
PY
)
echo "$(ts) rl_same O1+O2 unperturbed (best of with / without instruction): ${OK#* }/100 -> transfer=${OK%% *}; toy: ${TOY#* } -> scene=${TOY%% *}"
if [ "${OK%% *}" = 1 ]; then
  echo "- $(ts) decision after rl_same (logs/after_rl_same_next.sh): O1+O2 unperturbed best ${OK#* }/100 -> rl_same seed 43 next, then rl_cpl seed 43" >> $RL/PROGRESS.md
  cells22() { M=$1; C=""; for P in none shift10 shift5; do for T in libero_spatial:3 libero_spatial:8 libero_object:7 libero_object:5; do C="$C $M:$P:$T"; done; [ $P = shift10 ] && C="$C $M:swap:libero_object:7 $M:swap:libero_object:5"; done; for T in libero_object:9 libero_object:4; do for P in none shift5 shift10 swap; do C="$C $M:$P:$T"; done; done; echo $C; }
  GPUS=4,5,6,7 bash $RL/logs/launch_rl_same_s43.sh
  sleep 120
  ALL=$(grep -m1 '^ALL=' $RL/scripts/reports_r8r9.sh | cut -d= -f2)
  REPORT_MODELS=$ALL EXP=s43 PIDF=$RL/logs/train_rl_same_s43.pid PER_GPU=4 bash $RL/scripts/after_final.sh rl_same "4 5 6 7" \
    "$(cells22 rl_same_s43_np) $(cells22 rl_same_s43)" "final (rl_same seed 43, with and without instruction)" \
    $RL/logs/launch_rl_cpl_s43_train.sh >> $RL/logs/after_rl_same_s43.log 2>&1
else
  NEXTRUN=rl_mate_held
  echo "- $(ts) decision after rl_same (logs/after_rl_same_next.sh): O1+O2 unperturbed best ${OK#* }/100; toy ${TOY#* } -> $NEXTRUN next (GPUs 4-7), then rl_cpl seed 43" >> $RL/PROGRESS.md
  bash $RL/scripts/train_eval.sh $NEXTRUN run - "4 5 6 7" $RL/logs/launch_rl_cpl_s43_train.sh >> $RL/logs/train_eval_$NEXTRUN.log 2>&1
fi

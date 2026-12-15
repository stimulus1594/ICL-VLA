#!/bin/bash
# Regenerate the layout report (all models), the R8 and R9 reports, and append a summary to PROGRESS.md.
# usage: reports_r8r9.sh "TITLE"
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
TITLE=$1
source $RL/env.sh
cd $RL/code
ALL=cf_a2,cf_a2_retest,cf_a2_np,cf_a2_demo_siglip,vid_a_robot,b1,b0,b0h,replay_open,replay_state,track_oracle,track_dino,rl_cpl,rl_dec,rl_dec_np,rl_dec_c2,rl_dec_c3,rl_dec_10000,rl_app_10000,rl_app_np_10000,rl_app,rl_app_np,rl_app_c2,rl_app_c3,rl_app8,rl_app8_np,rl_shape,rl_shape_np,rl_shape8,rl_shape8_np,rl_same,rl_same_np,rl_shape_10000,rl_shape_np_10000,rl_same_10000,rl_same_np_10000,rl_dec_s43,rl_cpl_s43,rl_same_s43,rl_same_s43_np,rl_shape_s43,rl_shape_s43_np,rl_same8,rl_same8_np,rl_mate_held_shf_10000,rl_mate_held_shf_np_10000,rl_mate_held_shf_sw_10000,rl_mate_held_shf_sw_np_10000,rl_mate_nat_shf_10000,rl_mate_nat_shf_np_10000,rl_mate_rtx_shf_10000,rl_mate_rtx_shf_np_10000
EXTRA=$(paste -sd, $RL/outputs/report/extra_models.txt 2>/dev/null)  # models registered by scripts/train_eval.sh
[ -n "$EXTRA" ] && ALL=$ALL,$EXTRA
python -m relayout.report --models $ALL --out $RL/outputs/report/layout_tables.json --md $RL/outputs/report/LAYOUT.md > /dev/null 2>&1
M89=replay_open,b0,b1n,b1l,cf_a2,cf_a2_np,rl_cpl,rl_dec,rl_dec_np,rl_app,rl_app_np,rl_app8,rl_app8_np,rl_shape,rl_shape_np,rl_shape8,rl_shape8_np,rl_same,rl_same_np,rl_same8,rl_same8_np
[ -n "$EXTRA" ] && M89=$M89,$EXTRA
python -m relayout.report_l90 --models $M89 --out $RL/outputs/report/l90_tables.json --md $RL/outputs/report/L90.md > /dev/null 2>&1
python -m relayout.report_l90 --suite libero_novel --models $M89 --out $RL/outputs/report/novel_tables.json \
  --md $RL/outputs/report/NOVEL.md > /dev/null 2>&1
{
  echo
  echo "## $(date -u '+%F %T') $TITLE"
  echo "- tables: outputs/report/LAYOUT.md, L90.md (R8), NOVEL.md (R9)"
  python - <<PY
import json
for name, f in (("R9 novel", "novel_tables.json"), ("R8 LIBERO-90", "l90_tables.json")):
    t = json.load(open(f"$RL/outputs/report/{f}"))["tables"]
    for m in "$M89".split(","):
        row = [f"{p} {t[f'{m}|all|{p}']['success']}/{t[f'{m}|all|{p}']['n']}" for p in ("none", "shift5", "shift10", "swap") if f"{m}|all|{p}" in t]
        if row:
            print(f"- {name}, {m}: " + ", ".join(row))
t = json.load(open("$RL/outputs/report/layout_tables.json"))["tables"]
for m in ["cf_a2_np", "rl_dec_np", "rl_app", "rl_app_np", "rl_app8", "rl_app8_np", "rl_shape", "rl_shape_np", "rl_same", "rl_same_np"] + [x for x in "$EXTRA".split(",") if x]:
    for g in ("held", "train"):
        row = [f"{p} {t[f'{m}|{g}|{p}']['success']}/{t[f'{m}|{g}|{p}']['n']}" for p in ("none", "shift5", "shift10", "swap") if f"{m}|{g}|{p}" in t]
        if row:
            print(f"- layout {g}, {m}: " + ", ".join(row))
PY
} >> $RL/PROGRESS.md

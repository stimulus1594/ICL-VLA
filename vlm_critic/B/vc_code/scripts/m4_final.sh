#!/bin/bash
# M4 (GOAL.md 4.5, 7, 8 A-M4): every method's metrics recomputed with the vc version named in DONE_A.json (HEAD must be
# exactly that tag, clean), the unit tests once at that version, then REPORT_A.md / REPORT_A_inline.md / numbers_a.json
# and DONE_A.json. Only scores are recomputed (vc.score on the saved predictions); no model is run.
# usage: m4_final.sh TAG
set -u
TAG=$1
VA=/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A
source $VA/env.sh
cd $VA/code
ts() { date -u '+%F %T'; }
mkdir -p $VA/outputs/m4 $VA/logs/m4
if [ -n "$(git status --porcelain --untracked-files=no)" ] || [ "$(git describe --tags --exact-match 2>/dev/null)" != "$TAG" ]; then
  echo "$(ts) HEAD is not exactly $TAG with a clean tree: stop"; exit 1
fi
echo "$(ts) m4 start at $TAG ($(git rev-parse HEAD))"
python -m pytest -p no:cacheprovider -q tests/ > $VA/outputs/m4/pytest_$TAG.log 2>&1
echo "$(ts) pytest exit $? ($(tail -1 $VA/outputs/m4/pytest_$TAG.log))"
METHODS="critic critic@head critic_s2k value_dgac value_dgac@head progress_reg siglip_cos time zs_qwen3vl8b zs_qwen3vl8b_cot zs_roboreward zs_sole zs_robometer zs_robometer@progress zs_qwen35_9b zs_gvl"
pids=()
for m in $METHODS; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python scripts/score_all.py --methods $m > $VA/logs/m4/score_$m.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "$(ts) scoring done (any failure: $rc)"
python - "$TAG" <<'EOF'
import json, os, sys
tag = sys.argv[1]
d = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A/outputs/metrics"
for f in sorted(os.listdir(d)):
    v = json.load(open(f"{d}/{f}")).get("vc_version")
    print(f, v, "ok" if v == tag else "NOT AT TAG")
EOF
python scripts/make_report_a.py > $VA/logs/m4/report.log 2>&1
echo "$(ts) report exit $? ($(tail -1 $VA/logs/m4/report.log | cut -c1-120))"
python scripts/write_done_a.py --tag $TAG > $VA/logs/m4/done_a.log 2>&1
echo "$(ts) DONE_A exit $? ($(tail -1 $VA/logs/m4/done_a.log | cut -c1-200))"

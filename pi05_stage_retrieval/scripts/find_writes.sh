#!/bin/bash
# Milestone write check (GOAL.md section 2; copied from ctx_index/scripts/find_writes.sh, roots changed): files under
# the read-only places that are newer than a time stamp file. usage: find_writes.sh STAMP OUT
STAMP=$1; OUT=$2
ZW=/high_perf_store3/users/fuhu/zero-wam
H=/high_perf_store3/users/fuhu
PLACES="$ZW/contextflow_pi05 $ZW/ctx_index $ZW/ici_vla $ZW/relayout $ZW/layout_test $ZW/embodied_icl $ZW/icl
$ZW/cf_official $ZW/demo_swap $ZW/vlm_critic $ZW/critic $ZW/reports $ZW/paper_icml2027 $ZW/conda_envs
/high_perf_store3/evad-autolabeling/fuhu/shared $H/.cache $H/.nv $H/.triton /tmp"
: > $OUT
echo "stamp $STAMP $(stat -c %y $STAMP), host $(hostname), checked $(date -u '+%F %T')" >> $OUT
for P in $PLACES; do
  [ -e $P ] || { echo "== $P (absent)" >> $OUT; continue; }
  T=$(mktemp -p /high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval/.cache/tmp)
  find $P -newer $STAMP 2>/dev/null > $T
  echo "== $P: $(wc -l < $T) newer" >> $OUT
  head -200 $T >> $OUT
  rm -f $T
done
echo "done $(date -u '+%F %T')" >> $OUT

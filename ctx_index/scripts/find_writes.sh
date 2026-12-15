#!/bin/bash
# Milestone write check (GOAL.md section 2): files and directories under the read-only places that are newer than the
# milestone's time stamp file. usage: find_writes.sh STAMP OUT
#   STAMP  e.g. ctx_index/.stamps/m0_start (touched when the milestone started)
#   OUT    text file: one section per place, the newer paths (at most 200 listed per place) and their count
# Start: setsid nohup bash $CI/scripts/find_writes.sh $CI/.stamps/m0_start $CI/logs/m0/find_writes.txt >> $CI/logs/m0/find_writes.log 2>&1 < /dev/null &
STAMP=$1; OUT=$2
ZW=/high_perf_store3/users/fuhu/zero-wam
H=/high_perf_store3/users/fuhu
PLACES="$ZW/contextflow_pi05 $ZW/relayout $ZW/layout_test $ZW/cf_official $ZW/demo_swap $ZW/vlm_critic $ZW/icl
$ZW/embodied_icl $ZW/critic $ZW/ici_vla $ZW/reports $ZW/paper_icml2027 $ZW/conda_envs
/high_perf_store3/evad-autolabeling/fuhu/shared $H/.cache $H/.nv $H/.triton /tmp"
: > $OUT
echo "stamp $STAMP $(stat -c %y $STAMP), host $(hostname), checked $(date -u '+%F %T')" >> $OUT
for P in $PLACES; do
  [ -e $P ] || { echo "== $P (absent)" >> $OUT; continue; }
  T=$(mktemp -p /high_perf_store3/users/fuhu/zero-wam/ctx_index/.cache/tmp)
  find $P -newer $STAMP 2>/dev/null > $T
  echo "== $P: $(wc -l < $T) newer" >> $OUT
  head -200 $T >> $OUT
  rm -f $T
done
echo "done $(date -u '+%F %T')" >> $OUT

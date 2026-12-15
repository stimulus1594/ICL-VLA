#!/bin/bash
# list "relative_path<TAB>size<TAB>type" of both trees, per top-level entry, then sort (read-only on the sources)
A=/high_perf_store3/users/fuhu/shared
B=/high_perf_store3/evad-autolabeling/fuhu/shared
OUT=/high_perf_store3/users/fuhu/zero-wam/reports/shared_migration_check_20261208/lists
export LC_ALL=C
for side in A B; do
  root=${!side}
  for e in datasets libero libero_recovery models packages; do
    ( find "$root/$e" -printf '%P\t%s\t%y\n' 2>>$OUT/err_${side}.log | sort > $OUT/${side}_${e}.tsv; echo "$(date -u +%T) done $side $e $(wc -l < $OUT/${side}_${e}.tsv)" >> $OUT/progress.log ) &
  done
done
wait
echo "$(date -u +%T) all done" >> $OUT/progress.log

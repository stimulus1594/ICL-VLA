#!/bin/bash
# md5 of every file of the critical subtrees on both sides (read-only), one line per file: relpath md5_A md5_B
A=/high_perf_store3/users/fuhu/shared
B=/high_perf_store3/evad-autolabeling/fuhu/shared
OUT=/high_perf_store3/users/fuhu/zero-wam/reports/shared_migration_check_20261208/hash
mkdir -p $OUT
export LC_ALL=C A B
for e in libero/LIBERO models/pi05_base models/pi05_libero models/paligemma_tokenizer datasets/libero_original_hdf5 datasets/libero_lerobot; do
  find "$A/$e" -type f -not -path '*/__pycache__/*' -printf '%P\n' | sed "s#^#$e/#" 
done > $OUT/files.txt
echo "$(date -u +%T) files $(wc -l < $OUT/files.txt)" >> $OUT/progress.log
one() { a=$(md5sum "$A/$1" 2>/dev/null | cut -d' ' -f1); b=$(md5sum "$B/$1" 2>/dev/null | cut -d' ' -f1); printf '%s\t%s\t%s\n' "$1" "${a:-MISSING}" "${b:-MISSING}"; }
export -f one
xargs -a $OUT/files.txt -d '\n' -P 24 -I{} bash -c 'one "$@"' _ {} > $OUT/md5.tsv
echo "$(date -u +%T) done $(wc -l < $OUT/md5.tsv)" >> $OUT/progress.log

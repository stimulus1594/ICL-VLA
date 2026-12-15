#!/usr/bin/env bash
# One-shot scan of every running process of this task (command line mentions ici_vla, plus its children): the paths
# in /proc/<pid>/maps and /proc/<pid>/fd under the old /high_perf_store3/users/fuhu/shared or under
# /high_perf_store3/users/fuhu/.cache (the old LeRobot symlink lives there). Expected: none.
#   bash scripts/proc_scan.sh >> logs/m1/proc_files_check.txt
set -uo pipefail
OLD=/high_perf_store3/users/fuhu/shared
HOMECACHE=/high_perf_store3/users/fuhu/.cache
pids=$(pgrep -f ici_vla)
for p in $pids; do pids="$pids $(pgrep -P $p)"; done
pids=$(echo $pids | tr ' ' '\n' | sort -un | grep -v "^$$\$")
n=0; o=0; c=0
for p in $pids; do
  [ -d /proc/$p ] || continue
  paths=$({ awk '{print $6}' /proc/$p/maps 2>/dev/null; ls -l /proc/$p/fd 2>/dev/null | awk '{print $NF}'; } | grep "^/" | sort -u)
  po=$(echo "$paths" | grep -c "^$OLD/" || true); pc=$(echo "$paths" | grep -c "^$HOMECACHE/" || true)
  n=$((n + 1)); o=$((o + po)); c=$((c + pc))
  [ $((po + pc)) -gt 0 ] && echo "  pid $p ($(tr '\0' ' ' < /proc/$p/cmdline | head -c 100)): old shared $po, home cache $pc"
done
echo "== $(date -u) scan of $n running ici_vla processes: paths under $OLD: $o; under $HOMECACHE: $c"

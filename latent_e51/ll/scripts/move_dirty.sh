#!/bin/bash
# Move every result whose libero_latent_version is not latent_m1 to outputs/eval_dirty/ (same relative path), so that
# the driver runs the cell again at latent_m1. Used once, for the cells started 09:57-10:12 on 2026-12-02 while
# lib/latent_report.py (report code, not imported by the runner) was modified in the working tree. Loops until no
# process started with the dirty tree is left (their logs say "libero_latent latent_m1-dirty").
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"  # this repository's env.sh (LL_ROOT)
LL=$LL_ROOT
while true; do
  for f in $(grep -l '"libero_latent_version": "latent_m1-dirty"' $LL/outputs/eval/*/*/*/task_*.json 2>/dev/null); do
    r=${f#$LL/outputs/eval/}
    mkdir -p "$(dirname "$LL/outputs/eval_dirty/$r")"
    mv "$f" "$LL/outputs/eval_dirty/$r"
    echo "$(date -u '+%F %T') moved $r"
  done
  n=$(ps -eo cmd | grep "python -m multi_attempt" | grep -v grep | wc -l)
  left=0
  for pid in $(pgrep -f "python -m multi_attempt"); do
    tr '\0' ' ' < /proc/$pid/environ 2>/dev/null | grep -q . || continue
    started=$(ps -o lstart= -p $pid 2>/dev/null)
    [ -n "$started" ] && [ $(date -d "$started" +%s) -lt $(date -d "2026-12-02 10:12:24" +%s) ] && left=$((left + 1))
  done
  echo "$(date -u '+%F %T') multi_attempt processes $n, started before 10:12:24: $left"
  [ $left -eq 0 ] && ! grep -q '"libero_latent_version": "latent_m1-dirty"' $LL/outputs/eval/*/*/*/task_*.json 2>/dev/null && break
  sleep 60
done
echo "$(date -u '+%F %T') done"

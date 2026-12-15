#!/bin/bash
# Wait until LOGFILE has at least N lines matching PATTERN, then run a launch script (e.g. start a training run once an
# evaluation driver has finished).   usage: start_after_log.sh LOGFILE PATTERN N LAUNCH_SCRIPT
LOG=$1; PAT=$2; N=$3; L=$4
count() { local c; c=$(grep -c -- "$PAT" "$LOG" 2>/dev/null); echo "${c:-0}"; }
while [ "$(count)" -lt "$N" ]; do sleep 60; done
sleep 30
echo "$(date -u '+%F %T') $(hostname) starting $L"
bash $L

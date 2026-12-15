#!/bin/bash
# Wait until the training process in PIDFILE has exited (and its final checkpoint exists), then run a launch script.
# usage: start_after.sh PIDFILE CKPT_DIR LAUNCH_SCRIPT
PIDFILE=$1; CK=$2; L=$3
pid=$(cat $PIDFILE)
while kill -0 $pid 2>/dev/null; do sleep 60; done
while [ ! -d $CK/params ]; do sleep 60; done
sleep 30
echo "$(date -u '+%F %T') $(hostname) starting $L"
bash $L

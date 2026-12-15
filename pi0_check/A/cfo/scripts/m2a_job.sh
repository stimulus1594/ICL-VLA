#!/bin/bash
# One M2a job (GOAL.md 4.1): the official server (serve_official.py --official = code_official/scripts/serve_policy.py
# with policy_local_files_only=True) for RUN on GPU G, port 8100 + 10 G + SLOT, and the official client
# main_incontext.py (lib/m2a_client.py: runpy, colour fix or not, first 5 videos per task kept) against it.
#   NAME  <run>_<render>[_repeat], render colorspace_linear | default
#   IDX   all (the suite's held-out tasks, as the README command) or k (--unseen-task-index k)
# usage: m2a_job.sh NAME SUITE IDX GPU SLOT NUM_TRIALS OUT_ROOT LOG_DIR
#   results OUT_ROOT/NAME/<suite>.json (IDX all) or <suite>_unseen<k>.json, + .episodes.json, server log
#   OUT_ROOT/NAME/server_<suite>[_unseen<k>].log, videos OUT_ROOT/NAME/videos/<suite>/, client log LOG_DIR/m2a_...log
NAME=$1; SUITE=$2; IDX=$3; G=$4; SLOT=$5; N=$6; OUT=$7; LD=$8
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
MEMFRAC=${MEMFRAC:-0.25}
RUN=${NAME%%_*}; REST=${NAME#*_}; R=${REST%_repeat}
case $R in colorspace_linear|default) ;; *) echo "bad render in $NAME" >&2; exit 2 ;; esac
case $RUN in run1|run2|run3) ;; *) echo "bad run in $NAME" >&2; exit 2 ;; esac
if [ "$IDX" = all ]; then BASE=$SUITE; EXTRA=(); else BASE=${SUITE}_unseen$IDX; EXTRA=(--unseen-task-index $IDX); fi
PORT=$((8100 + 10 * G + SLOT))
D=$OUT/$NAME
mkdir -p $D/videos/$BASE $LD
SLOG=$D/server_$BASE.log; CLOG=$LD/m2a_${NAME}_$BASE.log
echo "$(date -u '+%F %T') $(hostname) start m2a $NAME $BASE on GPU $G port $PORT, CO $(git -C $CO describe --tags --always --dirty)" | tee -a $CLOG >> $SLOG
( source $CO/env_server.sh; mkdir -p $CO/.cache/tmp/srv_$PORT; cd $CO/.cache/tmp/srv_$PORT
  export PYTHONPATH=$CO/lib:$PYTHONPATH
  XLA_PYTHON_CLIENT_MEM_FRACTION=$MEMFRAC CUDA_VISIBLE_DEVICES=$G exec $SERVER_PY -m serve_official --run $RUN --port $PORT --official ) >> $SLOG 2>&1 &
SPID=$!
# the official server logs "Creating server" right before serving
for i in $(seq 1 240); do
  grep -q "Creating server" $SLOG && break
  kill -0 $SPID 2>/dev/null || { echo "$(date -u '+%F %T') server exited before serving" >> $CLOG; exit 3; }
  sleep 5
done
grep -q "Creating server" $SLOG || { echo "$(date -u '+%F %T') server not ready after 20 min" >> $CLOG; kill $SPID; exit 3; }
sleep 5
( source $CO/env_official_client.sh; mkdir -p $CO/.cache/tmp/cli_$PORT; cd $CO/.cache/tmp/cli_$PORT
  CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G exec python -m m2a_client --render $R --keep_videos 5 -- \
    --host 127.0.0.1 --port $PORT --task-suite-name $SUITE --num-trials-per-task $N "${EXTRA[@]}" \
    --results-out-path $D/$BASE.json --video-out-path $D/videos/$BASE ) >> $CLOG 2>&1
rc=$?
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "$(date -u '+%F %T') exit $rc" | tee -a $SLOG >> $CLOG
exit $rc

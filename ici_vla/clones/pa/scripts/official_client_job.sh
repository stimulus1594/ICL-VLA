#!/bin/bash
# One official-client job (pi0_check GOAL.md 3.6): a lib/pc_serve.py server for MODEL at STEP on GPU G, port
# 8600 + 10 G + SLOT, and the official client code_official/examples/libero/main.py (lib/pc_official_client.py: runpy,
# colour fix, first 5 videos per task kept) for the whole SUITE (all 10 tasks x NUM_TRIALS). Written after
# $PA/cfo/scripts/m2a_job.sh (cf_official official_m1).
# usage: official_client_job.sh MODEL STEP SUITE GPU SLOT NUM_TRIALS OUT_ROOT LOG_DIR
#   results OUT_ROOT/MODEL/SUITE.json + SUITE.episodes.json, server log OUT_ROOT/MODEL/server_SUITE.log,
#   videos OUT_ROOT/MODEL/videos/SUITE/, client log LOG_DIR/official_client_MODEL_SUITE.log
MODEL=$1; STEP=$2; SUITE=$3; G=$4; SLOT=$5; N=$6; OUT=$7; LD=$8
PA=/high_perf_store3/users/fuhu/zero-wam/pi0_check/A
MEMFRAC=${MEMFRAC:-0.25}; EXP=${EXP:-run}
case $MODEL in a32|a40) ;; *) echo "unknown model $MODEL" >&2; exit 2 ;; esac
CKPT=$PA/checkpoints/pc_$MODEL/$EXP/$STEP
[ -d $CKPT/params ] || { echo "no checkpoint $CKPT" >&2; exit 2; }
PORT=$((8600 + 10 * G + SLOT))
D=$OUT/$MODEL
mkdir -p $D/videos/$SUITE $LD
SLOG=$D/server_$SUITE.log; CLOG=$LD/official_client_${MODEL}_$SUITE.log
echo "$(date -u '+%F %T') $(hostname) start official client $MODEL $STEP $SUITE on GPU $G port $PORT (checkpoint $CKPT), PA $(git -C $PA describe --tags --always --dirty)" | tee -a $CLOG >> $SLOG
( source $PA/env_server.sh; mkdir -p $PA/.cache/tmp/srv_$PORT; cd $PA/.cache/tmp/srv_$PORT
  XLA_PYTHON_CLIENT_MEM_FRACTION=$MEMFRAC CUDA_VISIBLE_DEVICES=$G exec $SERVER_PY -m pc_serve --config pc_$MODEL \
    --checkpoint $CKPT --port $PORT ) >> $SLOG 2>&1 &
SPID=$!
for i in $(seq 1 240); do
  grep -q "\[pc_serve\] serving" $SLOG && break
  kill -0 $SPID 2>/dev/null || { echo "$(date -u '+%F %T') server exited before serving" >> $CLOG; exit 3; }
  sleep 5
done
grep -q "\[pc_serve\] serving" $SLOG || { echo "$(date -u '+%F %T') server not ready after 20 min" >> $CLOG; kill $SPID; exit 3; }
( source $PA/env_official_client.sh; mkdir -p $PA/.cache/tmp/cli_$PORT; cd $PA/.cache/tmp/cli_$PORT
  CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G exec python -m pc_official_client --render colorspace_linear \
    --keep_videos 5 -- --args.host 127.0.0.1 --args.port $PORT --args.task-suite-name $SUITE \
    --args.num-trials-per-task $N --args.seed 7 --args.results-out-path $D/$SUITE.json \
    --args.video-out-path $D/videos/$SUITE ) >> $CLOG 2>&1
rc=$?
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "$(date -u '+%F %T') exit $rc" | tee -a $SLOG >> $CLOG
exit $rc

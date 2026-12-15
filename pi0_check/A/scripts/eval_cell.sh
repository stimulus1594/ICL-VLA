#!/bin/bash
# One closed-loop cell of the A evaluation (pi0_check GOAL.md 3.6, 5): a fresh lib/pc_serve.py server for MODEL at
# checkpoint STEP on GPU G, port 8600 + 10 G + SLOT, and one lib/pc_eval.py client against it (our evaluation loop,
# layout_eval --perturb none, colour fix, 50 trials = init states 0-49, seed 7, replan 5); the server is stopped
# when the client exits. Written after $PA/cfo/scripts/eval_cell.sh (cf_official official_m1).
# usage: eval_cell.sh MODEL STEP INSTR SUITE TASK_ID GPU SLOT NUM_TRIALS OUT_ROOT LOG_DIR
#   MODEL a32 | a40, STEP 10000 | 20000 | 29999 (checkpoint $PA/checkpoints/pc_MODEL/$EXP/STEP, EXP default run),
#   INSTR true | butter | empty
#   result OUT_ROOT/MODEL/STEP/INSTR/SUITE/task_XX.json (+ task_XX.layout.json, videos/);
#   logs LOG_DIR/MODEL_STEP_INSTR_SUITE_XX.{client,server}.log
MODEL=$1; STEP=$2; INSTR=$3; SUITE=$4; TID=$5; G=$6; SLOT=$7; N=$8; OUT=$9; LD=${10}
PA=/high_perf_store3/users/fuhu/zero-wam/pi0_check/A
MEMFRAC=${MEMFRAC:-0.25}; EXP=${EXP:-run}
case $MODEL in a32|a40) ;; *) echo "unknown model $MODEL" >&2; exit 2 ;; esac
case $INSTR in true|butter|empty) ;; *) echo "unknown instruction $INSTR" >&2; exit 2 ;; esac
CKPT=$PA/checkpoints/pc_$MODEL/$EXP/$STEP
[ -d $CKPT/params ] || { echo "no checkpoint $CKPT" >&2; exit 2; }
PORT=$((8600 + 10 * G + SLOT))
NAME=${MODEL}_${STEP}_${INSTR}_${SUITE}_$(printf %02d $TID)
O=$OUT/$MODEL/$STEP/$INSTR/$SUITE
mkdir -p $LD $O
SLOG=$LD/$NAME.server.log; CLOG=$LD/$NAME.client.log
echo "$(date -u '+%F %T') $(hostname) start $NAME on GPU $G port $PORT (checkpoint $CKPT, instruction $INSTR), PA $(git -C $PA describe --tags --always --dirty)" | tee -a $CLOG >> $SLOG
( source $PA/env_server.sh; mkdir -p $PA/.cache/tmp/srv_$PORT; cd $PA/.cache/tmp/srv_$PORT
  XLA_PYTHON_CLIENT_MEM_FRACTION=$MEMFRAC CUDA_VISIBLE_DEVICES=$G exec $SERVER_PY -m pc_serve --config pc_$MODEL \
    --checkpoint $CKPT --port $PORT ) >> $SLOG 2>&1 &
SPID=$!
# wait for the server (it logs "serving" when the policy is ready); give up after 20 minutes or if it died
for i in $(seq 1 240); do
  grep -q "\[pc_serve\] serving" $SLOG && break
  kill -0 $SPID 2>/dev/null || { echo "$(date -u '+%F %T') server exited before serving" >> $CLOG; exit 3; }
  sleep 5
done
grep -q "\[pc_serve\] serving" $SLOG || { echo "$(date -u '+%F %T') server not ready after 20 min" >> $CLOG; kill $SPID; exit 3; }
( source $PA/env_client.sh; cd $PA/code_cf
  CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G exec python -m pc_eval --perturb none --instruction $INSTR \
    --render colorspace_linear --port $PORT --model $MODEL --step $STEP --suite $SUITE --task_ids $TID --exclude "" \
    --num_trials $N --init_offset 0 --seed 7 --replan_steps 5 --out_dir $O ) >> $CLOG 2>&1
rc=$?
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "$(date -u '+%F %T') exit $rc" | tee -a $SLOG >> $CLOG
exit $rc

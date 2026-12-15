#!/bin/bash
# One closed-loop cell of our protocol (GOAL.md 4.2, 6): a fresh serve_official.py server (this module's DemoServer)
# for RUN on GPU G, port 8100 + 10 G + SLOT, and one official_eval.py client against it; the server is stopped when the
# client exits. 50 trials, init states 0-49, seed 7, replan 5, true instruction (as layout_test's eval_cell.sh).
#   COND  none | shift5 | shift10 | swap          perturbation, own demo, colour fix
#         render_default                          no perturbation, own demo, original rendering
#         parts_<images|states|actions|states_actions|all>   no perturbation, demo parts from the paired task, colour fix
#         none_repeat                             = none (determinism check, separate directory)
# usage: eval_cell.sh RUN COND SUITE TASK_ID GPU SLOT NUM_TRIALS OUT_ROOT LOG_DIR
#   result OUT_ROOT/COND/SUITE/task_XX.json (+ task_XX.layout.json); logs LOG_DIR/RUN_COND_SUITE_XX.{client,server}.log
RUN=$1; C=$2; SUITE=$3; TID=$4; G=$5; SLOT=$6; N=$7; OUT=$8; LD=$9
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
MEMFRAC=${MEMFRAC:-0.25}
case $C in
  none|none_repeat) P=none; D=task; R=colorspace_linear ;;
  shift5|shift10|swap) P=$C; D=task; R=colorspace_linear ;;
  render_default) P=none; D=task; R=default ;;
  parts_images|parts_states|parts_actions|parts_states_actions|parts_all) P=none; D=${C#parts_}; R=colorspace_linear ;;
  *) echo "unknown condition $C" >&2; exit 2 ;;
esac
PORT=$((8100 + 10 * G + SLOT))
NAME=${RUN}_${C}_${SUITE}_$(printf %02d $TID)
O=$OUT/$C/$SUITE
mkdir -p $LD $O
SLOG=$LD/$NAME.server.log; CLOG=$LD/$NAME.client.log
echo "$(date -u '+%F %T') $(hostname) start $NAME on GPU $G port $PORT (perturb $P, demo $D, render $R), CO $(git -C $CO describe --tags --always --dirty)" | tee -a $CLOG >> $SLOG
( source $CO/env_server.sh; mkdir -p $CO/.cache/tmp/srv_$PORT; cd $CO/.cache/tmp/srv_$PORT
  export PYTHONPATH=$CO/lib:$PYTHONPATH
  XLA_PYTHON_CLIENT_MEM_FRACTION=$MEMFRAC CUDA_VISIBLE_DEVICES=$G exec $SERVER_PY -m serve_official --run $RUN --port $PORT ) >> $SLOG 2>&1 &
SPID=$!
# wait for the server (it logs "serving" when the policy is ready); give up after 20 minutes or if it died
for i in $(seq 1 240); do
  grep -q "\[serve_official\] serving" $SLOG && break
  kill -0 $SPID 2>/dev/null || { echo "$(date -u '+%F %T') server exited before serving" >> $CLOG; exit 3; }
  sleep 5
done
grep -q "\[serve_official\] serving" $SLOG || { echo "$(date -u '+%F %T') server not ready after 20 min" >> $CLOG; kill $SPID; exit 3; }
( source $CO/env_client.sh; cd $CO/code_cf
  CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G exec python -m official_eval --perturb $P --demo_parts $D --render $R \
    --port $PORT --run $RUN --suite $SUITE --task_ids $TID --exclude "" --num_trials $N --init_offset 0 --seed 7 \
    --replan_steps 5 --out_dir $O ) >> $CLOG 2>&1
rc=$?
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "$(date -u '+%F %T') exit $rc" | tee -a $SLOG >> $CLOG
exit $rc

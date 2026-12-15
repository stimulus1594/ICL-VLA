#!/bin/bash
# One closed-loop cell of the extension task (GOAL_EXT.md section 4): a fresh serve_ext.py server (run1) on GPU G,
# port 8300 + 10 G + SLOT, and one ext_eval.py client; the protocol of the main task's M2b (our client, colour fix,
# layout_eval at layout_m1, 50 init states, seed 7, replan 5, true instruction except no_prompt).
#   COND  rt_none | rt_shift5 | rt_shift10 | rt_swap     perturbation none / shift5 / shift10 / swap, demo re-targeted
#         arrays_identity                                no perturbation, the dataset's arrays through demo_arrays
#         no_prompt | no_demo                            empty instruction / every demo mask off
#         demo_ep2 | demo_ep3                            the task's 2nd / 3rd LeRobot episode for every demo part
# usage: eval_cell.sh COND SUITE TASK_ID GPU SLOT NUM_TRIALS OUT_ROOT LOG_DIR [RUN]
#   result OUT_ROOT/COND/SUITE/task_XX.json (+ .layout.json); logs LOG_DIR/COND_SUITE_XX.{client,server}.log
C=$1; SUITE=$2; TID=$3; G=$4; SLOT=$5; N=$6; OUT=$7; LD=$8; RUN=${9:-run1}
EXT=/high_perf_store3/users/fuhu/zero-wam/cf_official/ext
MEMFRAC=${MEMFRAC:-0.25}
case $C in
  rt_none|rt_shift5|rt_shift10|rt_swap) P=${C#rt_}; F=(--retarget) ;;
  arrays_identity) P=none; F=(--arrays_identity) ;;
  no_prompt) P=none; F=(--no_prompt) ;;
  no_demo) P=none; F=(--demo_off) ;;
  demo_ep2|demo_ep3) P=none; F=(--demo_episode ${C#demo_ep}) ;;
  *) echo "unknown condition $C" >&2; exit 2 ;;
esac
PORT=$((8300 + 10 * G + SLOT))
NAME=${C}_${SUITE}_$(printf %02d $TID)
O=$OUT/$C/$SUITE
mkdir -p $LD $O
SLOG=$LD/$NAME.server.log; CLOG=$LD/$NAME.client.log
echo "$(date -u '+%F %T') $(hostname) start $NAME ($RUN) on GPU $G port $PORT (perturb $P, ${F[*]}), EXT $(git -C $EXT describe --tags --always --dirty), core $(git -C $EXT/core describe --tags --always --dirty)" | tee -a $CLOG >> $SLOG
( source $EXT/env_ext_server.sh; mkdir -p $EXT/.cache/tmp/srv_$PORT; cd $EXT/.cache/tmp/srv_$PORT
  XLA_PYTHON_CLIENT_MEM_FRACTION=$MEMFRAC CUDA_VISIBLE_DEVICES=$G exec $SERVER_PY -m serve_ext --run $RUN --port $PORT ) >> $SLOG 2>&1 &
SPID=$!
for i in $(seq 1 240); do
  grep -q "\[serve_official\] serving" $SLOG && break
  kill -0 $SPID 2>/dev/null || { echo "$(date -u '+%F %T') server exited before serving" >> $CLOG; exit 3; }
  sleep 5
done
grep -q "\[serve_official\] serving" $SLOG || { echo "$(date -u '+%F %T') server not ready after 20 min" >> $CLOG; kill $SPID; exit 3; }
( source $EXT/env_ext.sh; cd $CO/code_cf
  CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G exec python -m ext_eval --condition $C "${F[@]}" --perturb $P \
    --render colorspace_linear --port $PORT --run $RUN --suite $SUITE --task_ids $TID --exclude "" --num_trials $N \
    --init_offset 0 --seed 7 --replan_steps 5 --out_dir $O ) >> $CLOG 2>&1
rc=$?
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "$(date -u '+%F %T') exit $rc" | tee -a $SLOG >> $CLOG
exit $rc

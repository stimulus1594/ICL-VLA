#!/bin/bash
# One closed-loop evaluation cell of layout_test (GOAL.md section 6): python -m layout_eval --perturb PERTURB with the
# arguments of the model's earlier evaluations, 0.18 of the GPU memory, MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES.
#   cf_a2, cf_a2_demo_siglip  code_cf   --config <model> --checkpoint cf/<model>/run/19999 --demo task --no_prompt 0
#                                       (contextflow_pi05/logs/eval_cf.sh)
#   b1                        code_cf   --config b0 --checkpoint cf/b1_paper/<S1|S2|O1|O2>/99, demo / prompt flags at
#                                       their defaults (contextflow_pi05/logs/eval_b1_paper.sh)
#   b0                        code_cf   --config b0 --checkpoint cf/b0/run/29999, flags at their defaults
#   vid_a_robot               code_vid  --config vid_a_robot --checkpoint video_icl/.../vid_a_robot/s42/19999
#                                       --demo robot_video --demo_index 0 --no_prompt 1 --video 1 (vid_eval.py, r4)
# All: --suite SUITE --task_ids ID --exclude "" --num_trials N --init_offset 0 --seed 7 --replan_steps 5.
# usage: eval_cell.sh MODEL PERTURB SUITE TASK_ID GPU NUM_TRIALS OUT_ROOT LOG_DIR
#   result OUT_ROOT/MODEL/PERTURB/SUITE/task_XX.json and task_XX.layout.json, log LOG_DIR/MODEL_PERTURB_SUITE_XX.log
M=$1; P=$2; SUITE=$3; TID=$4; G=$5; N=$6; OUT=$7; LD=$8
LT=/high_perf_store3/users/fuhu/zero-wam/layout_test
case $M in
  cf_a2|cf_a2_demo_siglip|b1|b0) source $LT/env_cf.sh; CODE=$LT/code_cf ;;
  vid_a_robot) source $LT/env_vid.sh; CODE=$LT/code_vid ;;
  *) echo "unknown model $M" >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1
case $SUITE:$TID in
  libero_spatial:3) NAME=S1 ;; libero_spatial:8) NAME=S2 ;; libero_object:7) NAME=O1 ;; libero_object:5) NAME=O2 ;;
  libero_object:9) NAME=TO1 ;; libero_object:4) NAME=TO2 ;;
  *) echo "task $SUITE $TID is not one of the six tasks" >&2; exit 2 ;;
esac
case $M in
  cf_a2|cf_a2_demo_siglip) A=(--config $M --checkpoint $CF_ROOT/outputs/checkpoints/$M/run/19999 --demo task --no_prompt 0) ;;
  b1) case $NAME in S1|S2|O1|O2) ;; *) echo "b1 has no checkpoint for $NAME" >&2; exit 2 ;; esac
      A=(--config b0 --checkpoint $CF_ROOT/outputs/checkpoints/b1_paper/$NAME/99) ;;
  b0) A=(--config b0 --checkpoint $CF_ROOT/outputs/checkpoints/b0/run/29999) ;;
  vid_a_robot) A=(--config vid_a_robot --checkpoint $VID_ROOT/outputs/checkpoints/vid_a_robot/s42/19999 --demo robot_video
                  --demo_index 0 --no_prompt 1 --video 1) ;;
esac
O=$OUT/$M/$P/$SUITE
LOG=$LD/${M}_${P}_${SUITE}_$(printf %02d $TID).log
mkdir -p $LD $O
cd $CODE
echo "$(date -u '+%F %T') $(hostname) start $M $P $NAME ($SUITE $TID) on GPU $G, layout_eval $(git -C $LT describe --tags --always --dirty), code $(git -C $CODE describe --tags --always --dirty)" >> $LOG
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m layout_eval --perturb $P \
  --policy contextflow "${A[@]}" --suite $SUITE --task_ids $TID --exclude "" --num_trials $N --init_offset 0 --seed 7 \
  --replan_steps 5 --out_dir $O >> $LOG 2>&1
rc=$?
echo "$(date -u '+%F %T') exit $rc" >> $LOG
exit $rc

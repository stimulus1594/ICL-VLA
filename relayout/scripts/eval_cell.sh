#!/bin/bash
# One closed-loop evaluation cell with layout_test's protocol (layout_test/scripts/eval_cell.sh): python -m layout_eval
# --perturb PERTURB (layout_lib = layout_test at tag layout_m1), 50 trials, init states 0-49, seed 7, replan 5,
# --exclude "", 0.18 of the GPU memory, MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES, texture colour fix (inside layout_eval).
# Models (code: relayout/code, branch relayout):
#   rl_dec, rl_cpl[_STEP]   --policy contextflow --config <model> --checkpoint relayout/outputs/checkpoints/<model>/run/<STEP|19999>
#                           --demo task --no_prompt 0                  (same flags as cf_a2 in layout_test)
#   rl_dec_c2 / rl_dec_c3   rl_dec with --demo none / --demo mismatch   (R2)
#   replay_open / replay_state   --policy replay --replay_mode open|state (R3, model-free, no GPU compute)
#   cf_a2_rt, cf_a2_demo_siglip_rt   --policy retarget: the contextflow_pi05 checkpoint with its demonstration translated to
#                           the objects' current places (R7, oracle object positions from the simulator)
#   cf_a2, cf_a2_demo_siglip, b0   the contextflow_pi05 checkpoints (for SUITE libero_90; layout_test has the others)
# SUITE libero_90 (R8: LIBERO-90 46-54 without 51): entry python -m relayout.l90 eval (layout_eval with its SPECS extended,
#   demonstrations from data/l90_demos) instead of python -m layout_eval; same flags otherwise.
# SUITE libero_novel (R9: O1 / O2 scenes with the target replaced by an object no model has seen): python -m relayout.novel eval
# usage: eval_cell.sh MODEL PERTURB SUITE TASK_ID GPU NUM_TRIALS OUT_ROOT LOG_DIR
M=$1; P=$2; SUITE=$3; TID=$4; G=$5; N=$6; OUT=$7; LD=$8
RL=/high_perf_store3/users/fuhu/zero-wam/relayout
source $RL/env.sh
case $M in
  rl_dec|rl_cpl|rl_app|rl_app8|rl_app_kp|rl_app_pd|rl_app_ni|rl_shape|rl_shape8|rl_same|rl_same8) A=(--policy contextflow --config $M --checkpoint $RL/outputs/checkpoints/$M/run/19999 --demo task --no_prompt 0) ;;
  rl_app_kp_np|rl_app_pd_np|rl_app_ni_np|rl_shape_np|rl_shape8_np|rl_same_np|rl_same8_np) B=${M%_np}   # second-round variants, empty instruction
      A=(--policy contextflow --config $B --checkpoint $RL/outputs/checkpoints/$B/run/19999 --demo task --no_prompt 1) ;;
  rl_dec_[0-9]*|rl_cpl_[0-9]*|rl_app_[0-9]*|rl_app8_[0-9]*|rl_shape_[0-9]*|rl_same_[0-9]*|rl_mate_[0-9]*|rl_same8_[0-9]*|rl_mate_shf_[0-9]*|rl_dec_shf_[0-9]*|rl_mate_held_[0-9]*|rl_mate_held_shf_[0-9]*|rl_mate_held_shf_sw_[0-9]*|rl_mate_held_shf_swo_[0-9]*|rl_mate_held_shf_sw_ds_[0-9]*|rl_mate_proc_shf_[0-9]*|rl_mate_nat_shf_[0-9]*|rl_mate_rtx_shf_[0-9]*|rl_mate_rtx_shf_ds_[0-9]*) B=${M%_*}; S=${M##*_}
      A=(--policy contextflow --config $B --checkpoint $RL/outputs/checkpoints/$B/run/$S --demo task --no_prompt 0) ;;
  rl_app8_np) A=(--policy contextflow --config rl_app8 --checkpoint $RL/outputs/checkpoints/rl_app8/run/19999 --demo task --no_prompt 1) ;;
  rl_app_np_[0-9]*|rl_app8_np_[0-9]*|rl_shape_np_[0-9]*|rl_same_np_[0-9]*|rl_mate_np_[0-9]*|rl_same8_np_[0-9]*|rl_mate_shf_np_[0-9]*|rl_dec_shf_np_[0-9]*|rl_mate_held_np_[0-9]*|rl_mate_held_shf_np_[0-9]*|rl_mate_held_shf_sw_np_[0-9]*|rl_mate_held_shf_swo_np_[0-9]*|rl_mate_held_shf_sw_ds_np_[0-9]*|rl_mate_proc_shf_np_[0-9]*|rl_mate_nat_shf_np_[0-9]*|rl_mate_rtx_shf_np_[0-9]*|rl_mate_rtx_shf_ds_np_[0-9]*) B=${M%_np_*}; S=${M##*_}   # intermediate checkpoint, empty instruction
      A=(--policy contextflow --config $B --checkpoint $RL/outputs/checkpoints/$B/run/$S --demo task --no_prompt 1) ;;
  rl_app_np) A=(--policy contextflow --config rl_app --checkpoint $RL/outputs/checkpoints/rl_app/run/19999 --demo task --no_prompt 1) ;;
  rl_app_c2) A=(--policy contextflow --config rl_app --checkpoint $RL/outputs/checkpoints/rl_app/run/19999 --demo none --no_prompt 0) ;;
  rl_app_c3) A=(--policy contextflow --config rl_app --checkpoint $RL/outputs/checkpoints/rl_app/run/19999 --demo mismatch --no_prompt 0) ;;
  rl_*_s43_np) B=${M%_s43_np}   # second training seed, empty instruction
      A=(--policy contextflow --config $B --checkpoint $RL/outputs/checkpoints/$B/s43/19999 --demo task --no_prompt 1) ;;
  rl_*_s43) B=${M%_s43}
      A=(--policy contextflow --config $B --checkpoint $RL/outputs/checkpoints/$B/s43/19999 --demo task --no_prompt 0) ;;
  rl_dec_c2) A=(--policy contextflow --config rl_dec --checkpoint $RL/outputs/checkpoints/rl_dec/run/19999 --demo none --no_prompt 0) ;;
  rl_dec_c3) A=(--policy contextflow --config rl_dec --checkpoint $RL/outputs/checkpoints/rl_dec/run/19999 --demo mismatch --no_prompt 0) ;;
  replay_open|replay_state) A=(--policy replay --replay_mode ${M#replay_}); export JAX_PLATFORMS=cpu ;;
  replay_rt) A=(--policy retarget_replay); export JAX_PLATFORMS=cpu ;;
  track_oracle|track_dino) A=(--policy track --locate ${M#track_}); export JAX_PLATFORMS=cpu TORCH_HOME=$ICL_RO/.cache/torch ;;
  b0h|b0) A=(--policy contextflow --config b0 --checkpoint $CF_ROOT/outputs/checkpoints/b0/run/29999) ;;  # B0 on held-out tasks (layout_test has B0 on training tasks only)
  cf_a2|cf_a2_demo_siglip) A=(--policy contextflow --config $M --checkpoint $CF_ROOT/outputs/checkpoints/$M/run/19999 --demo task --no_prompt 0) ;;
  b1n) A=(--policy contextflow --config b0 --checkpoint $RL/outputs/checkpoints/b1_novel/N$TID/99) ;;  # B1 on R9 task N<TID> (scripts/b1_novel_train.sh)
  b1l) A=(--policy contextflow --config b0 --checkpoint $RL/outputs/checkpoints/b1_novel/L$TID/99) ;;  # B1 on R8 task <TID> (scripts/b1_l90_train.sh)
  cf_a2_retest) A=(--policy contextflow --config cf_a2 --checkpoint $CF_ROOT/outputs/checkpoints/cf_a2/run/19999 --demo task --no_prompt 0) ;;  # test-retest of layout_test's cf_a2 cells
  cf_a2_np|cf_a2_demo_siglip_np) B=${M%_np}   # empty instruction (the demonstration is the only task specification)
      A=(--policy contextflow --config $B --checkpoint $CF_ROOT/outputs/checkpoints/$B/run/19999 --demo task --no_prompt 1) ;;
  rl_dec_np|rl_cpl_np) B=${M%_np}
      A=(--policy contextflow --config $B --checkpoint $RL/outputs/checkpoints/$B/run/19999 --demo task --no_prompt 1) ;;
  cf_a2_rt|cf_a2_demo_siglip_rt) B=${M%_rt}
      A=(--policy retarget --config $B --checkpoint $CF_ROOT/outputs/checkpoints/$B/run/19999 --no_prompt 0) ;;
  rl_*_np) B=${M%_np}   # generic (scripts/train_eval.sh): config B, final checkpoint of exp "run", empty instruction
      A=(--policy contextflow --config $B --checkpoint $RL/outputs/checkpoints/$B/run/19999 --demo task --no_prompt 1) ;;
  rl_*) A=(--policy contextflow --config $M --checkpoint $RL/outputs/checkpoints/$M/run/19999 --demo task --no_prompt 0) ;;
  *) echo "unknown model $M" >&2; exit 2 ;;
esac
# DEMO_FROM=<suite>:<id> (scene-versus-demonstration probe): condition on the A8 demonstration of that other task
if [ -n "$DEMO_FROM" ]; then for i in "${!A[@]}"; do [ "${A[$i]}" = --demo ] && A[$((i + 1))]="from:$DEMO_FROM"; done; fi
O=$OUT/$M/$P/$SUITE
LOG=$LD/${M}_${P}_${SUITE}_$(printf %02d $TID).log
mkdir -p $LD $O
cd $RL/code
echo "$(date -u '+%F %T') $(hostname) start $M $P $SUITE $TID on GPU $G, layout_eval $(git -C $RL/layout_lib describe --tags --always --dirty), code $(git -C $RL/code describe --tags --always --dirty)" >> $LOG
ENTRY=(-m layout_eval); [ $SUITE = libero_90 ] && ENTRY=(-m relayout.l90 eval); [ $SUITE = libero_novel ] && ENTRY=(-m relayout.novel eval)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python "${ENTRY[@]}" --perturb $P \
  "${A[@]}" --suite $SUITE --task_ids $TID --exclude "" --num_trials $N --init_offset 0 --seed 7 \
  --replan_steps 5 --out_dir $O >> $LOG 2>&1
rc=$?
echo "$(date -u '+%F %T') exit $rc" >> $LOG
exit $rc

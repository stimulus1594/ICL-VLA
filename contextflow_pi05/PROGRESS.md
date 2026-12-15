# PROGRESS

## 2026-11-25 08:19:59 M0 done
- host t-20261124024819-5fnmt-worker-0, 8x H20 97GB idle; jax sees 8 devices; import openpi OK; libero (namespace pkg) OK; EGL render of libero_spatial task0 gives 224x224 frames (agentview + wrist), std 50.6 (non-blank).
- code/ cloned from icl@ff999b3, branch contextflow; env.sh written; data/ outputs/{checkpoints,eval,report} logs/ created.
- Started data conversion (libero_icl.convert_lerobot --max_eps 1000 --task_offset 100, 48 workers) -> data/libero4, log logs/convert.log.
- Next: M1 (verify counts, suite_map.json, splits.json, norm stats), then M2 code.

## 2026-11-25 08:21:02 M1 done
- data/libero4: 1693 episodes (77 GB, not 200 GB), per-task episode counts and total frames equal LeRobot meta/episodes.jsonl (see check output in this commit).
- data/libero4/suite_map.json: 40 tasks matched one-to-one with libero.benchmark instructions. Held-out (suite id from the file): S1=spatial 3, S2=spatial 8, O1=object 7, O2=object 5. Demo (A8, smallest LeRobot episode_index): S1 1278, S2 1280, O1 814, O2 821.
- data/splits.json: text split 36 tasks, strict 35 (drops libero_10 task_index 5 'alphabet soup and tomato sauce'), mismatch map S1<->S2, O1<->O2, 4 train-eval tasks (first 2 training tasks of Spatial/Object).
- data/norm_stats.json (train tasks only, 251068 frames, q01/q99): same order of magnitude as pi05_libero (e.g. action q99 [.938 .871 .938 .135 .195 .343 1] vs ref [.937 .859 .937 .14 .181 .312 1]).
- Code: code/contextflow/prep_data.py (committed on branch contextflow).
- Next: M2 (model/data/train/policy + CPU tests).

## 2026-11-25 09:00:41 M2 done
- Code on branch contextflow (code/contextflow/{model,data,config,train,policy}.py, tests/test_contextflow.py; eval_libero.py got --policy contextflow, --demo {task,none,mismatch,full,other}, --no_prompt).
- 10 CPU unit tests pass (outputs/report/m2_unit_tests.log): 128 demo tokens; attention mask (demo bidirectional, cannot see current/actions; current sees demo; actions see all; padding masked); demo-KV cache == full pass; frozen/trainable scopes with param counts; variant A != / B == pi05_base on ctx expert; finite loss, 3 train steps, ckpt save+reload; c2 mask: random demo content with mask=False gives bit-identical output and loss.
- Real-size param counts (M): SigLIP 414.8 frozen; ctx expert 2508.5 trainable (incl. 0.5B embedder); compressors 143.2 trainable; action expert base 427.9 frozen + LoRA 22.1 trainable; projections 2.2 trainable. B0: everything trainable (3353M).
- Decisions: (a) action_in/out_proj and time MLP stay trainable (openpi LoRA convention; they are outside the Gemma expert). (b) adaRMS modulation Dense layers are zero-init in openpi, so tests randomize them. (c) B0 follows standard openpi full fine-tuning incl. SigLIP; CF freezes SigLIP (A2). (d) max_token_len 128 for all models. (e) loss on first 7 action dims. (f) full demo at inference: temporal embeddings linearly interpolated to the demo length.
- Next: M3 GPU smoke test (pi05_base, 300 steps on 2 tasks, latency, 1 closed-loop episode).

## 2026-11-26 05:40 M3 done; B0 training started; unattended driver running
- Machine: the work now continues on t-20261126001552-4l4g9-worker-0 (8x H20 97 GB, idle at start; jax sees 8 GPUs; openpi/libero import; LIBERO EGL rendering works, see the closed-loop runs below). M0-M2 and the smoke run were on t-20261124024819-5fnmt; everything is on the shared vePFS.
- Smoke training (yesterday 09:00-09:12, cf_a/smoke, 300 steps on the first 2 training tasks, batch 32, FSDP): loss 0.85 (step 0) -> 0.27 (50) -> 0.17 (250). Steady state 1.48 s/step (239 steps in 353 s); the "5.4 s/it" in the last progress line is the smoothed rate over the final steps and includes the 13 s blocking checkpoint save. Checkpoint outputs/checkpoints/cf_a/smoke/299.
- Inference latency (H20, batch 1, 10 Euler steps, after compilation; outputs/report/m3_latency_cf_a.json, m3_latency_b0_pi05base.json): CF-A demo KV cache 103 ms, once per task; one action chunk with the cached demo 122 ms (222 ms when the demo block is recomputed every call); pi0.5 without demo (B0 layout, pi05_base weights) 114 ms.
- Closed loop (outputs/eval/m3_smoke_cf_a/task_03.json + videos/): S1 with its A8 demo (LeRobot ep 1278), 1 trial ran all 220 steps (44 inferences, 17.6 s), failure (expected after 300 steps on two other tasks). One trial each also ran end to end for c2 (O2), c3 (S1 with S2's demo 1280), c4 (O1, empty instruction) and c5 (S2, full demo of 107 frames), plus the offline action-error script (outputs/report/m3_offline_smoke_cf_a.json).
- train.py --warmup_steps/--peak_lr (used by the smoke run) committed as 06bbdbc.
- Speed measured on this machine: B0 on 8 GPUs 1.0 s/step over the first 200 steps, so 30k steps take about 8.7 h (task book estimate 10 h). CF-A on 4 GPUs 2.65 s/step, so 20k steps take about 14.7 h; XLA autotuning on/off gave the same rate (logs/bench_cf_a_autotune_{on,off}.log). Per GPU, the 4-GPU CF run is about 10% more efficient than the 8-GPU smoke run.
- Schedule decision: B0 on 8 GPUs first (M4 gate before the CF runs), then CF-A on GPUs 0-3 and CF-B on GPUs 4-7 at the same time. Both keep the 5.3 recipe (global batch 32, 20k steps, same schedule); only the device count per run differs from "8 cards". Expected: B0 done about 14:15 today, CF-A/CF-B about 05:30 tomorrow, evaluations about 1 h later.
- B0 training started 05:28 (pid 668835, logs/train_b0.log); step 200 loss 0.144 (step 0: 0.316).
- Driver code/contextflow/pipeline.py runs everything after that without me (pid 731005, logs/pipeline.log; restartable, it adopts running trainings and skips finished results): B1 x4 (2 GPUs each) and B0 on the 4 training tasks -> M4 gate (stops if below 70%) -> CF-A and CF-B -> all 6.3 conditions c1-c6, B0/B1 held-out, offline action errors (contextflow.offline_eval) -> contextflow.summarize (outputs/report/results.md with Wilson intervals and McNemar tests) -> contextflow.report (outputs/report/REPORT.md). Then, since the GPUs would otherwise be idle, the optional strict-split models (B0-strict on GPUs 0-3, CF-B-strict on 4-7, about 16 h) and their held-out/training-task evaluations; this does not delay the main results (stop it with `kill $(cat logs/pipeline.pid)` if not wanted). It appends its own milestone entries below.
- Code committed on branch contextflow as 10fe085 (latency, pipeline, offline_eval, summarize, report); unit tests rerun: 10 passed (logs/unit_tests_m3.log).
- Problem found and handled (06:00): GPU 4 of this machine renders broken LIBERO frames through EGL (agentview std 1.1-31.8 and wrist std 0.0 at the same state where the other 7 GPUs give identical 49.3/63.2); evaluations on it aborted in read_pixels or would have run on blank images. Its CUDA compute is fine (identical matmul hashes on GPUs 3/4/5), so trainings still use it. Fix 19200e0: the driver runs evaluations only on GPUs 0-3,5-7 (`--eval_gpus`), and eval_libero now fails an episode whose first frame is blank. All M3 closed-loop runs above were on GPUs 0-3, 5, 6. Driver restarted, now pid 731005.
- Next: the driver's milestones; final conclusions in REPORT.md once the results are in.

## 2026-11-26 06:16 early pipeline check on B0 step 2000
- B0's step-2000 checkpoint on the 4 training tasks, 10 trials each (init states 0-9, same protocol otherwise): TS1 6/10, TS2 6/10, TO1 7/10, TO2 9/10 = 28/40 (70%). Results in outputs/eval/b0_step2000_check/ (not part of the reported results; the M4 gate uses the final checkpoint with 50 trials). So data, normalization and the evaluation path work end to end for the pi0.5 baseline.
- B0 training: step 2000 loss 0.097, 1.0 s/step; expected to finish about 14:20.
- Next: the driver continues (B1 x4 + gate evaluation, then CF-A and CF-B).

## 2026-11-26 14:27:49 M4: B0 training done (auto: contextflow.pipeline)
- loss 0.3163 (step 0) -> 0.0255 (step 29950); median 1.00 s/step; log logs/train_b0.log
- checkpoint /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/outputs/checkpoints/b0/run/29999

## 2026-11-26 14:30:49 B1 x4 trained (100 steps each on the A8 demo) (auto: contextflow.pipeline)
- b1_S1: loss 0.1493 (step 0) -> 0.0686 (step 90); median 3.30 s/step; log logs/train_b1_S1.log
- b1_S2: loss 0.3530 (step 0) -> 0.0609 (step 90); median 3.50 s/step; log logs/train_b1_S2.log
- b1_O1: loss 0.0502 (step 0) -> 0.0418 (step 90); median 2.90 s/step; log logs/train_b1_O1.log
- b1_O2: loss 0.2773 (step 0) -> 0.0779 (step 90); median 3.10 s/step; log logs/train_b1_O2.log

## 2026-11-26 14:37:49 M4: B0 on the 4 training tasks 191/200 = 95.5% (pass, gate 70%) (auto: contextflow.pipeline)
- TS1 50/50, TS2 47/50, TO1 48/50, TO2 46/50

## 2026-11-26 14:55 EMA experiment started (goal: does an EMA of the weights help ContextFlow-pi0.5?)
- Machine t-20261126001611-qr25b-worker-0 (8 free H20). The old driver on t-...4l4g9 keeps training the no-EMA cf_a/cf_b (started 14:30); do not touch its checkpoints/claims. My first attempt to run the main driver here at 14:38 started duplicate cf_a/cf_b trainers; they were killed within 3 minutes (cf_a/run and cf_b/run contained no checkpoint) and the claims of the killed evals were removed.
- Design: cf_a_ema / cf_b_ema = cf_a / cf_b (same seed, data order, 20k-step cosine schedule) + EMA decay 0.999 of the trainable weights (frozen bf16 weights are copied, not averaged). One run gives two models: EMA weights (checkpoint `params`) and the raw weights of the same run (export_raw -> run_raw). Evaluation: c1, 50 trials on S1, S2, O1, O2 and on the 4 training tasks, for EMA, raw, and (when the other machine finishes) the no-EMA baseline run cf_a/cf_b. Table: contextflow.ema_report -> outputs/report/ema.md.
- Code: commit 9e407ec (train.py, config.py, export_raw.py, ema_report.py, pipeline.py --ema_only). Checks: unit tests 10 passed (logs/unit_tests_ema.log); CPU debug run with EMA: frozen leaves identical between EMA and raw, trainable leaves differ; raw export loads with restore_params.
- Running: `python -m contextflow.pipeline --ema_only 1` (logs/pipeline_ema.log), cf_a_ema on GPUs 0-3, cf_b_ema on GPUs 4-7, about 2.8-3.0 s/step, so about 16 h; evaluations follow automatically.

## 2026-11-26 15:05 M4 done (B0, B1); CF-A/CF-B training; clash with a second driver fixed
- B0 (pi0.5, instruction only) finished 14:27: 30k steps, 8.9 h, loss 0.316 -> 0.026, 1.0 s/step. M4 gate on the training tasks: TS1 50/50, TS2 47/50, TO1 48/50, TO2 46/50 = 191/200 (95.5%), pass.
- B0 on the held-out tasks (c1 protocol, 50 trials): S1 9/50, S2 9/50, O1 0/50, O2 2/50 = 20/200 (10%). Paper's pi0: 52/0/46/80 (44.5%). Our B0 gets nothing from the LIBERO-10 tomato-sauce task on O2 (4% vs the paper's 80%).
- B1 (B0 + 100 steps on the A8 demo, one model per task): S1 37/50, S2 32/50, O1 14/50, O2 34/50 = 117/200 (58.5%). Paper's pi0 FT: 94/32/80/84 (72.5%).
- Offline action error of B0 (no demo; MAE of the first 5 actions on 10 other demos per task): S1 0.094, S2 0.132, O1 0.077, O2 0.083 (outputs/report/offline_b0.json).
- CF-A (GPUs 0-3) and CF-B (GPUs 4-7) started 14:30. While the B0/B1 evaluations shared the GPUs (14:27-14:58) they ran at 5-8 s/step; alone they run at 2.6-2.7 s/step, so both should finish about 05:30 tomorrow. Losses at step 250: CF-A 0.216 (step 0: 0.797), CF-B 0.188 (step 0: 1.062).
- Clash: at 14:38 a second session on t-20261126001611-qr25b started the main driver too. It truncated logs/pipeline.log (my driver's old log is in logs/pipeline_v2_prev.log and, after a hole of NUL bytes, in logs/pipeline_v3_clobbered.log), overwrote logs/pipeline.pid, and ran duplicate cf_a/cf_b trainers for about 3 minutes (they appended about 450 setup lines to logs/train_cf_{a,b}.log, reached no training step and wrote no checkpoint; cf_a/run and cf_b/run were still empty afterwards). That session then killed them and restored train_cf_{a,b}.pid. All B0/B1 results above come from this machine's processes (50 trials each, 400-1100 s). I restored logs/pipeline.pid and restarted my driver (now pid 1159060, adopted cf_a 1079016 and cf_b 1079017). Fix 98b0957: one driver per mode across machines (lock logs/pipeline_main.lock / pipeline_ema.lock with a heartbeat; a second driver exits with code 3) and the documented start command appends to the log.
- Ownership, so the sessions do not collide: this machine (t-20261126001552-4l4g9, driver lock pipeline_main.lock) owns b0, b1, cf_a, cf_b, b0_strict, cf_b_strict (checkpoints, outputs/eval/<name>, logs/train_<name>.*, logs/pipeline.log). The EMA session owns cf_*_ema*. Please do not start `contextflow.pipeline` without `--ema_only` on another machine.
- Next: CF-A/CF-B evaluations start automatically when each training ends (about 05:30), then summary and report.

## 2026-11-26 16:37 early check of CF-A/CF-B at step 2000
- c1, 10 trials on TS1 and TO1 (outputs/eval/cf_{a,b}_step2000_check/, not reported results): CF-A 2/10 and 0/10, CF-B 0/10 and 4/10. B0 at the same step had 6/10 and 7/10, although the training losses are similar (CF-B 0.102 at step 2250, B0 0.097 at step 2000). CF trains only LoRA in the action expert and keeps SigLIP frozen, B0 trains everything.
- To rule out an evaluation bug I compared, on the real-size CF-B step-2000 checkpoint, the velocity of one training forward pass over [demo, current, actions] with the inference path (demo KV cache -> current block -> action step) for 3 TS1 training samples at t = 0.9/0.5/0.1: max |difference| 0.008-0.023 on values of mean magnitude 0.8-0.9 (bf16 rounding), identical flow-matching losses (0.0224/0.1015/0.2360 vs 0.0224/0.1013/0.2354). The evaluation path computes what training optimises.
- Training continues at about 2.7-2.9 s/step; CF-B is expected to finish about 06:15, CF-A about 06:45 tomorrow. Next check at step 10000 (kept checkpoint).

## 2026-11-26 22:35 early check of CF-A/CF-B at step 10000
- c1, 10 trials each (outputs/eval/cf_{a,b}_step10000_check/, not reported results). CF-A: TS1 6/10, TO1 4/10, S1 2/10, O1 1/10. CF-B: TS1 10/10, TO1 8/10, S1 5/10, O1 0/10. For comparison (final, 50 trials): B0 S1 18%, O1 0%; B1 S1 74%, O1 28%.
- Losses at step 10000: CF-A 0.094, CF-B 0.067 (step 10200). CF-A is below the 70% training-task bar at this point; the final check uses the 20k checkpoint with 50 trials.
- Both trainings at 2.6-2.7 s/step, about 7.3 h left (done about 05:45).

## 2026-11-27 05:47:26 M5: cf_b training done (auto: contextflow.pipeline)
- loss 1.0624 (step 0) -> 0.0436 (step 19950); median 2.70 s/step; log logs/train_cf_b.log
- checkpoint /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/outputs/checkpoints/cf_b/run/19999

## 2026-11-27 06:02:22 EMA experiment: cf_a_ema training done (auto: contextflow.pipeline)
- loss 0.8016 (step 0) -> 0.0831 (step 19950); median 2.70 s/step; log logs/train_cf_a_ema.log
- checkpoint /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/outputs/checkpoints/cf_a_ema/run/19999

## 2026-11-27 06:04:45 EMA experiment: cf_b_ema training done (auto: contextflow.pipeline)
- loss 1.1172 (step 0) -> 0.0418 (step 19950); median 2.70 s/step; log logs/train_cf_b_ema.log
- checkpoint /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/outputs/checkpoints/cf_b_ema/run/19999

## 2026-11-27 06:18:26 M5: cf_a training done (auto: contextflow.pipeline)
- loss 0.7968 (step 0) -> 0.0830 (step 19950); median 2.70 s/step; log logs/train_cf_a.log
- checkpoint /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/outputs/checkpoints/cf_a/run/19999

## 2026-11-27 06:46:47 EMA experiment: cf_a_ema held-out (c1) 43/200 (auto: contextflow.pipeline)
- S1 2/50, S2 7/50, O1 16/50, O2 18/50
- TS1 43/50, TS2 29/50, TO1 41/50, TO2 48/50

## 2026-11-27 06:46:47 EMA experiment: cf_a_ema_raw held-out (c1) 31/200 (auto: contextflow.pipeline)
- S1 3/50, S2 7/50, O1 9/50, O2 12/50
- TS1 40/50, TS2 26/50, TO1 43/50, TO2 49/50

## 2026-11-27 06:46:47 EMA experiment: cf_b_ema held-out (c1) 26/200 (auto: contextflow.pipeline)
- S1 8/50, S2 17/50, O1 0/50, O2 1/50
- TS1 50/50, TS2 43/50, TO1 48/50, TO2 48/50

## 2026-11-27 06:46:47 EMA experiment: cf_b_ema_raw held-out (c1) 17/200 (auto: contextflow.pipeline)
- S1 5/50, S2 12/50, O1 0/50, O2 0/50
- TS1 47/50, TS2 49/50, TO1 45/50, TO2 47/50

## 2026-11-27 06:52:26 M6: b0 closed-loop results (auto: contextflow.pipeline)
- training tasks 191/200 = 95.5% (TS1 50/50, TS2 47/50, TO1 48/50, TO2 46/50)
- held-out 20/200 = 10.0% (S1 9/50, S2 9/50, O1 0/50, O2 2/50)

## 2026-11-27 06:52:26 M6: cf_a closed-loop results (auto: contextflow.pipeline)
- training tasks 167/200 = 83.5% (TS1 45/50, TS2 28/50, TO1 46/50, TO2 48/50)
- held-out (c1) 34/200 = 17.0% (S1 0/50, S2 0/50, O1 13/50, O2 21/50)

## 2026-11-27 06:52:26 M6: cf_b closed-loop results (auto: contextflow.pipeline)
- training tasks 193/200 = 96.5% (TS1 50/50, TS2 46/50, TO1 48/50, TO2 49/50)
- held-out (c1) 31/200 = 15.5% (S1 24/50, S2 7/50, O1 0/50, O2 0/50)

## 2026-11-27 06:52:27 M6 evaluations finished; report regenerated (auto: contextflow.pipeline)
- /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/outputs/report/results.md
- /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/outputs/report/REPORT.md

## 2026-11-27 06:55 EMA experiment results
- Report outputs/report/EMA.md, table outputs/report/ema.md (contextflow.ema_report), per-trial files outputs/eval/{cf_a,cf_b}{,_ema,_ema_raw}/c1/.
- Held-out c1 (200 trials): CF-A EMA 43, raw weights of the same run 31, independent no-EMA run 34; CF-B 26 / 17 / 31. Same-run EMA vs raw pooled over both variants 69 vs 48 (McNemar 46 vs 25, p=0.017); no effect on the training tasks. EMA run vs independent no-EMA run: not significant (pooled p=0.76); two runs with the same config differ by up to 7 points (CF-B raw-of-EMA-run vs cf_b 17 vs 31, p=0.029).
- Conclusion: EMA consistently helps held-out generalization within a run (~+5 points), but this is smaller than run-to-run variance and far from closing the gap to B1 (117/200) and the paper.
- GPUs 3/4/5/6 of t-20261126001611-qr25b render blank EGL frames; EMA evaluations ran only on GPUs 0/1/2/7.

## 2026-11-27 07:15 M5, M6, M7 done; optional strict-split runs in progress
- M5: CF-A and CF-B trained 20k steps (CF-A loss 0.797 -> 0.083, CF-B 1.062 -> 0.044; 2.7 s/step on 4 GPUs each, 15.7 h / 15.2 h wall time). Training tasks (c1, 50 trials): CF-A 167/200 (83.5%), CF-B 193/200 (96.5%), both above 70%. Offline action error MAE(5) on held-out demos: CF-A c1 0.117 / c2 0.221 / c3 0.149; CF-B c1 0.1005 / c2 0.1005 / c3 0.1005 (outputs/report/offline_{cf_a,cf_b}.json).
- M6: all 68 result files present and checked (50 trials with init states 0-49, seed 7, replan 5, the right demo per condition; check output in outputs/report/m6_result_check.txt: 68 files, 0 problems). Held-out, 200 trials each: B0 20, B1 117, CF-A c1 34 / c2 0 / c3 0 / c4 38 / c5 35 / c6 27, CF-B c1 31 / c2 43 / c3 27 / c4 45 / c5 31 / c6 30.
- M7: outputs/report/REPORT.md (python -m contextflow.report; tables, Wilson intervals, McNemar tests, training curves train_curves.png, speeds, latency, A1-A10, deviations, written answers). Short version: (1) neither variant is significantly better than B0 overall (CF-A 17.0% vs 10.0%, p=0.07; CF-B 15.5%, p=0.12), the paper's 44.5 -> 73.5 is not reproduced; (2) both are far below B1 58.5% (p < 1e-15); (3) CF-A uses the demo (no demo or a mismatched demo gives 0/200), CF-B ignores it when the instruction is given (c1 = c3, c2 slightly better, identical offline errors) and only uses it without the instruction (O2 0/50 -> 28/50).
- Every number in the report comes from files under outputs/ (closed-loop results, results.json, offline_*.json, m3_latency_*.json, m2_unit_tests.log, data_summary.json, train_logs.json).
- Still running (optional, 6.1): B0-strict on GPUs 0-3 and CF-B-strict on GPUs 4-7 since 06:52, about 16 h, then their held-out and training-task evaluations; the driver (pid 1159060) appends their results here and regenerates results.md / REPORT.md. Stop with `kill 1159060 2013564 2013565` if not wanted.
- Code: branch contextflow up to 76cb261 (local commits only).

## 2026-11-27 22:00:28 optional: cf_b_strict training done (auto: contextflow.pipeline)
- loss 1.1924 (step 0) -> 0.0515 (step 19950); median 2.70 s/step; log logs/train_cf_b_strict.log

## 2026-11-27 23:28:28 optional: b0_strict training done (auto: contextflow.pipeline)
- loss 0.3079 (step 0) -> 0.0249 (step 29950); median 2.00 s/step; log logs/train_b0_strict.log

## 2026-11-27 23:41:28 optional: b0_strict closed-loop results (auto: contextflow.pipeline)
- held-out 28/200: S1 6/50, S2 11/50, O1 11/50, O2 0/50
- training tasks: TS1 50/50, TS2 49/50, TO1 47/50, TO2 49/50

## 2026-11-27 23:41:28 optional: cf_b_strict closed-loop results (auto: contextflow.pipeline)
- held-out 37/200: S1 22/50, S2 15/50, O1 0/50, O2 0/50
- training tasks: TS1 50/50, TS2 48/50, TO1 49/50, TO2 49/50

## 2026-11-28 02:02 CF-A' (closer to the paper), CF-A' with a fully trained action expert, B1 with the paper's learning rate
- Manual runs outside the driver: trainings on t-20261126001611-qr25b, evaluation scripts logs/eval_cf.sh, logs/eval_a2full_10k.sh, logs/eval_b1_paper.sh. This entry was written afterwards from the result files; results.md / REPORT.md do not contain these runs yet.
- Why: the read-only check embodied_icl/outputs/cf_check/REPORT.md (11-27 09:19) lists five deviations from the paper. Three are fixed in CF-A'. B1's learning rate was wrong in GOAL.md: paper S1.2 says constant 2.5e-6, B1 used 2.5e-5.
- B1 with the paper's learning rate (config b1_paper, commit e16659b): from b0/run/29999, 100 steps, batch 2, constant lr 2.5e-6, checkpoints outputs/checkpoints/b1_paper/{S1,S2,O1,O2}/99. Held-out: S1 21/50, S2 50/50, O1 49/50, O2 45/50 = 165/200 (82.5%). B1 with 2.5e-5: 117/200 (58.5%). Paper's pi0 FT: 72.5%. Results outputs/eval/b1_paper/.
- CF-A' (config cf_a2, commit e16659b) = CF-A plus (1) the current state as a continuous token in the action expert (paper 3.2), (2) SigLIP trained (paper 4.3, S1.1), (3) context-expert MLP 4096 (paper S1.1). Action expert LoRA as in CF-A. 20k steps, 11-27 10:47 -> 20:58, loss 0.637 (step 0) -> 0.061 (step 19950). Held-out c1 (the task's demo, instruction given; 50 trials, init states 0-49, seed 7, replan 5) at step 19999: S1 35/50, S2 30/50, O1 25/50, O2 48/50 = 138/200 (69.0%). Paper's ContextFlow: 73.5%. Results outputs/eval/cf_a2_19999/task/.
- CF-A' with a fully trained action expert, no LoRA (config cf_a2_full, commit ad998e2): 20k steps, 11-27 13:33 -> 11-28 00:07, loss 0.646 -> 0.066. Held-out c1: step 10000 94/200 (S1 10, S2 0, O1 43, O2 41), step 19999 91/200 = 45.5% (S1 14, S2 0, O1 36, O2 41). Results outputs/eval/cf_a2_full_10000/c1/ and cf_a2_full_19999/task/.
- Paired two-sided exact McNemar on the 200 held-out (task, init state) pairs, only-first / only-second: cf_a2 vs b0 121/3 (p=3e-32); vs cf_a c1 110/6 (p=7.5e-26); vs b1 53/32 (p=0.029); vs b1_paper 26/53 (p=0.0032); vs cf_a2_full 69/22 (p=8.2e-7).
- Renderer: in these runs the Object tasks were evaluated with eicl.cf_colorspace_eval (texture colour space set to linear, which matches the training frames); the scripts do this for cf_a2 and cf_a2_full on O1/O2 and for b1_paper on O1 (how b1_paper O2 was launched is not recorded). Spatial tasks used the original libero_icl.eval_libero. b0, b1, cf_a and cf_b used the original renderer on all four tasks. The fix changes 0.3% of the pixels on Spatial and 80% on Object; re-evaluating b0/b1/cf_a/cf_b on O1/O2 with it changed nothing beyond noise (embodied_icl/outputs/cf_check/REPORT.md, probe 3).
- Still open: c2-c6 and the training-task gate for cf_a2 and cf_a2_full, offline action-error checks, a second seed. Until c2 (demo masked) and c3 (mismatched demo) are in, the gain cannot be attributed to reading the demo: CF-A' also changed the state input and trains SigLIP, which can help without a demo.
- Strict split (results above, 23:41) versus the text split, paired over the 200 held-out pairs: b0 12/20 (p=0.22), cf_b c1 16/22 (p=0.42); both strict models 0/50 on O2.

## 2026-11-29 15:50 CF-A' with a separate demo SigLIP (config cf_a2_demo_siglip): code, checks, 20k-step training started
- Change asked for: the demo frames get their own SigLIP, initialised from pi05_base and trained. In cf_a2 they went through the current-image SigLIP with stop_gradient, so SigLIP was trained through the current images only, and the probe found that cf_a2 does not read the demo images (change <= 0.0006, outputs/report/CFA2.md).
- Code (commit ce84a63): `ContextFlowConfig.demo_siglip` adds a second So400m/14 tower `demo_img` (414.8M, same tensors as PaliGemma/img). `merge_pretrained` fills demo_img/* from pi05_base's PaliGemma/img/*, `embed_demo` uses it without stop_gradient, and `freeze_siglip` freezes both towers. Config `cf_a2_demo_siglip` = cf_a2 + demo_siglip; data, seed, schedule, LoRA action expert, continuous state token and MLP-4096 context expert are unchanged. cf_a2 and its checkpoints are untouched. Real-size parameters: SigLIP 414.8M + demo SigLIP 414.8M, both trainable; context expert 1149.6M (incl. 0.5B embedder); compressors 143.2M; LoRA 22.1M; projections 2.2M; action expert base 427.9M frozen.
- Checks: unit tests 13 passed (logs/unit_tests_demo_siglip.log). The new test covers the tensor shapes, the trainable/frozen filters, both towers starting from a pi05_base stand-in, and the loss gradient reaching demo_img. GPU smoke run on this machine (t-20261126001512-qkjhj, 8x H20): cf_a2_demo_siglip/smoke, 300 steps on 2 tasks, batch 32, 8 GPUs, loss 0.611 -> 0.127 (step 250), 1.9 s/step, 20.5 GB per GPU (logs/smoke_cf_a2_demo_siglip.log). In its step-299 checkpoint every one of the 23 demo_img tensors differs from pi05_base's SigLIP (so it is trained) by at most 0.68% relative L2, with correlation >= 0.99998 (so it started from pi05_base), and it differs from the current-image SigLIP of the same checkpoint (separate weights). One closed-loop S1 episode with that checkpoint ran all 220 steps (outputs/eval/smoke_cf_a2_demo_siglip/). EGL rendering is fine on GPUs 1-7 (agentview std 49.2, wrist 63.1; logs/egl_check_gpu*.log); GPU 0 ran the episode.
- Cost: the demo SigLIP now also runs backward over the 512 demo frames of each batch. 1.9 s/step on 8 GPUs, against 1.8 s/step on 4 GPUs for cf_a2, so about 2.1x the GPU time per step.
- Running: cf_a2_demo_siglip/run, 20k steps on 8 GPUs (logs/launch_a2_demo_siglip.sh, pid 1433904, logs/train_cf_a2_demo_siglip.log; rerun the launch script to resume). Started 15:42, expected to finish about 02:30 on 11-30. Loss at steps 0/50: 0.646/0.527 (cf_a2: 0.637/0.525).
- Afterwards logs/after_a2_demo_siglip.sh (pid 1434787, log logs/after_a2_demo_siglip.log) evaluates step 19999 the same way as cf_a2 (logs/eval_cf.sh: 50 trials, init states 0-49, seed 7, replan 5, colour fix on Object): c1, c2 (demo masked), c3 (mismatched demo), plus the demo probe of embodied_icl/outputs/cf_check/demo_probe_a2.py. It appends the results to this file. Stop both with `kill 1433904 1434787`.

## 2026-11-30 02:22:12 cf_a2_demo_siglip (CF-A' with a separate demo SigLIP) step 19999 evaluated (auto: logs/after_a2_demo_siglip.sh)
- training loss 0.6464 (step 0) -> 0.0630 (step 19950); log logs/train_cf_a2_demo_siglip.log
- c1 (demo task): S1 19/50, S2 41/50, O1 37/50, O2 48/50 = 145/200; outputs/eval/cf_a2_demo_siglip_19999/task/
- c2 (demo none): S1 7/50, S2 0/50, O1 0/50, O2 0/50 = 7/200; outputs/eval/cf_a2_demo_siglip_19999/none/
- c3 (demo mismatch): S1 0/50, S2 0/50, O1 0/50, O2 0/50 = 0/200; outputs/eval/cf_a2_demo_siglip_19999/mismatch/
- for comparison cf_a2 c1: S1 35, S2 30, O1 25, O2 48 = 138/200 (outputs/report/CFA2.md)
- demo probe (outputs/report/demo_probe_cf_a2_demo_siglip.txt; cf_a2: images from the other task change 0.0003-0.0006):
  - cf_a2_demo_siglip O2: true demo: MAE 0.0780, change 0.0000 | images from other task: MAE 0.0783, change 0.0017 | states+actions from other task: MAE 0.0981, change 0.0452 | no demo (masked): MAE 0.1520, change 0.1406
  - cf_a2_demo_siglip S1: true demo: MAE 0.1091, change 0.0000 | images from other task: MAE 0.1117, change 0.0056 | states+actions from other task: MAE 0.1306, change 0.1073 | no demo (masked): MAE 0.1487, change 0.1329
  - cf_a2_demo_siglip O1: true demo: MAE 0.1017, change 0.0000 | images from other task: MAE 0.1016, change 0.0014 | states+actions from other task: MAE 0.1212, change 0.0464 | no demo (masked): MAE 0.1823, change 0.1436

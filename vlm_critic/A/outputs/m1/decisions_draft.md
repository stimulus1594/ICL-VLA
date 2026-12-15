# Decisions fixed before any test query is run (draft, finalised into outputs/m1/decisions.json)

1. demo_gx done queries on val / test_seen only for the demos of the 36 LIBERO-40 training tasks (the AUC set); sub on
   all 126 tasks' demos (F1 set). test_unseen: 198 demos (done), 200 (sub).
2. Readout of boundaries: a single time point >= theta at the episode's last time point counts (nothing follows it).
3. theta_done: best balanced accuracy of the val last-frame scores, per set; used for wrong-object (rollout) and false
   alarm / early (each set).
4. Rollout sub time points: every 5 frames plus the last frame (as for the demos).
5. Bootstrap strata = task; clusters: rollout (task, init state), demo_gx episode, branch branch point.
6. Reward models: RoboReward = the done query's top frames as a 1 fps video (wrist not used), expected 1-5 score over the
   digit tokens after "ANSWER:"; SOLE-R1 = static-view first/current composite of the done query's first and last top
   frames, rewardgen's system prompt, greedy, <answer> % (None -> missing); Robometer = the done query's top frames,
   success probability of the last frame (score), progress of the last frame (rho).
7. Critic on rollout: no feature correction (feat_align.npz has no render -> recorded map); readout among crit.evaluate
   candidates by rollout val F1@10 on the sub subset; final progress vs success head chosen by rollout val AUC_end.
8. Subset rule for expensive methods (from the val throughput): see decisions.json.

## 8. Answers to the four questions

### Question 1: losses with the correct, swapped and masked demo; N_swap against masking

Last checkpoint, CF with and video models without the instruction (tables 2.1 and 2.2; 1e-3, 95% CI over query frames):

N_none / N_swap only where the interval of N_swap excludes 0.

| model | train L(correct) | train N_swap | rel | held L(correct) | held N_swap | rel | train N_none / N_swap | held N_none / N_swap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cf_a2_s42 | 0.0629 | +82.0 [+78.5, +85.5] | +130% | 0.1445 | +32.1 [+27.6, +36.9] | +22% | 2.3 | 5.8 |
| cf_a2_demo_siglip_s42 | 0.0645 | +87.5 [+83.9, +91.0] | +136% | 0.1403 | +31.4 [+27.1, +35.8] | +22% | 10.7 | 30.7 |
| cf_a2_full_s42 | 0.0680 | +141.4 [+136.6, +146.1] | +208% | 0.1296 | +39.8 [+34.6, +45.1] | +31% | 0.6 | 0.7 |
| cf_a_s42 | 0.0831 | +143.8 [+139.2, +148.4] | +173% | 0.1295 | +36.9 [+31.6, +42.4] | +28% | 1.3 | 4.1 |
| cf_b_s42 | 0.0451 | +0.4 [+0.2, +0.6] | +1% | 0.1680 | -0.0 [-0.1, +0.1] | -0% | 0.7 | - |
| vid_a_s42 | 0.0650 | +23.8 [+20.8, +26.8] | +37% | 0.1562 | -3.8 [-6.0, -1.6] | -2% | 30.5 | -206.7 |
| vid_a_s43 | 0.0632 | +36.2 [+33.6, +39.0] | +57% | 0.1599 | -3.6 [-6.7, -0.6] | -2% | 7.1 | -67.5 |
| vid_a_ds_s42 | 0.0642 | +22.8 [+20.4, +25.4] | +36% | 0.1536 | -0.6 [-3.0, +2.1] | -0% | 25.8 | - |
| vid_a_robot_s42 | 0.0639 | +25.9 [+23.2, +28.7] | +40% | 0.1525 | +4.1 [+1.3, +6.9] | +3% | 31.6 | 200.0 |
| vid_b_s42 | 0.0504 | +12.0 [+10.1, +14.1] | +24% | 0.1759 | -0.2 [-0.3, -0.1] | -0% | 3.7 | -83.9 |
| vid_b_s43 | 0.0436 | -0.0 [-0.0, +0.0] | -0% | 0.1818 | -0.0 [-0.1, +0.1] | -0% | - | - |
| vid_b_ds_s42 | 0.0508 | +23.8 [+21.1, +26.7] | +47% | 0.1770 | -7.1 [-10.5, -3.8] | -4% | 3.5 | -4.2 |
| vid_b_robot_s42 | 0.0500 | +19.1 [+16.7, +21.7] | +38% | 0.1768 | +0.5 [+0.2, +0.8] | +0% | 4.0 | 65.2 |

- On the training distribution the swapped demo raises the loss (interval above 0) for 12 of 13 models; the exceptions: vid_b_s43.
- On the held-out tasks the paired task's demo raises the loss for 6 of 13 models (cf_a_s42, cf_a2_s42, cf_a2_demo_siglip_s42, cf_a2_full_s42, vid_a_robot_s42, vid_b_robot_s42), lowers it for 4 (vid_a_s42, vid_a_s43, vid_b_s42, vid_b_ds_s42), and leaves it unchanged within the interval for the rest (cf_b_s42, vid_a_ds_s42, vid_b_s43).
- CF* family (cf_a2, cf_a2_demo_siglip, cf_a2_full): train N_swap +82.0 to +141.4 (relative +130% to +208%), held +32.1, +31.4, +39.8 (+22%, +22%, +31%).
- CF-R / CF-P (cf_a, cf_b): train N_swap +0.4 to +143.8 (relative +1% to +173%), held +36.9, -0.0 (+28%, -0%).
- V-R, video demo, context expert as CF* (vid_a s42, s43, vid_a_ds, vid_a_robot): train N_swap +22.8 to +36.2 (relative +36% to +57%), held -3.8, -3.6, -0.6, +4.1 (-2%, -2%, -0%, +3%).
- V-P, video demo, context expert as CF-P (vid_b s42, s43, vid_b_ds, vid_b_robot): train N_swap -0.0 to +23.8 (relative -0% to +47%), held -0.2, -0.0, -7.1, +0.5 (-0%, -0%, -4%, +0%).
- Masking against swapping: N_none is larger than N_swap on the training distribution for 11 of 13 models (not for cf_b_s42, cf_a2_full_s42). The masked-demo loss is cf_a2_demo_siglip_s42 1.000 (15.5x L(correct)), vid_a_s42 0.791 (12.2x L(correct)), vid_a_s43 0.322 (5.1x L(correct)), vid_a_ds_s42 0.654 (10.2x L(correct)), vid_a_robot_s42 0.883 (13.8x L(correct)). None of the models saw a masked demo in training (the demo is always present), so N_none adds the response to an out-of-distribution input to the loss of the information; it is not an estimate of the necessity, and N_swap (a real demo of another task) is the estimator to report.
- Video models with the instruction (table 2.3): training-distribution N_swap with / without it vid_a_s42 +23.5 / +23.8, vid_a_s43 +35.8 / +36.2, vid_a_ds_s42 +22.6 / +22.8, vid_a_robot_s42 +25.4 / +25.9, vid_b_s42 +8.2 / +12.0, vid_b_s43 -0.0 / -0.0, vid_b_ds_s42 +23.6 / +23.8, vid_b_robot_s42 +19.0 / +19.1; L(correct) with / without it 0.0650 / 0.0650, 0.0631 / 0.0632, 0.0642 / 0.0642, 0.0640 / 0.0639, 0.0503 / 0.0504, 0.0418 / 0.0436, 0.0508 / 0.0508, 0.0500 / 0.0500.
  For 6 of the 8 video models the instruction changes L(correct) and N_swap by less than 2% (not for vid_b_s42, vid_b_s43): given a video, they hardly use the instruction, even when the video is of another task. They were trained with the instruction dropped half of the time and the video always present.

### Question 2: step 10k against step 20k

| model | train 10k | train 20k | held 10k | held 20k |
| --- | --- | --- | --- | --- |
| cf_a_s42 | +127.4 | +143.8 | +30.9 | +36.9 |
| cf_b_s42 | +0.3 | +0.4 | +0.0 | -0.0 |
| cf_a2_s42 | +62.6 | +82.0 | +28.5 | +32.1 |
| cf_a2_demo_siglip_s42 | +68.9 | +87.5 | +28.5 | +31.4 |
| cf_a2_full_s42 | +117.6 | +141.4 | +30.8 | +39.8 |
| vid_a_s42 | +17.4 | +23.8 | +0.1 | -3.8 |
| vid_a_s43 | +27.2 | +36.2 | +2.5 | -3.6 |
| vid_a_ds_s42 | +17.5 | +22.8 | +1.8 | -0.6 |
| vid_a_robot_s42 | +19.2 | +25.9 | +6.4 | +4.1 |
| vid_b_s42 | +6.1 | +12.0 | -0.1 | -0.2 |
| vid_b_s43 | +0.0 | -0.0 | -0.0 | -0.0 |
| vid_b_ds_s42 | +14.5 | +23.8 | -2.7 | -7.1 |
| vid_b_robot_s42 | +12.1 | +19.1 | +0.4 | +0.5 |

- Training distribution: N_swap is higher at 20k than at 10k (non-overlapping intervals) for 11 of 13 models (cf_a_s42, cf_a2_s42, cf_a2_demo_siglip_s42, cf_a2_full_s42, vid_a_s42, vid_a_s43, vid_a_ds_s42, vid_a_robot_s42, vid_b_s42, vid_b_ds_s42, vid_b_robot_s42; 20k / 10k = 1.13 to 1.98), lower for 0 (none).
- Held-out tasks: higher at 20k for 0 (none), lower for 2 (vid_a_s42, vid_a_s43), otherwise unchanged within the intervals.
- icl RICL-pi0.5 v2 (probe gap, random frames): 0.0103 at 1k, 0.0060 at 2k, 0.0040 at 5k, 0.0024 at 10k, i.e. 77% lower at 10k than at 1k. The metrics differ (action error of a retrieval model against the flow-matching loss of a demo model), so only the direction compares: the v2 dependence decayed over training, while the training-distribution dependence of the demo models here grew from 10k to 20k; on the held-out tasks it changed little, the only significant changes being decreases.

### Question 3: does N_swap predict c1 - c3 on the held-out tasks?

- Across the 12 models: Spearman rho = 0.46 (95% CI -0.22 to 0.80, permutation p = 0.138) with the training-distribution N_swap, and rho = 0.85 (0.50 to 0.98, p = 0.001) with the held-out N_swap.
- Within the CF models (4): rho = 0.40 (-1.00 to 1.00, p = 0.748) with the training N_swap, 0.20 (-1.00 to 1.00, p = 0.916) with the held-out N_swap.
- Within the video models (8): rho = -0.12 (-0.78 to 0.74, p = 0.780) with the training N_swap, 0.81 (0.09 to 1.00, p = 0.018) with the held-out N_swap.
- Per held-out task (48 model-task pairs, not independent): rho = 0.65 (0.41 to 0.82).

Reading:

- The two models without a dependence, cf_b_s42 (N_swap train +0.4, held -0.0), vid_b_s43 (N_swap train -0.0, held -0.0), have no gain (c1 - c3 = 4, 3). The other ten, with a dependence on the training distribution of +12.0 to +143.8, have c1 - c3 from -27 to 145: a dependence learned on the training tasks appears to be needed for a gain, but its size does not tell how large the gain is.
- CF models: the two largest gains, cf_a2_demo_siglip_s42 (145) and cf_a2_s42 (138), have training N_swap +87.5 and +82.0; cf_a_s42 has a larger one (+143.8, held +36.9) but gains only 34: with the correct demo it succeeds in 0 and 0 of 50 episodes on S1 and S2 (c1 total 34), so its demo dependence comes without the ability to carry out the new task. Within the CF models (4 points) neither N_swap orders the gains (rho 0.40 and 0.20).
- Video models: the training-distribution N_swap does not order the gains (rho -0.12); the largest one, vid_a_s43 (+36.2), goes with c1 - c3 = -4. Their training-distribution dependence sits in the tasks whose scene is shared (section 5): it is the task identity read from the video where the scene is ambiguous, and it does not carry over to new tasks. The held-out N_swap does order them (rho 0.81): vid_a_robot_s42, the video model with the largest gain (81; the next is 11), has the largest held-out N_swap (+4.1), and vid_b_ds_s42, the one that does better with the paired task's video (c1 - c3 = -27), has the most negative (-7.1).
- The held-out N_swap is measured on the held-out tasks themselves, with the same demos as the closed loop, so it is an offline proxy of c1 - c3 rather than a prediction from the training data: it needs recorded demonstrations of the new tasks, but no rollouts.
- Against the E0.1 criterion of the plan (Spearman rho > 0.6 supports H1): with the training-distribution N_swap rho is 0.46, below 0.6, and its 95% interval (-0.22 to 0.80, 12 models) includes 0, so these models do not support the claim that the necessity measured on the training distribution predicts the gain on new tasks. With the held-out N_swap rho is 0.85 (0.50 to 0.98).

### Same-scene against random swap: dependence on which task, or on the content of the demo?

- On the 960 frames of the same-scene tasks, the demo of another task in the same scene raises the loss more than a random other-task demo for 10 of the 11 models whose random swap raises the loss there by more than 5% (difference +11.7 to +35.4; table 5); for cf_a_s42 the difference is +3.8 [-6.3, +13.9]. The other models, cf_b_s42, vid_b_s43, hardly depend on the demo. A wrong demo that shows the current scene misleads more than one that shows another scene; a reading consistent with this is that the models take the task from the demo and partly discount a demo whose scene does not match the observation.
- Video models: random swap on the same-scene tasks vid_a_s42 +62.2, vid_a_s43 +73.4, vid_a_ds_s42 +55.2, vid_a_robot_s42 +62.5, vid_b_s42 +34.7, vid_b_ds_s42 +59.2, vid_b_robot_s42 +49.5; on the other 24 tasks, whose scene identifies the task, +4.6, +17.7, +6.7, +7.5, +0.7, +6.1, +3.9 (2% to 24% of the same-scene value). Their dependence is about which task to do, and it is mostly where the observation cannot tell which task it is.
- CF models with a dependence (robot demo with states and actions, with the instruction): on the other 24 tasks cf_a_s42 +123.6, cf_a2_s42 +58.7, cf_a2_demo_siglip_s42 +63.6, cf_a2_full_s42 +122.6, i.e. 46% to 68% of their value on the same-scene tasks. Even where scene and instruction fix the task, a demo of another task raises the loss a lot, so these models also read the content of the demo (its trajectory), not only which task it shows.

### Question 4: B0 on the same frames (reference for N_pair)

- L_B0: step 10000: train 0.0654, held 0.1311; step 20000: train 0.0419, held 0.1677; step 29999: train 0.0286, held 0.2181. B0's loss on the held-out tasks rises with training while it falls on the training distribution; the demo models' held-out L(correct) also rises from 10k to 20k for 12 of 13 models (table 2.2), so the comparison depends on the checkpoint.
- L_B0(20000) - L_model(correct) at 19999 (1e-3): cf_a_s42 train -41.2, held +38.2; cf_b_s42 train -3.2, held -0.4; cf_a2_s42 train -21.0, held +23.1; cf_a2_demo_siglip_s42 train -22.6, held +27.4; cf_a2_full_s42 train -26.1, held +38.1; vid_a_s42 train -23.2, held +11.5; vid_a_s43 train -21.3, held +7.7; vid_a_ds_s42 train -22.4, held +14.0; vid_a_robot_s42 train -22.0, held +15.2; vid_b_s42 train -8.5, held -8.2; vid_b_s43 train -1.7, held -14.1; vid_b_ds_s42 train -8.9, held -9.3; vid_b_robot_s42 train -8.1, held -9.1.
- B0 has the lower loss on the training distribution for 13 of 13 models and the higher loss on the held-out tasks for 8 of 13.
- Against B0's last checkpoint (29999) instead: cf_a_s42 train -54.4, held +88.6; cf_b_s42 train -16.4, held +50.1; cf_a2_s42 train -34.3, held +73.6; cf_a2_demo_siglip_s42 train -35.9, held +77.8; cf_a2_full_s42 train -39.4, held +88.6; vid_a_s42 train -36.4, held +62.0; vid_a_s43 train -34.5, held +58.2; vid_a_ds_s42 train -35.6, held +64.5; vid_a_robot_s42 train -35.3, held +65.6; vid_b_s42 train -21.7, held +42.3; vid_b_s43 train -15.0, held +36.4; vid_b_ds_s42 train -22.1, held +41.1; vid_b_robot_s42 train -21.3, held +41.3.
- These differences are not N_pair. B0 differs from every demo model in more than the demo input: it fine-tunes all of pi0.5 (Gemma 2B, the whole Gemma-300M action expert and SigLIP), while the demo models keep the action expert frozen with LoRA (except cf_a2_full) and train the context expert and the demo encoders; B0 runs a 30k-step cosine schedule, so its 20000 checkpoint is two thirds into the schedule while the demo models' 19999 is at the end of theirs; and its prefix has no demo tokens. A negative difference on the training distribution therefore does not show that the demo is useless there, and a positive one on the held-out tasks mixes the value of the demo with the different recipe. The real N_pair needs a demo model and the same model with the demo removed, trained with one recipe (the ablation planned for A, GOAL.md 8).


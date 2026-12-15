# Plan for the next draft (written 2026-12-03 07:20 UTC)

The draft in `main.tex` tells two shortcuts (replay; memorised identity) and runs to page 11. The results of 12-03
(PROGRESS.md 03:55-07:10) add a third shortcut and change the method. The next draft follows this outline; numbers marked
(pending) come from the runs scheduled in PLAN.md 8.4.

## Thesis

A demonstration-conditioned policy reads from its demonstration only what nothing else in its training pairs provides.
Each way in which the pairs provide it elsewhere is a shortcut, and each has a measurable signature and a data fix:

| shortcut | what substitutes for what | condition in the pairs | signature at test | fix in the data |
| --- | --- | --- | --- | --- |
| replay | the demonstration's trajectory replaces looking at the scene (where) | demonstration and target share the layout: layout necessity 0 (Prop. coupled) | moved target: robot goes to the old place; swap: grasps what stands there | pair across layouts (re-arranged demonstrations) |
| scene recognition | the scene (or instruction) replaces the demonstration (what) | task-specific scenes: m = k(o), context necessity 0 (Prop. scene) | another task's demonstration in a training scene: robot does the scene's task (probe) | identity groups that also destroy the composition; optionally shuffled scenes |
| memorised identity | a stored look of each target replaces matching (which object) | a fixed cue identifies each task's target (Prop. identity) | new object: robot grasps a training target | re-draw every cue within a share of the pairs |
| distractor avoidance | a stored "never a target" replaces matching | some cues occur only on distractors | object that was a distractor in training is avoided (N1 vs O1; toy bank) | let every cue be a target's on some re-drawn pairs |
| natural-look fallback (12-03 13:30 as "local position"; revised 12-04 13:30) | "the object at the demonstrated spot" replaces matching, but only in natural-looking scenes | matching is needed only in texture-randomised groups, which look different from natural scenes; in every natural-look pair the target is the task's own, so the task names a memorised look (41% of the group pairs involve a swap, so position is not the reason) | follows a 10 cm shift, but after a swap takes the object now on the old spot (final, two seeds: 62, 75 / 100; probes: demonstrated spot 26-44 / 50); offline it finds the target in 77-86% of swapped training pairs, also for procedural textures it never saw (App. pairfit) | natural-look groups whose target category varies with the group (v9, rl_mate_nat_shf); toy R4d (`--style_flag`) tests whether a recognisable re-drawing alone reproduces the failure |

## Sections (8 pages)

1. Introduction (1 p). The replay test on the released ContextFlow and our reproduction (Fig. 1). The thesis and the table above
   in two sentences. Contributions: the tests (layout perturbations, first-grasp attribution, the scene-versus-demonstration
   probe), the necessity analysis, the data recipe with controls, the two-dimensional model.
2. The replay test (1 p): Table 1 (released ContextFlow, CF*, CF*+DS, V-R, B1, open-loop replay). Editing the trajectory moves
   the robot (one sentence; Table 2 to the appendix). DINO / oracle trajectory transfer to the appendix.
3. What the pairs make necessary (1.25 p): layout necessity (Def., Props. coupled / decoupled, jitter bound), the linear model
   in three sentences (Prop. linear, proof and Monte Carlo in the appendix), context necessity with task-identifying scenes
   (Prop. scene), identity necessity (Prop. identity; Prop. idlinear to the appendix), replayability across datasets (one
   sentence, table in the appendix).
4. Training pairs that make the demonstration necessary (0.75 p): re-arranged demonstrations and decoupled pairs; identity groups
   (one paragraph for the v2-v5 sequence, details and statistics in the appendix); held-out cues on group targets; shuffled
   scenes. One figure with example groups.
5. Experiments (2.75 p).
   5.1 Two-dimensional model (0.75 p): one figure, panels (a) coupling share, (b) jitter, (c) replayability, (d) kept cue,
   (e) bank looks / held-out cues, (f) task scenes and probe. Text: one sentence per panel.
   5.2 LIBERO (2 p): Table main (pairing rule: CF*, CF*-LC, CF*-LD on training-task shifts / swaps and held-out tasks);
   Table probe (scene-versus-demonstration: CF* replays, decoupled models do the scene's task, the final model follows the
   demonstration (pending)); Table held-out (O1, O2, N1-N3 with first grasps: the 2 x 2 of held-out cues x shuffled scenes
   (pending), CF*, B1, replay); one paragraph on the second seed (pending).
6. Related work (0.5 p): one-shot / in-context imitation; LIBERO-PRO, RageVLA and memorisation in instruction VLAs; shortcuts
   and underspecification; MimicGen-style generation.
7. Limitations and conclusion (0.25 p).

## Moves to the appendix

Table 2 (re-targeted demonstration), trajectory-transfer baselines, the retrieval paragraph, the R8 table, Prop. idlinear,
the linear model's proof and Monte Carlo, the group statistics of v2-v6, the per-task tables, the toy's details.

## Open results the draft waits for (updated 2026-12-05 13:20)

- v9 rl_mate_nat_shf (CF*-LDNS) is in Table main, the abstract, the introduction and Sec. 5.2 ("Natural-look groups"):
  held-out swaps 22/100 (O2 20/50), O1 swap 2/50, N1-N3 swaps 4/150; better at 10k (O2 swap 33/50). Its seed 43 is
  evaluated about 18:00 (Table main row "seed 43" appears by itself; abstract "22 of 100" becomes a range).
- v10 rl_mate_rtx_shf (CF*-LDRS, re-textured natural-mesh groups; rows prepared in all tables): 10k checks about 23:30,
  final about 06:30 (12-06), time course at 4k / 8k / 12k / 16k (scripts/timecourse.sh). If N1-N3 swaps rise well above
  4/150 it becomes the last step of Sec. 5.2 and of the abstract; if not, the swap stays the stated limitation with the
  offline evidence (App. pairfit: v9 follows the demonstrated place in 64 of 140 swap samples of the re-textured groups,
  CF* in 124) and the fading of matching with training.
- Toy time course (toy/runs/tc_*): does transfer to unseen tasks peak early and fade when a kept cue or a bank of looks
  allows memorisation? Possible appendix figure.

## Open results of 2026-12-04 13:30 (done)

- v9 rl_mate_nat_shf (GPUs 4-7 from about 15:00; 10k checks about 22:00), v7 rl_mate_held_shf_sw (GPUs 0-3; 10k about 21:00),
  toy R4d (about 15:00). If v9 fixes the held-out swaps: it becomes the final model (Table main row, abstract, intro), its
  second seed follows (logs/next_after_rl_dec_s43.sh), and the theory gets a corollary of Prop. identity: matching is forced
  only on the pairs where identity is re-drawn, so when re-drawn pairs can be recognised (style), natural-look pairs must
  re-draw too. If not: the swap stays the stated limitation, with the pair-fit evidence.
- Second seeds: rl_cpl s43 (evaluated about 15:00), rl_dec s43 (GPUs 0-3 after v7).

## Open results of 2026-12-03 11:40 (done)

- rl_mate_held_shf (GPUs 0-3): 10k checks (O1/O2 with and without instruction, R9, probe) about 12:05-13:05; final about 18:30-19:00,
  evaluation and probe about 21:00; if it transfers, its seed 43 next on GPUs 0-3.
- rl_same final: does not transfer (O1 0/50, O2 1/50; first grasps at the cream cheese / butter). Its R9 / R8 cells and probe about 13:00.
- rl_mate_held (no shuffled scenes; GPUs 4-7): starts about 13:00, trained about 00:00, then evaluation and probe; then rl_cpl seed 43.

## Length (2026-12-03 11:40)

Main text ends at the bottom of page 9's left column (8.5 pages; limit 8). Already moved to the appendix: Fig. gen, Table toy,
Prop. linear, the replayability details. Still to cut about 0.6 page once the final result is in: Table main to the pairing-rule
rows plus the final model, Table heldobj to one row per kind of group, intro paragraph 3, the conclusion.

# D candidate-final2 full replay

Candidate-final2 (`bdf11ef9795a276afa3b1bfc66c691a47182deff8f6eeb9975e1392e6c382bf3`) was evaluated on the complete D grid: 2 sources × 10 tasks × 15 initial states × 5 requested angles = 1,500 unique cells. The evaluator used the same policy for the first attempt and retries, kept the angle outside the policy input (`angle_policy_input=false`), and ran a 300-step cap for every selected trajectory.

The replay was resumed across six worker directories. There are 1,580 raw rows and 80 duplicate cells. The independent recount reads nested worker files, excludes the old `formal-final1-cap5*` and `final2-skip-index*` artifacts, and keeps the later full-cap row for each duplicate. It therefore retains exactly 1,500 cells: 750 human and 750 robot, with 150 rows per task, 100 per initial state, and 300 per angle.

The recount found zero parse errors, zero schema errors, zero non-finite trajectories, and no evaluator error rows. It verified 1,500 first attempts and 1,499 trajectories for each retry arm; the one first-success cell correctly has no retry arms. Outcomes were:

- first: 1 success / 1,500 cells;
- history: 1 success / 1,499 retries;
- reset: 0 successes / 1,499 retries;
- mismatch: 1 success / 1,499 retries.

The three selected successful trajectories are `human/spatial03/init38/angle0` in
history (256 steps), `robot/goal08/init41/angle18` on the first attempt (184
steps), and `robot/goal08/init42/angle18` in mismatch (185 steps). They are
reported as observed evaluator outcomes; no claim is made that these isolated
cells measure generalization.

The complete machine-readable audit is [`D/audit/d_final2_full_recount.json`](../audit/d_final2_full_recount.json). It records every selected duplicate and the source row that was retained. This is a complete D replay denominator and a real negative/positive mixed result; it does not establish a general capability rate or an exact D-to-B paired effect. The E51 retry target still has no provable exact converted-B scene key, so D results must not be described as exact B-target pairing.

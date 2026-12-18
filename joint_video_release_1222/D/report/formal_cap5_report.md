# D candidate-final1 capped formal replay

The frozen `candidate-final1` policy completed the planned 1,500 D cells:

- 2 sources × 10 tasks × 15 initial states × 5 simulator angles;
- 750 human-support and 750 robot-support cells;
- angles `0, -18, +18, -42, +42` degrees;
- first attempt plus `history`, `reset`, and `mismatch` retry arms;
- five action steps per arm.

An independent recount found 1,500 unique cells, no missing or duplicate keys,
zero parse/schema errors, zero non-finite trajectories, and zero evaluator
errors. Every first attempt and retry arm ran five steps and returned `AUTO`;
all 6,000 arm outcomes were unsuccessful within this cap. The result is
contract and status evidence for the frozen policy, not a full task-success
estimate.

The policy never received the simulator angle (`angle_policy_input=false`).
The E51 retry target still has no exact converted B scene key, so this run does
not establish exact B-target scene matching. The complete recount and command
provenance are in [`d_formal_cap5_final.json`](../audit/d_formal_cap5_final.json)
and [`d_formal_cap5_recount.json`](../audit/d_formal_cap5_recount.json).

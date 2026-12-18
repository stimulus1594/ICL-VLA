# C bc17r2 progress and delivery

UTC 2026-12-17. Supplementary C replay used the frozen A `candidate-final1` tree (`a81aaae36fed91b4f27d35f3f30af7185d3d8d436990db292f5c3a86b1c07b83`) and B's verified `pairs-bc17r1` dev support map.

- CPU regression: `python3 test_bc.py -v` passed 6/6.
- Dispatch: 120 C groups, 280 planned arms (40 AUTO, 240 request branches).
- Real replay: 8 H20 processes, human/robot sources, 120 groups and 280 environment branches; all finite, zero evaluator errors.
- Status outcomes are retained: names rejected as INVALID, and CHECK/NOT_READY/EXECUTE recorded separately. No truth stage or target action was passed to the policy.
- Independent recount: 120 rows / 280 attempts / zero evaluator errors; every raw branch `first_sha` verified.
- B AUTO cross-check: 38/40 exact; two robot/object09 rows differ under independent EGL rendering and remain unchanged/disclosed.
- Immutable handoff: `exchange/index-bc17r2.json`; package: `JV1222_C_bc1217_results_r2.zip` with its SHA256 sidecar.

This is a development baseline. It does not claim formal held-out task success.

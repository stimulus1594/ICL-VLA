# C bc17 real replay delivery

- candidate-final1 tree: `a81aaae36fed91b4f27d35f3f30af7185d3d8d436990db292a0bf8429f13f76e62`
- 40 AUTO groups + 80 request groups × 3 branches = 280 planned arms; 120 JSONL groups.
- human: 20 AUTO + 60 request arms; robot: 20 AUTO + 60 request arms.
- all rows finite; evaluator errors: 0.
- request/name/wrong ordinal refusals and NOT_READY/CHECK are retained as outcomes, not treated as program failures.
- task success is not claimed beyond the recorded environment booleans; this is a development baseline.
- independent B AUTO cross-check: 38/40 exact; 2 robot/object09 rows differ under the independent EGL renderer and are disclosed in `audit_real_v2/auto_crosscheck.json`.

Raw worker streams are in `raw/`; the report is generated from them by the independent recount script.

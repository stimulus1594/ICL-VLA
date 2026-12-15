# EMA experiment (ContextFlow-pi0.5, c1: correct demo, 50 trials per task, Wilson 95% in brackets)

## CF-A

| Model | S1 | S2 | O1 | O2 | held-out (200) | training tasks (200) |
|---|---|---|---|---|---|---|
| no EMA (baseline run) | 0/50 [0, 7] | 0/50 [0, 7] | 13/50 [16, 40] | 21/50 [29, 56] | 34/200 [12, 23] | 167/200 [78, 88] |
| EMA 0.999 weights | 2/50 [1, 13] | 7/50 [7, 26] | 16/50 [21, 46] | 18/50 [24, 50] | 43/200 [16, 28] | 161/200 [74, 85] |
| raw weights of the EMA run | 3/50 [2, 16] | 7/50 [7, 26] | 9/50 [10, 31] | 12/50 [14, 37] | 31/200 [11, 21] | 158/200 [73, 84] |

| a vs b | set | only a succeeds | only b succeeds | pairs | p (McNemar) |
|---|---|---|---|---|---|
| cf_a_ema/c1 vs cf_a_ema_raw/c1 | held-out | 34 | 22 | 200 | 0.141 |
| cf_a_ema/c1 vs cf_a_ema_raw/c1 | training | 32 | 29 | 200 | 0.798 |
| cf_a_ema/c1 vs cf_a/c1 | held-out | 34 | 25 | 200 | 0.298 |
| cf_a_ema/c1 vs cf_a/c1 | training | 21 | 27 | 200 | 0.471 |
| cf_a_ema_raw/c1 vs cf_a/c1 | held-out | 20 | 23 | 200 | 0.761 |
| cf_a_ema_raw/c1 vs cf_a/c1 | training | 17 | 26 | 200 | 0.222 |

## CF-B

| Model | S1 | S2 | O1 | O2 | held-out (200) | training tasks (200) |
|---|---|---|---|---|---|---|
| no EMA (baseline run) | 24/50 [35, 61] | 7/50 [7, 26] | 0/50 [0, 7] | 0/50 [0, 7] | 31/200 [11, 21] | 193/200 [93, 98] |
| EMA 0.999 weights | 8/50 [8, 29] | 17/50 [22, 48] | 0/50 [0, 7] | 1/50 [0, 10] | 26/200 [9, 18] | 189/200 [90, 97] |
| raw weights of the EMA run | 5/50 [4, 21] | 12/50 [14, 37] | 0/50 [0, 7] | 0/50 [0, 7] | 17/200 [5, 13] | 188/200 [90, 97] |

| a vs b | set | only a succeeds | only b succeeds | pairs | p (McNemar) |
|---|---|---|---|---|---|
| cf_b_ema/c1 vs cf_b_ema_raw/c1 | held-out | 12 | 3 | 200 | 0.035 |
| cf_b_ema/c1 vs cf_b_ema_raw/c1 | training | 10 | 9 | 200 | 1.000 |
| cf_b_ema/c1 vs cf_b/c1 | held-out | 15 | 20 | 200 | 0.500 |
| cf_b_ema/c1 vs cf_b/c1 | training | 4 | 8 | 200 | 0.388 |
| cf_b_ema_raw/c1 vs cf_b/c1 | held-out | 11 | 25 | 200 | 0.029 |
| cf_b_ema_raw/c1 vs cf_b/c1 | training | 5 | 10 | 200 | 0.302 |


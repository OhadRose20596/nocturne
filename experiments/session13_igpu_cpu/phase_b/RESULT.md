| config | layout | K | layers on the Surface | predicted, gated | measured mean (min to max) | the runs | error % | predicted, profiles as measured | error % | ms per decode step |
|---|---|---|---|---|---|---|---|---|---|---|
| `D1_c_k1` | m5 0-8 / air 8-18 / surface 18-20 / gtx 20-28 | 1 | 2 | 2.96 | 2.09 (2.09 to 2.09) | 2.09 | +42 | 4.02 | +92 | 434 |
| `D1_n1_k1` | m5 0-8 / air 8-17 / gtx 17-27 / surface 27-28 | 1 | 1 | 2.62 | 2.07 (2.07 to 2.07) | 2.07 | +27 | 3.92 | +89 | 467 |
| `D1_n3_k1` | m5 0-8 / air 8-17 / surface 17-20 / gtx 20-28 | 1 | 3 | 2.52 | not run | | | | | |
| `D1_c_k3` | m5 0-7 / gtx 7-17 / air 17-27 / surface 27-28 | 3 | 1 | 4.56 | not run | | | | | |
| `D2_c_k3` | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 0 | 16.36 | 13.98 (12.20 to 15.11) | 12.20, 14.63, 15.11 | +17 | 19.50 | +39 | 106 |
| `D2_p3_k3` | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 0 | 16.18 | 15.31 (14.06 to 16.80) | 16.80, 15.07, 14.06 | +6 | 19.21 | +25 | 95 |
| `D2_four_k3` | m5 0-11 / air 11-17 / surface 17-18 / gtx 18-28 | 3 | 1 | 9.35 | not run | | | | | |
| `D2_s0_k1` | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 0 | 6.00 | 5.42 (4.94 to 5.93) | 4.94, 5.39, 5.93 | +11 | 7.08 | +31 | 175 |
| `D2_s1_k1` | m5 0-11 / surface 11-12 / gtx 12-25 / air 25-28 | 1 | 1 | 3.76 | not run | | | | | |
| `Q5_f32_k1` | m5 0-11 / surface 11-12 / gtx 12-25 / air 25-28 | 1 | 1 | 3.18 | not run | | | | | |
| `D2_s2_k1` | m5 0-11 / surface 11-13 / gtx 13-26 / air 26-28 | 1 | 2 | 3.08 | not run | | | | | |
| `D2_s3_k1` | m5 0-11 / surface 11-14 / gtx 14-27 / air 27-28 | 1 | 3 | 2.61 | not run | | | | | |
| `D3_c_k1` | surface 0-1 / m5 1-11 / air 11-20 / gtx 20-28 | 1 | 1 | 3.63 | not run | | | | | |

Compute per decode step and host, measured (compute plus host copy, mean of the runs) over planned U_h, ms:

| config | K | m5 | air | gtx | surface |
|---|---|---|---|---|---|
| `D1_c_k1` | 1 | 47 / 44 | 69 / 66 | 41 / 33 | 193 / 124 |
| `D1_n1_k1` | 1 | 47 / 44 | 63 / 60 | 43 / 33 | 202 / 196 |
| `D2_c_k3` | 3 | 47 / 55 | 48 / 53 | 37 / 40 |  |
| `D2_p3_k3` | 3 | 45 / 55 | 47 / 55 | 36 / 39 |  |
| `D2_s0_k1` | 1 | 58 / 60 | 44 / 42 | 42 / 42 |  |

Gates:

- G1 in D1, K = 1: `{"sweep": {"D1_n1_k1": [1, 2.07, 2.07, 2.07, 1], "D1_c_k1": [2, 2.09, 2.09, 2.09, 1]}, "measured_best": "D1_c_k1", "layers_best": 2, "layers_planner": 2, "within_2_layers": true, "planner_not_clearly_slower": true, "holds": true, "strict_holds": true}`
- G1 in D2, K = 1: `{"state": "not decided: runs are missing", "have": ["D2_s0_k1"]}`
- G2: `{"configs": 5, "median_abs_error_pct": 17.0, "with_surface": 34.2, "without_surface": 10.8, "raw_profiles": {"all": 39.4, "with_surface": 90.7, "without_surface": 30.7}, "holds": true}`
- G3: `{"state": "not decided: runs are missing"}`

Runs that are not completed, not valid, throttled, or miss the token criterion: [["D1_n3_k1_r1_surface_dropped", "error", null, null, null, null], ["D1_c_k3_r1_aborted", "preflight_failed", null, null, null, null]].

CPU of the Surface over 2 runs, MHz at the start: 1184 to 2074; at the end: 1431 to 1561 (nominal 1800).

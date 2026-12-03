| config | layout | K | predicted tok/s | measured mean (min to max, n) | error % | compute ms per token, measured against planned U_h |
|---|---|---|---|---|---|---|
| C1_r1_k1 | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 5.91 | 5.73 (5.12 to 6.20, 3) | +3 | air 44 / 42, gtx 43 / 42, m5 54 / 60 |
| C1_r2_k1 | m5 0-11 / air 11-18 / gtx 18-28 | 1 | 5.79 | 5.82 (5.45 to 6.13, 3) | -1 | air 48 / 47, gtx 40 / 39, m5 54 / 60 |
| C1_r3_k1 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 1 | 1.80 | 2.43 (2.39 to 2.46, 3) | -26 | air 167 / 178, gtx 109 / 171, m5 57 / 60 |
| C1_p3_k1 | m5 0-10 / gtx 10-22 / air 22-28 | 1 |  | 5.59 (5.39 to 5.88, 3) |  | air 55, gtx 38, m5 50 |
| C1_r1_k3 | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 15.87 | 17.52 (15.18 to 18.75, 3) | -9 |  |
| C1_r2_k3 | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 15.78 | 14.42 (12.48 to 17.78, 3) | +9 |  |
| C1_r3_k3 | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 2.11 | 2.79 (2.65 to 2.90, 3) | -24 |  |
| C2_a_k1 | m5 0-18 / gtx 18-28 | 1 | 6.58 | 7.42 (7.36 to 7.46, 3) | -11 | gtx 38 / 39, m5 83 / 98 |
| C2_a_k3 | m5 0-18 / gtx 18-28 | 3 | 10.00 | 12.94 (12.80 to 13.06, 3) | -23 |  |
| C3_a_k2 | TP(m5 18h + gtx 10h) 0-19 / air 19-28 | 2 | 1.93 | 2.20 (2.01 to 2.38, 3) | -12 |  |
| C3_pp_k3 | m5 0-19 / air 19-28 | 3 | 9.41 | 12.37 (12.12 to 12.62, 3) | -24 |  |
| C4_a_k1 | m5 0-46 / gtx 46-64 | 1 | 0.065 | 0.060 (0.060 to 0.060, 1) | +8 | gtx 2292 / 2396, m5 14249 / 12979 |

- B1, C1 at K = 1: holds; the choice C1_r1_k1, no other layout is clearly faster
- B1, C1 at K = 3: holds; the choice C1_r1_k3, no other layout is clearly faster
- B1, C2 at K = 1: holds; the choice C2_a_k1, no other layout is clearly faster
- B1, C2 at K = 3: fails; the choice C2_a_k3, clearly faster: C1_r1_k3
- B1, C3 at K = 2: holds; the choice C3_a_k2, no other layout is clearly faster
- B2: median absolute error 11.3 percent over 11 configs, limit 20: holds

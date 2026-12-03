| config | case | what | form | layout | K | predicted tok/s (gated) | with the raw profile (not gated) |
|---|---|---|---|---|---|---|---|
| C1_r1_k1 | C1 | the choice | PP | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 5.91 | 6.96 |
| C1_r2_k1 | C1 | row 2 of the table | PP | m5 0-11 / air 11-18 / gtx 18-28 | 1 | 5.79 | 6.83 |
| C1_r3_k1 | C1 | row 3 of the table | hybrid | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 1 | 1.80 | 1.87 |
| C1_p3_k1 | C1 | the hand placement P3 of session 11 at K = 1; comparison only, no prediction | PP | m5 0-10 / gtx 10-22 / air 22-28 | 1 |  |  |
| C1_r1_k3 | C1 | the choice | PP | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 15.87 | 18.70 |
| C1_r2_k3 | C1 | row 2 of the table | PP | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 15.78 | 18.76 |
| C1_r3_k3 | C1 | row 3 of the table | hybrid | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 2.11 | 2.16 |
| C2_a_k1 | C2 | the choice (two hosts) | PP | m5 0-18 / gtx 18-28 | 1 | 6.58 | 7.91 |
| C2_a_k3 | C2 | the choice (two hosts) | PP | m5 0-18 / gtx 18-28 | 3 | 10.00 | 12.83 |
| C3_a_k2 | C3 | the choice (K asked 3, K used 2) | hybrid | TP(m5 18h + gtx 10h) 0-19 / air 19-28 | 2 | 1.93 | 2.00 |
| C3_pp_k3 | C3 | the best pipeline without gtx; it needs the M5 budget of C2 (11.0 GB), so it is not a candidate of the C3 table | PP | m5 0-19 / air 19-28 | 3 | 9.41 | 12.07 |
| C4_a_k1 | C4 | the choice, recommended K; the 32B profiles are not calibrated | PP | m5 0-46 / gtx 46-64 | 1 | 0.065 |  |

Budgets of D1 and D3 (GB): {'m5': 5.25, 'gtx': 5.25, 'air': 5.25, 'surface': 2.13}. Budgets of D2 (GB): {'m5': 7.0, 'gtx': 6.5, 'air': 6.0, 'surface': 2.13}.

| config | case | what | layout | K | layers on the Surface | predicted tok/s (gated) | predicted with the raw profiles (not gated) | tau1 ms | U_h ms per token | R(1..4) | bottleneck |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D1_c_k1 | D1 | the planner's choice (K asked 1, K used 1) | m5 0-8 / air 8-18 / surface 18-20 / gtx 20-28 | 1 | 2 | 2.96 | 4.02 | 287 | m5 44, air 66, surface 124, gtx 33 | 3.48 | 1 request in flight, 287 ms per token each |
| D1_n1_k1 | D1 | the best pipeline with 1 layers on the Surface | m5 0-8 / air 8-17 / gtx 17-27 / surface 27-28 | 1 | 1 | 2.62 | 3.92 | 352 | m5 44, air 60, gtx 33, surface 196 | 2.84, 5.11, 5.11, 5.11 | 1 request in flight, 352 ms per token each |
| D1_n3_k1 | D1 | the best pipeline with 3 layers on the Surface | m5 0-8 / air 8-17 / surface 17-20 / gtx 20-28 | 1 | 3 | 2.52 | 3.39 | 325 | m5 44, air 60, surface 168, gtx 33 | 3.08, 5.96, 5.96, 5.96 | 1 request in flight, 325 ms per token each |
| D1_c_k3 | D1 | the planner's choice (K asked 3, K used 3) | m5 0-7 / gtx 7-17 / air 17-27 / surface 27-28 | 3 | 1 | 4.56 | 8.33 | 354 | m5 39, gtx 33, air 66, surface 196 | 2.82, 5.11, 5.11 | surface computes 196 ms per token |
| D2_c_k3 | D2 | the planner's choice | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 0 | 16.36 | 19.50 | 162 | m5 55, air 53, gtx 40 | 6.17, 12.35, 18.30, 18.30 | m5 computes 55 ms per token |
| D2_p3_k3 | D2 | the hand placement P3 of session 11 with three slots (P3_s3) | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 0 | 16.18 | 19.21 | 164 | m5 55, gtx 39, air 55 | 6.11, 12.22, 18.16, 18.16 | air computes 55 ms per token |
| D2_four_k3 | D2 | the best pipeline over four hosts (the Surface with the planner's best share) | m5 0-11 / air 11-17 / surface 17-18 / gtx 18-28 | 3 | 1 | 9.35 | 11.83 | 240 | m5 60, air 40, surface 79, gtx 40 | 4.17, 8.35, 12.52, 12.59 | 3 requests in flight, 240 ms per token each |
| D2_s0_k1 | D2 sweep | the sweep: 0 layers on the Surface, the other hosts in the same order | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 0 | 6.00 | 7.08 | 159 | m5 60, gtx 42, air 42 | 6.28, 12.57, 16.66, 16.66 | 1 request in flight, 159 ms per token each |
| D2_s1_k1 | D2 sweep | the sweep: 1 layers on the Surface, the other hosts in the same order | m5 0-11 / surface 11-12 / gtx 12-25 / air 25-28 | 1 | 1 | 3.76 | 5.18 | 237 | m5 60, surface 79, gtx 42, air 35 | 4.22, 8.44, 12.59, 12.59 | 1 request in flight, 237 ms per token each |
| Q5_f32_k1 | Q5 | the layout of D2_s1_k1 with the Surface computing in float32 | m5 0-11 / surface 11-12 / gtx 12-25 / air 25-28 | 1 | 1 | 3.18 | 4.82 | 300 | m5 60, surface 143, gtx 42, air 35 | 3.33, 6.66, 7.00, 7.00 | 1 request in flight, 300 ms per token each |
| D2_s2_k1 | D2 sweep | the sweep: 2 layers on the Surface, the other hosts in the same order | m5 0-11 / surface 11-13 / gtx 13-26 / air 26-28 | 1 | 2 | 3.08 | 4.18 | 275 | m5 60, surface 124, gtx 42, air 29 | 3.64, 7.28, 8.09, 8.09 | 1 request in flight, 275 ms per token each |
| D2_s3_k1 | D2 sweep | the sweep: 3 layers on the Surface, the other hosts in the same order | m5 0-11 / surface 11-14 / gtx 14-27 / air 27-28 | 1 | 3 | 2.61 | 3.51 | 312 | m5 60, surface 168, gtx 42, air 22 | 3.20, 5.96, 5.96, 5.96 | 1 request in flight, 312 ms per token each |
| D3_c_k1 | D3 | the planner's choice with the Surface as requester and coordinator | surface 0-1 / m5 1-11 / air 11-20 / gtx 20-28 | 1 | 1 | 3.63 | 5.02 | 246 | surface 80, m5 54, air 60, gtx 33 | 4.06, 8.12 | 1 request in flight, 246 ms per token each |

Notes of the registration:

- D1 scan, 3.0 GB each: smallest group None, choice None
- D1 scan, 3.25 GB each: smallest group None, choice None
- D1 scan, 3.5 GB each: smallest group None, choice None
- D1 scan, 3.75 GB each: smallest group None, choice None
- D1 scan, 4.0 GB each: smallest group None, choice None
- D1 scan, 4.25 GB each: smallest group None, choice None
- D1 scan, 4.5 GB each: smallest group None, choice None
- D1 scan, 4.75 GB each: smallest group None, choice None
- D1 scan, 5.0 GB each: smallest group 4, choice hybrid TP(m5 20h + surface 8h) 0-11 | TP(air 14h + gtx 14h) 11-28
- D1 scan, 5.25 GB each: smallest group 4, choice PP m5 0-8 | air 8-18 | surface 18-20 | gtx 20-28
- D1 K = 3: no pipeline with 2 layers on the Surface fits these budgets
- D1 K = 3: no pipeline with 3 layers on the Surface fits these budgets
- D2 sweep: the order of the best four host pipeline at K = 1 is m5 | surface | gtx | air; the planner's own choice at K = 1 is m5 0-11 | gtx 11-24 | air 24-28
- D5: FileNotFoundError: the 32B profiles of phase A are not taken yet (PHASE_A.md); the table of D5 is made when they are

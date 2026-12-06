# Placements of session 13

Part 1 files: `C*`, `PP15_*`, `S05_*`, `S06_*`, `S15_*` (one host, or the M5 with a cpu rank on the M5). See `VERIFY.md`.
Part 2 calibration files: `CAL15_s2`, `CAL15_s8`, `CAL7_s1`, `CAL7_s3` (`PHASE_A.md`, A5). The phase B placements are written by the planner into `../phase_b/placements/`.

## The device of the Surface in part 2

| setting | value | why |
|---|---|---|
| device | `cpu` | the UHD 620 is not on the XPU list of torch |
| compute dtype | bfloat16, the wire dtype | the fastest decode mode of part 1 (M1): 25.4 ms per layer of 7B against 55.7 in float32 |
| residency | none for the bf16 safetensors model; dense for a GGUF model where memory allows | part 1 (M1): dense is 27 to 30 times faster than chunked |
| threads | 4, the default of torch on this host | part 1 (M2) |
| budget | 2.13 GB, `host_budget_gb` in every placement | part 1 (C3) |

Every placement is checked with the engine planner:

```bash
~/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp plan --placement experiments/session13_igpu_cpu/phase_b/placements/<file>.yaml
```

# Part 6, S1: a wait between two pieces, on one device, no network

Date: 2026-12-19, at Lior's home. Tool: `t1_gap.py` (imports the engine's layer code, no engine change). Tables: `t1_table.py`, `t1_pm.py`.
One slice of one layer at share 0.5, 500 pieces per gap (the first 20 dropped). A piece is the compute between two all-reduces: half a layer.
The factor is the median piece against gap 0 in the same mode. Every machine was on power.
Raw files: `s1/m5/`, `s1/m5_pm/` (the series beside `powermetrics`), `s1/lior/`, `s1/lior2/`.

## Factors of the median piece

| device | slice | back to back, ms | mode | 1 ms | 5 ms | 10 ms | 20 ms |
|---|---|---|---|---|---|---|---|
| M5 (Apple GPU, mps) | 7B | 1.30 | block | 2.88 | 3.07 | 3.18 | 3.31 |
| | | | cpu_spin | 1.03 | 1.47 | 1.87 | 2.27 |
| | | | gpu_warm | 1.0 | 1.0 | 1.35 | 1.03 |
| M5 | 1.5B | 0.47 | block | 3.11 | 4.54 | 4.73 | 4.95 |
| | | | cpu_spin | 1.1 | 2.15 | 2.33 | 2.38 |
| | | | gpu_warm | 1.04 | 1.1 | 1.1 | 1.13 |
| lior (RTX 2000 Ada, cuda, WSL2) | 7B | 1.1 | block | 1.10 | 1.47 | 2.13 | 4.47 |
| | | | cpu_spin | 1.0 | 1.39 | 1.86 | 4.02 |
| | | | gpu_warm | 1.0 | 1.25 | 1.28 | 1.28 |
| lior | 1.5B | 0.6 to 0.8 | block | 1.1 | 1.29 | 2.85 | 4.95 |
| | | | cpu_spin | 1.52 | 2.54 | 8.0 | 6.99 |
| | | | gpu_warm | 1.1 | 1.71 | 1.69 | 3.14 |
| lior2 (RTX 2050, cuda, WSL2) | 7B | 2.39 | block | 1.04 | 1.18 | 1.53 | 1.79 |
| | | | cpu_spin | 1.04 | 1.17 | 1.49 | 1.54 |
| | | | gpu_warm | 1.02 | 1.02 | 1.03 | 1.14 |
| lior2 | 1.5B | 0.72 | block | 1.27 | 2.00 | 6.03 | 4.84 |
| | | | cpu_spin | 1.09 | 1.74 | 4.61 | 4.10 |
| | | | gpu_warm | 1.03 | 1.27 | 1.42 | 3.45 |

## The GPU clock beside the series

| device | back to back | block, 5 ms | block, 20 ms | cpu_spin, 20 ms | gpu_warm, 20 ms | source |
|---|---|---|---|---|---|---|
| M5, 7B slice | 1620 MHz, 3.3 W | 338 MHz, 0.14 W | 338 MHz, 0.07 W | 338 MHz | 1620 MHz, 1.1 W | `powermetrics`, a sample every 28 ms |
| lior, 7B slice | 1900 to 2100 MHz, P1, 20 to 31 W | falling | 210 to 255 MHz, P4 to P8, 5 to 11 W | 210 to 255 MHz | about 1000 MHz | `nvidia-smi`, every 20 ms |
| lior2, 7B slice | 1717 MHz, P0, 24 W | 735 MHz | 210 MHz, P3, 8 W | 210 MHz | 615 MHz | the same |
| lior2, 1.5B slice | 1155 to 1380 MHz | 352 MHz | 210 MHz | 210 MHz | 802 MHz | the same |

On the M5 the GPU is at its lowest step (338 MHz of 1620) already at a wait of 1 ms in `block`.
In `cpu_spin` the M5's GPU stays at 1620 MHz at 1 ms, is mixed at 5 ms and is at 338 MHz at 20 ms.
The M5's fast CPU cluster runs at 4455 MHz back to back, at 2839 MHz at 5 ms and at 2347 MHz at 20 ms in `block`. In `cpu_spin` it stays at 4400 to 4500 MHz.
The series beside `powermetrics` is slower and noisier than the first one (block: 1.60, 2.50, 2.32 at 1, 5, 20 ms), because the sampler itself runs every 28 ms. The factors above are from the first series.
macOS does not tell which core type the thread ran on. The cluster numbers are for the whole cluster.

## One paragraph per device

**M5.** The slowdown exists with no network. It is 2.9 times at 1 ms, 3.1 at 5 ms and 3.3 at 15 to 20 ms on the 7B slice, and 3.1, 4.5 and 5.0 on the 1.5B slice. `gpu_warm` removes it (1.0 to 1.13, one reading of 1.35). `cpu_spin` removes it at 1 ms and leaves 1.5 at 5 ms and 2.3 at 20 ms. The clock reading says why: the GPU steps down to its lowest clock after about 1 ms with no work when the host sleeps, and after 5 to 20 ms even when the host spins. So the cause is the GPU clock first, and the sleeping host thread second (3.3 against 2.3 at 20 ms).

**lior (RTX 2000 Ada).** The slowdown exists with no network. It is small at 1 ms (1.1), 1.5 at 5 ms, 2.1 at 10 ms and 4.5 at 20 ms on the 7B slice (the 90th percentile at 20 ms is 22 ms). `cpu_spin` does not remove it (4.0 at 20 ms). `gpu_warm` brings it to 1.25 to 1.28 on the 7B slice, but not on the 1.5B slice (1.7 at 5 ms, 3.1 at 20 ms). The clock drops from about 2000 MHz to 210 to 255 MHz at waits of 10 and 20 ms. Under `gpu_warm` it holds about 1000 MHz: the warmer's load is too small for the driver to keep the full clock. The cause is the GPU clock. The host's time to issue kernels also rises from 0.6 to 1.0 ms with the wait in every mode. Its cause was not found.

**lior2 (RTX 2050).** The slowdown exists with no network. On the 7B slice it is the smallest of the three: 1.04 at 1 ms, 1.18 at 5 ms, 1.5 at 10 ms, 1.8 at 20 ms. This GPU is slow enough that the piece is 2.4 ms back to back, so the clock ramps up inside the piece. On the 1.5B slice it is 1.3, 2.0, 6.0 and 4.8. `cpu_spin` does not remove it. `gpu_warm` removes it on the 7B slice (1.02 to 1.14) and not on the 1.5B slice at 20 ms (3.45). The clock drops from 1717 MHz to 210 MHz at waits of 10 ms and more.

## Against the predictions (block T, written 11:25)

- Held: the slowdown exists on every device with no network. `cpu_spin` does not remove it on CUDA. The clocks drop by far more than 20 percent in `block`.
- Above the range: M5 `block` at 1 ms (2.9 against 1.3 to 2.0). lior `block` and `cpu_spin` at 20 ms (4.5 and 4.0 against 4 and 3.5 at most). The 1.5B slice at 20 ms on lior and lior2 (4.8 to 5.0).
- Below the range: lior2 `block` at 5 ms on the 7B slice (1.18 against 1.3 to 3).
- Missed: `gpu_warm` on the 1.5B slice on both CUDA laptops (1.7 to 3.5 against 1.3 or less). The clock under `gpu_warm` is about half of gap 0, not within 10 percent.
- Missed: "the same factors for both slices within 30 percent". The shorter the piece, the larger the factor, on every device.
- M5 "which side": both, as predicted, and the device part is the larger. The clock reading now says the GPU is the first cause.

## What this means for S3

A wait of 15 to 20 ms is what an all-reduce over Wi-Fi costs. At that wait a piece costs 3.3 times (M5), 4.5 times (lior) and 1.8 times (lior2) on 7B slices, and about 5 times on 1.5B slices.
A tiny warmer keeps the M5's clock up. It does not keep an NVIDIA laptop's clock up. On CUDA the clean test is the clock lock (`nvidia-smi -lgc`), as the prompt says.

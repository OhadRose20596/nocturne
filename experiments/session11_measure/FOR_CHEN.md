# For Chen: one measurement on three machines (2 December 2026)

## What was measured

- Three machines on the home Wi-Fi: a Mac M5, a MacBook Air, a PC with a GTX 1070. Our torch engine, one commit, the same engine hash on all three.
- Model: Qwen2.5 7B in bf16 (15.2 GB). With the memory budgets we set, no machine and no pair of machines holds it. All three together do.
- Every run gives the same outputs: compute time per machine, bytes and time on every link, the phases of the run, and a time line of all machines on one clock.
- Every configuration ran three times, in three rounds, so that Wi-Fi drift is spread over all of them. 48 runs, none failed. A cell below is the mean with the minimum and maximum.
- A difference counts only when the ranges of the two configurations do not overlap.
- Tokens are checked in every run against the same model on one machine: 8 of 8 evaluation prompts identical in every configuration.

## How the clocks are aligned, and how well

- Each run measures the offset of every machine's clock to the coordinator over the run's own links, at the start and at the end. The offset between the two is interpolated.
- The bound is half the round trip: 3.6 to 4.0 ms in every run. The system clocks (NTP) are recorded but not used.
- Consequence: compute and transfer times are exact per machine. The split of waiting time into "data in flight" and "the peer has not sent yet" is uncertain within that bound. Where more than 20 percent of the wait lies that close to the split point, the report gives one wait number and ranges.

## Was the model sent again? No

Measured apart from everything else, on the 1.5B model (pipeline of three machines), three cold runs against three warm runs.

| | cold cache | warm cache |
|---|---|---|
| weights sent to the two workers | 2.245 GB, once, before the first prompt | 0 bytes |
| time to send | 91 s (77 to 101) | 0 s |
| tokens per second | 11.0 (10.1 to 12.1) | 10.5 (9.9 to 10.8) |
| ms per decode step | 87 (78 to 95) | 92 (89 to 98) |

Weights are sent once per run, never per prompt. A worker that has the slices receives nothing. The inference numbers show no clear change between the two.

![cold against warm](reports/E1_shipping/E1_cold_warm.png)

## Best pipeline against best tensor parallel

| | tokens per second | device seconds per token | efficiency against one machine |
|---|---|---|---|
| one machine (M5, whole model, one request at a time) | 8.01 (7.98 to 8.04) | 0.125 | 1.00 |
| best PP: three stages, three requests in flight | 15.14 (12.08 to 18.26) | 0.204 | 0.63 |
| PP, three stages, one request at a time | 5.76 (5.36 to 6.01) | 0.522 | 0.24 |
| best TP: one group of three, two requests, background sends | 0.69 (0.68 to 0.70) | 4.333 | 0.03 |
| TP, one group of three, no options | 0.63 (0.51 to 0.72) | 4.859 | 0.03 |

Share of the inference time per machine (M5, GTX, Air):

| | compute | transfer and wait | idle |
|---|---|---|---|
| best PP | 68, 62, 73 percent | 32, 38, 27 percent | under 1 percent |
| TP, no options | 15, 20, 12 percent | 85, 80, 88 percent | under 1 percent |

![best PP and best TP on one time scale](reports/E6_pp_vs_tp/E6_best_pp_best_tp.png)

- PP is 22 times faster than TP here. A TP decode step moves 2.46 MB between the machines, a PP step 14 KB.
- In the chart the best TP rows show compute as thread time, because that configuration sends in the background. The third panel is TP without options, where compute is device time.

## What the overlap options and the interleaved stages did

- Several requests in flight is the option that pays. In the pipeline, three in flight give 2.6 times the tokens per second, and the machines compute 62 to 73 percent of the time instead of 25 to 32.
- Prefill in chunks and background sends on top of that: no clear change.
- Six interleaved stages (each machine twice) are slower than three stages at every option set: 4.46 against 5.76 tokens per second without options, 10.37 against 15.14 with three in flight. Five hops per token instead of two.
- In TP no option changes the tokens per second. The machines spend 80 to 88 percent of the time on transfer and waiting.
- The hybrid (one machine, then a TP pair) is between the two: 2.36 tokens per second, 2.74 with three in flight.

## Open limits

- The single machine baseline served one request at a time. We did not run it with three in flight, so "the pipeline beats one machine" is shown only against that baseline.
- The pipeline with three in flight varies most between runs (12.1 to 18.3).
- With background sends the compute time is the time of the compute thread, not of the device. Those rows are marked and are not compared on compute share.
- The wait split is uncertain within the clock bound, most of all in TP.
- Found on the way: a connection that is idle for more than about 300 seconds on this network can be dead afterwards, and the engine does not notice. A first run of the 7B model sends weights for longer than that. We filled the caches first, and measured the cold case on the small model. The engine needs a keepalive; it was not changed in this session.
- One home, Wi-Fi, three machines, one model, one workload of 11 prompts.

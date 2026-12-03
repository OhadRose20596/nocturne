"""The session 11 hand timing as planner input files: hand_timing_7b.json and hand_timing_15b.json (BACKTEST.md, "Inputs").
Usage: python experiments/session12_planner/hand_timing.py
7B bf16: the numbers of experiments/session11_measure/placements/README.md (4.8, 3.0, 6.5 ms per layer; head 7 ms on the
M5, 8 ms on the Air), which come from the timing run TM_p3_7b_r2. The prefill time per further token is read from the
same run. 1.5B bf16: decode and prefill from the phase A run A5_p3_15b_wifi_r1 (m5 9 layers, gtx 10, air 9 and the head).
Neither run is one of the 16 result configs. The fixed time of a step and the embedding are inside the per layer numbers."""
import gzip
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "session11_measure" / "runs"
HOSTS = {"s0_0": "m5", "s1_0": "gtx", "s2_0": "air"}
HEAD_7B = {"m5": 7.0, "air": 8.0, "gtx": 7.0 * 3.0 / 4.8}        # gtx never held the head: the M5's by the ratio of the layer times
HIDDEN = {"7b": 3584, "15b": 1536}


def spans(run: str, rank: str) -> tuple:
    """(median compute of a decode step, [(tokens, compute of that prefill step)]) of one rank; the warm-up request is left out."""
    rows = [json.loads(l) for l in gzip.open(RUNS / run / f"timeline_{rank}.jsonl.gz", "rt")][1:]
    dec, pre, tok = {}, {}, {}
    for kind, t0, t1, step, req, _peer, _bytes, tokens, _slot, _ch in rows:
        if kind not in ("compute", "host_copy") or req <= 1:
            continue
        if tokens > 1:
            pre[(req, step)] = pre.get((req, step), 0.0) + (t1 - t0) / 1e6
            tok[(req, step)] = tokens
        elif tokens == 1:
            dec[(req, step)] = dec.get((req, step), 0.0) + (t1 - t0) / 1e6
    return statistics.median(dec.values()), [(tok[k], v) for k, v in sorted(pre.items())]


def prefill_ms(run: str, rank: str, layers: int) -> float:
    """What a further token adds to one layer of a prefill step: (prefill step - decode step) / (tokens - 1) / layers, median."""
    dec, pre = spans(run, rank)
    return statistics.median(max(0.0, v - dec) / (t - 1) / layers for t, v in pre)


def main() -> int:
    tm = {"s0_0": 10, "s1_0": 9, "s2_0": 9}
    dec7 = {"m5": 4.8, "gtx": 3.0, "air": 6.5}
    h7 = {HOSTS[r]: {"decode_ms": dec7[HOSTS[r]], "prefill_ms": round(prefill_ms("TM_p3_7b_r2", r, L), 4), "head_ms": round(HEAD_7B[HOSTS[r]], 2),
                     "embed_ms": 0.0, "step_ms": 0.0, "contention": 1.0} for r, L in tm.items()}
    (HERE / "hand_timing_7b.json").write_text(json.dumps({
        "source": "session 11 hand timing: placements/README.md (decode per layer, head), prefill per further token from TM_p3_7b_r2; "
                  "contention 1.0 (not measured in session 11)", "model": "qwen2.5-7b-bf16", "hosts": h7}, indent=1) + "\n")
    a5 = {"s0_0": 9, "s1_0": 10, "s2_0": 9}
    scale = HIDDEN["15b"] / HIDDEN["7b"]
    h15 = {}
    for r, L in a5.items():
        h = HOSTS[r]
        dec, _ = spans("A5_p3_15b_wifi_r1", r)
        head = HEAD_7B[h] * scale
        h15[h] = {"decode_ms": round((dec - (head if h == "air" else 0.0)) / L, 3), "prefill_ms": round(prefill_ms("A5_p3_15b_wifi_r1", r, L), 4),
                  "head_ms": round(head, 2), "embed_ms": 0.0, "step_ms": 0.0, "contention": 1.0}
    (HERE / "hand_timing_15b.json").write_text(json.dumps({
        "source": "phase A run A5_p3_15b_wifi_r1 of session 11 (decode and prefill compute per rank); head time scaled from 7B by the hidden size; "
                  "contention 1.0", "model": "qwen2.5-1.5b-bf16", "hosts": h15}, indent=1) + "\n")
    print(json.dumps({"7b": h7, "15b": h15}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

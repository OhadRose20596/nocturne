"""The old gate: two runs of one placement and one workload, compared by tokens, frames, link counters and record keys.
Usage: python experiments/session14_trust/gate_compare.py RUN_DIR_OLD RUN_DIR_NEW   (exit 0: tokens and frames are equal)"""
import json
import sys
from pathlib import Path


def flat(d, pre=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[pre + k] = v
    return out


def main(a: str, b: str) -> int:
    ra, rb = (json.loads((Path(p) / "record.json").read_text()) for p in (a, b))
    toks = lambda r: [(p["id"], p.get("tokens") or p.get("token_ids")) for p in r["prompts"]]
    same_tokens = toks(ra) == toks(rb)
    n = sum(len(t or []) if isinstance(t, list) else int(t or 0) for _, t in toks(rb))
    print(f"outcome: {ra['outcome']} | {rb['outcome']}")
    print(f"prompts: {len(ra['prompts'])} | {len(rb['prompts'])}; tokens equal: {same_tokens} ({n} tokens)")
    fa, fb = flat(ra["frames"]), flat(rb["frames"])
    diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    print(f"frames block: {len(fa)} values, {len(diff)} differ" + "".join(f"\n  {k}: {fa.get(k)} | {fb.get(k)}" for k in diff))
    print(f"  decode steps {fb.get('decode_steps')}, frames per decode step {fb.get('measured_per_step')}, bytes per decode step {fb.get('bytes_per_step')}")
    ca, cb = flat(ra.get("link_counters")), flat(rb.get("link_counters"))
    cdiff = sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))
    print(f"link counters: {len(ca)} | {len(cb)} values, {len(cdiff)} differ" + "".join(f"\n  {k}: {ca.get(k)} | {cb.get(k)}" for k in cdiff))
    for name, x, y in (("record keys", set(ra), set(rb)), ("args keys", set(ra["args"]), set(rb["args"]))):
        print(f"{name}: only old {sorted(x - y)}, only new {sorted(y - x)}")
    names = lambda p: {f.name for f in Path(p).iterdir()}
    print(f"files: only old {sorted(names(a) - names(b))}, only new {sorted(names(b) - names(a))}")
    return 0 if same_tokens and not diff and ra["outcome"] == rb["outcome"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))

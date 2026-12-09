"""Session 14 B8: the standard workload against an OpenAI compatible server (vLLM), greedy, one request at a time.
Usage: python vllm_client.py --url http://127.0.0.1:50079 --model ref --workload experiments/session11_measure/workload_w1.json --out out.json"""
import argparse
import json
import time
import urllib.request


def ask(url: str, model: str, prompt: str, n: int, fixed: bool) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.0}
    if fixed:
        body.update(min_tokens=n, ignore_eos=True)             # vLLM extensions: the long prompts generate a fixed count
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return {"s": time.perf_counter() - t0, "tokens": out["usage"]["completion_tokens"], "prompt_tokens": out["usage"]["prompt_tokens"],
            "text": out["choices"][0]["message"]["content"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w = json.load(open(a.workload))
    warm = w.get("warmup") or {}
    if warm.get("prompt"):
        ask(a.url, a.model, warm["prompt"], int(warm.get("n", 8)), True)
    rows, t0 = [], time.perf_counter()
    for p in w["prompts"]:
        rows.append(dict(ask(a.url, a.model, p["prompt"], int(p["n"]), bool(p.get("ignore_eos"))), id=p["id"]))
    wall = time.perf_counter() - t0
    tokens = sum(r["tokens"] for r in rows)
    json.dump({"workload": w.get("name"), "tokens": tokens, "wall_s": wall, "tokens_per_s": tokens / wall, "prompts": rows}, open(a.out, "w"), indent=1)
    print(f"{tokens} tokens in {wall:.1f} s: {tokens / wall:.2f} tokens per second")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Session 11 part 2: is a recorded run sound? Outcome, token criterion against every reference, frame formula, exact partition, matched links, probe.
Usage: python experiments/session11_measure/check_run.py <run_dir> [<run_dir> ...]   (exit 1 when any run fails a check)"""
import json
import sys
from pathlib import Path


def check(d: Path) -> list[str]:
    p = d / "record.json"
    if not p.exists():
        return ["no record.json"]
    r = json.loads(p.read_text())
    bad = []
    if r.get("outcome") != "completed":
        return [f"outcome {r.get('outcome')}: {str(r.get('error'))[:200]}"]
    for ref, c in (r.get("correctness") or {}).items():
        if not c.get("criterion_met"):
            bad.append(f"criterion ({c.get('rule')}) not met against {ref}: identical {c.get('identical')}/{c.get('of')}")
    if not r.get("correctness"):
        bad.append("no reference was compared")
    fr = r.get("frames") or {}
    pred = (fr.get("predicted") or {}).get("total")
    if pred is None or fr.get("measured_per_step") is None or abs(float(pred) - float(fr["measured_per_step"])) > 1e-9:
        bad.append(f"frames per decode step: measured {fr.get('measured_per_step')}, predicted {pred}")
    if not fr.get("prefill_holds"):
        bad.append(f"prefill frames: measured {fr.get('prefill_measured')}, predicted {fr.get('prefill_predicted')}")
    part = (r.get("timeline") or {}).get("partition")
    if not part:
        bad.append("no partition")
    else:
        if not part.get("exact"):
            bad.append("partition not exact")
        if part.get("unmatched_links"):
            bad.append(f"unmatched links {part['unmatched_links']}")
    if (r.get("timeline") or {}).get("not_aligned"):
        bad.append(f"ranks without clock alignment {r['timeline']['not_aligned']}")
    n_ranks = len(r.get("ranks") or [])
    if n_ranks > 1 and not (r.get("link_probe") or {}).get("links"):
        bad.append("no link probe")
    if not (d / "run_card.html").exists():
        bad.append("no run card")
    return bad


def main(argv: list[str]) -> int:
    rc = 0
    for a in argv:
        bad = check(Path(a))
        print(f"{Path(a).name}: {'ok' if not bad else 'FAIL: ' + '; '.join(bad)}")
        rc |= bool(bad)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

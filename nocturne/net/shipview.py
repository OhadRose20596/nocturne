"""The shipping state of a run, read from its coordinator log (docs/INTERNET.md section 10). Pure. The lines are written
by shipping.progress_log; the dashboard and the tracker's live page draw a bar per rank from this."""
import re

NEED = re.compile(r"\[ship\] need (\S+) (\d+) of (\d+) bytes")
PROGRESS = re.compile(r"\[ship\] progress (\S+) (\d+) of (\d+) bytes, ([0-9.]+) MB/s, (\d+) s left( \(done\))?")


def ship_progress(lines: list) -> list:
    """Per rank, in the order they first appear: {"rank", "sent", "need", "total", "mb_per_s", "left_s", "done"}."""
    out: dict = {}
    for line in lines:
        m = NEED.search(line)
        if m:
            out[m.group(1)] = {"rank": m.group(1), "sent": 0, "need": int(m.group(2)), "total": int(m.group(3)), "mb_per_s": None, "left_s": None,
                               "done": int(m.group(2)) == 0}
            continue
        m = PROGRESS.search(line)
        if m:
            out.setdefault(m.group(1), {"rank": m.group(1), "total": None}).update(
                sent=int(m.group(2)), need=int(m.group(3)), mb_per_s=float(m.group(4)), left_s=int(m.group(5)), done=bool(m.group(6)))
    return list(out.values())

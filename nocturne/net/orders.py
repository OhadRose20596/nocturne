"""The orders a tracker may give a worker agent, and the check of their arguments (docs/INTERNET.md section 4). Pure.
An agent runs nothing that is not on this list, and no order carries a shell command or a path. The tracker checks an
order when it is given and the agent checks it again before it acts. Security is deferred by ADR-009: whoever can
give orders at the tracker can start these, and only these, on every agent."""
import ipaddress
import re

from .ladder import STEPS, address_kind, valid_link

OPS = ("fixed_test", "probe_link", "preflight", "host_probe", "map_ports", "unmap_ports", "list_ports", "start_rank", "status", "stop_run",
       "collect", "remove_cache")
TAG = re.compile(r"[A-Za-z0-9._-]{1,96}")
NAME = re.compile(r"[A-Za-z0-9._/:-]{1,64}")
HOSTNAME = re.compile(r"[A-Za-z0-9._-]{1,255}")
DEVICE = re.compile(r"(cpu|mps|xpu|cuda)(:\d{1,2})?")
TOKEN = re.compile(r"[0-9a-f]{64}")
DTYPES = ("bfloat16", "float32", "float16")
PORTS = (1024, 65535)
MAX_SHAPES = 16


class OrderError(ValueError):
    pass


def _need(ok: bool, text: str) -> None:
    if not ok:
        raise OrderError(text)


def tag(v, what: str = "tag") -> str:
    _need(isinstance(v, str) and TAG.fullmatch(v) is not None and v not in (".", ".."), f"{what}: a plain name is needed")
    return v


def port(v, what: str = "port") -> int:
    _need(isinstance(v, int) and not isinstance(v, bool) and PORTS[0] <= v <= PORTS[1], f"{what}: {PORTS[0]} to {PORTS[1]}")
    return v


def address(v, what: str = "address") -> str:
    _need(isinstance(v, str) and address_kind(v) in ("loopback", "private", "cgnat", "public"), f"{what}: not an address a host can use")
    _need(not ipaddress.ip_address(v).is_unspecified, f"{what}: every address is refused (CLAUDE.md rule 7)")
    return v


def candidate(v) -> dict:
    """One process's ladder candidate, as ladder.py reads it."""
    _need(isinstance(v, dict), "candidate: a dict is needed")
    out = {"host": v.get("host"), "lan": [address(a, "candidate lan") for a in (v.get("lan") or [])][:8], "port": port(v.get("port"), "candidate port"),
           "observed": v.get("observed"), "mapped": None}
    _need(isinstance(out["host"], str) and HOSTNAME.fullmatch(out["host"]) is not None, "candidate: host name")
    _need(out["observed"] is None or address_kind(out["observed"]) != "invalid", "candidate: observed address")
    m = v.get("mapped")
    if m is not None:
        _need(isinstance(m, (list, tuple)) and len(m) == 2, "candidate: mapped is [address, port]")
        out["mapped"] = [address(m[0], "candidate mapped"), port(m[1], "candidate mapped port")]
    return out


def net(v) -> dict:
    """The net block of a rank or a probe: the job, its token, the tracker, the steps that are on, this end's candidate."""
    _need(isinstance(v, dict), "net: a dict is needed")
    tr = v.get("tracker")
    _need(isinstance(tr, (list, tuple)) and len(tr) == 2 and isinstance(tr[0], str) and HOSTNAME.fullmatch(tr[0]) is not None, "net: tracker is [host, port]")
    _need(isinstance(v.get("token"), str) and TOKEN.fullmatch(v["token"]) is not None, "net: the token is 64 hex digits")
    steps = [s for s in (v.get("steps") or STEPS) if s in STEPS]
    _need(bool(steps), "net: no step of the ladder is on")
    out = {"job": tag(v.get("job"), "net job"), "token": v["token"], "tracker": [tr[0], port(tr[1], "tracker port") if tr[1] >= 1024 else int(tr[1])],
           "steps": steps, "me": candidate(v.get("me"))}
    if v.get("gid") is not None:
        _need(isinstance(v["gid"], int) and 0 < v["gid"] < 10000, "net: gid")
        out["gid"] = v["gid"]
    return out


def shape(v) -> dict:
    """A model shape for the compute benchmark: plain JSON of bounded size (profile.shape_of); the engine reads it."""
    import json
    _need(isinstance(v, dict) and len(json.dumps(v)) <= 8192, "shape: a small dict is needed")
    return v


def check(op: str, args) -> dict:
    """The cleaned arguments of an order, or OrderError. Unknown keys are dropped."""
    _need(op in OPS, f"unknown order {op!r}")
    a = args if isinstance(args, dict) else {}
    if op == "fixed_test":
        items = a.get("items") or []
        _need(isinstance(items, list) and len(items) <= MAX_SHAPES, f"fixed_test: at most {MAX_SHAPES} shapes")
        out = {"items": [{"shape_key": tag(i.get("shape_key"), "shape key"), "mode": str(i.get("mode") or "default")[:64], "shape": shape(i.get("shape"))}
                         for i in items], "contend": bool(a.get("contend", True)), "summary": bool(a.get("summary"))}
        if a.get("device") is not None:
            _need(isinstance(a["device"], str) and DEVICE.fullmatch(a["device"]) is not None, "fixed_test: device")
            out["device"] = a["device"]
        return out
    if op == "probe_link":
        _need(valid_link(a.get("link")), "probe_link: link id")
        _need(isinstance(a.get("mib", 2), int) and 0 <= a.get("mib", 2) <= 64, "probe_link: 0 to 64 MiB")
        return {"net": net(a.get("net")), "link": a["link"], "dial": bool(a.get("dial")), "mib": int(a.get("mib", 2)),
                "listen": [address(x, "listen") for x in (a.get("listen") or [])][:4]}
    if op == "preflight":
        return {"timeline": bool(a.get("timeline")), "cuda": bool(a.get("cuda"))}
    if op == "host_probe":
        out = {"light": bool(a.get("light"))}
        if not out["light"]:
            _need(isinstance(a.get("device"), str) and DEVICE.fullmatch(a["device"]) is not None, "host_probe: device")
            out["device"] = a["device"]
            if a.get("shape") is not None:
                s = a["shape"]
                _need(isinstance(s, dict) and all(isinstance(s.get(k), int) and 0 < s[k] < 1 << 20 for k in ("hidden", "intermediate")), "host_probe: shape")
                out["shape"] = {"hidden": s["hidden"], "intermediate": s["intermediate"]}
            if a.get("threads") is not None:
                _need(isinstance(a["threads"], int) and 0 < a["threads"] <= 1024, "host_probe: threads")
                out["threads"] = a["threads"]
        return out
    if op == "list_ports":
        return {}
    if op in ("map_ports", "unmap_ports"):
        ports = a.get("ports") or []
        _need(isinstance(ports, list) and 0 < len(ports) <= 16, f"{op}: 1 to 16 ports")
        return {"ports": [port(p) for p in ports], "job": tag(a.get("job"), "job")}
    if op == "start_rank":
        _need(isinstance(a.get("name"), str) and NAME.fullmatch(a["name"]) is not None, "start_rank: rank name")
        _need(isinstance(a.get("device"), str) and DEVICE.fullmatch(a["device"]) is not None, "start_rank: device")
        n = net(a.get("net"))
        _need("gid" in n, "start_rank: the net block needs the gid")
        listen = [address(x, "listen") for x in (a.get("listen") or [])][:8]
        _need(bool(listen), "start_rank: no listen address")
        out = {"tag": tag(a.get("tag")), "name": a["name"], "port": port(a.get("port")), "device": a["device"], "listen": listen, "net": n,
               "cold": None}
        if a.get("cold") is not None:           # the cold cache folder of this run: <tag>.<8 hex digits>, a plain name
            c = tag(a["cold"], "cold cache name")
            _need(c.startswith(out["tag"] + ".") and re.fullmatch(r"[0-9a-f]{8}", c[len(out["tag"]) + 1:]) is not None, "start_rank: cold cache name")
            out["cold"] = c
        return out
    if op in ("status", "stop_run"):
        out = {"tag": tag(a.get("tag"))}
        if op == "status":
            out["tail"] = min(max(int(a.get("tail") or 0), 0), 200)
        return out
    if op == "collect":
        _need(isinstance(a.get("token"), str) and TOKEN.fullmatch(a["token"]) is not None, "collect: the job token")
        return {"tag": tag(a.get("tag")), "token": a["token"]}
    c = tag(a.get("cold"), "cold cache name")       # remove_cache: only a cold cache folder of one run
    t = tag(a.get("tag"))
    _need(c.startswith(t + ".") and re.fullmatch(r"[0-9a-f]{8}", c[len(t) + 1:]) is not None, "remove_cache: cold cache name")
    return {"tag": t, "cold": c}

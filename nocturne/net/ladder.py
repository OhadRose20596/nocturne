"""The connectivity ladder, pure part (docs/INTERNET.md section 7): which steps a pair of processes tries, in which
order, against which addresses. No I/O. A candidate is what one process offers:
  {"host": name, "lan": [ip, ...], "port": listening port, "observed": the address the tracker saw | None,
   "mapped": [public ip, public port] | None}."""
import ipaddress
import re

STEPS = ("lan", "mapped", "reverse", "punch", "relay")
LIMIT_S = {"lan": 3.0, "mapped": 5.0, "reverse": 5.0}
LINK = re.compile(r"(c\d{1,4}|d\d{1,4}\.\d{1,4}|p[0-9a-f]{8,32})")
CGNAT = ipaddress.ip_network("100.64.0.0/10")


def address_kind(ip) -> str:
    """loopback, private, cgnat (RFC 6598), public, or invalid."""
    try:
        a = ipaddress.ip_address(str(ip))
    except ValueError:
        return "invalid"
    if a.is_loopback:
        return "loopback"
    if a.version == 4 and a in CGNAT:
        return "cgnat"
    if a.is_private or a.is_link_local:
        return "private"
    return "public" if a.is_global else "invalid"


def nat_guess(lan: list, router_external: str | None, observed: str | None) -> str:
    """What stands between this host and the internet, from three addresses: its own, the outside address its router
    reports, and the address the tracker saw. public: no NAT. nat: one home router, a mapping can be reached.
    cgnat: the router's outside address is not public or is not what the tracker saw, so a mapping cannot be reached.
    unknown: the router did not answer."""
    if any(address_kind(a) == "public" for a in lan or []):
        return "public"
    if not router_external:
        return "unknown"
    if address_kind(router_external) != "public":
        return "cgnat"
    if observed and address_kind(observed) == "public" and observed != router_external:
        return "cgnat"
    return "nat"


def net_id(cand: dict) -> str | None:
    """The home of a candidate. Hosts the tracker saw with a private or loopback address share the tracker's own network."""
    obs = cand.get("observed")
    k = address_kind(obs) if obs else "invalid"
    if k in ("loopback", "private"):
        return "tracker-lan"
    return str(obs) if k in ("public", "cgnat") else None


def same_home(a: dict, b: dict) -> bool:
    if a.get("host") and a.get("host") == b.get("host"):
        return True
    return net_id(a) is not None and net_id(a) == net_id(b)


def link_id(kind: str, a: int, b: int | None = None) -> str:
    """c<gid>: the control link of a rank. d<lo>.<hi>: the data link between two ranks."""
    if kind == "c":
        return f"c{int(a)}"
    lo, hi = sorted((int(a), int(b)))
    return f"d{lo}.{hi}"


def valid_link(link) -> bool:
    return isinstance(link, str) and LINK.fullmatch(link) is not None


def _reach(target: dict, source: dict) -> list:
    """Addresses of `target` that `source` can try on a LAN: loopback on the same host, else the LAN addresses."""
    port = int(target["port"])
    if target.get("host") and target.get("host") == source.get("host"):
        return [["127.0.0.1", port]]
    return [[a, port] for a in target.get("lan") or [] if address_kind(a) in ("private", "public", "cgnat")]


def attempts(dialer: dict, acceptor: dict, steps=STEPS) -> list:
    """The ladder of one link, in order. Each entry: {"step", "by": "dialer" | "acceptor" | None, "addrs", "skip"}.
    `skip` holds the reason when the step cannot be tried for this pair; a step left out of `steps` is skipped as "off"."""
    home = same_home(dialer, acceptor)
    out = []
    for step in STEPS:
        e = {"step": step, "by": None, "addrs": [], "skip": None}
        if step not in steps:
            e["skip"] = "off"
        elif step == "lan":
            e["by"], e["addrs"] = "dialer", _reach(acceptor, dialer) if home else []
            e["skip"] = None if e["addrs"] else ("not in the same home" if not home else "no LAN address")
        elif step == "mapped":
            m = acceptor.get("mapped")
            e["by"], e["addrs"] = "dialer", [[m[0], int(m[1])]] if m else []
            e["skip"] = None if m else "the listening side has no mapped port"
        elif step == "reverse":
            m = dialer.get("mapped")
            e["by"] = "acceptor"
            e["addrs"] = (_reach(dialer, acceptor) if home else []) + ([[m[0], int(m[1])]] if m else [])
            e["skip"] = None if e["addrs"] else "the dialing side cannot be reached either"
        elif step == "punch":
            e["skip"] = "not built"
        out.append(e)
    return out


def best_path(records: dict, steps=STEPS) -> str | None:
    """Of the path types a pair has a link record for, the one the ladder would use: the first in ladder order."""
    return next((s for s in steps if s in records), None)

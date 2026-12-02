"""Session 11 part 1: the flag gate against broken records. Copies one series, breaks one record per case, runs check_flags.py on the copy. Only "clean" may pass.
Usage: python3 experiments/session11_measure/gate_cases.py <repository root> <new empty folder> <PRE>   (writes only into the new folder; exit 1 if a case is not as expected)"""
import json, os, shutil, subprocess, sys
from pathlib import Path
repo, out, pre = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
S = "experiments/session11_measure"

def edit(root, rid, f):
    p = root / S / "runs" / rid / "record.json"; r = json.loads(p.read_text()); f(r); p.write_text(json.dumps(r))

def one_link(r): r["link_probe"]["links"] = r["link_probe"]["links"][:1]
def no_warm(r):
    r["args"]["warmup"] = 0; r.pop("warmup", None)
    r["requests"] = [q for q in r.get("requests", []) if not q.get("warmup")]
def lost_flag(r): r["args"]["link_probe"] = False; r.pop("link_probe", None)
def wrong_link(r): r["link_probe"]["links"][3]["a"], r["link_probe"]["links"][3]["b"] = "s2/0", "s0/0"
def extra_flag(r): r["args"]["network"] = "loopback"; r["config"]["network"] = "loopback"
def lost_rank(r):
    row = next(iter(r["timeline"]["partition"]["per_device"].values())); row["ranks"] = row["ranks"][:-1]
def unmatched(r): r["timeline"]["partition"]["unmatched_links"] = ["s0/0 -> s0/2"]
def probe_size(r): r["args"]["link_probe_mib"] = 1; r["link_probe"]["mib"] = 1
def other_arg(r): r["args"]["async_send"] = True
def more_slots(r): r["args"]["slots"] = 2
def warm_tokens(r): r["warmup"]["tokens"] = 2
def base_option(r): r["args"]["async_send"] = True
CASES = {"clean": None, "one_link": (f"{pre}_tp3_s_probe", one_link), "no_warm": (f"{pre}_tp3_s_warm", no_warm),
         "lost_flag": (f"{pre}_pp3_s_probe", lost_flag), "wrong_link": (f"{pre}_pp3_all_r2", wrong_link), "extra_flag": (f"{pre}_pp3_s_tl", extra_flag),
         "lost_rank": (f"{pre}_tp3_s_tl", lost_rank), "unmatched": (f"{pre}_tp3_s_tl", unmatched), "probe_size": (f"{pre}_tp3_s_probe", probe_size),
         "other_arg": (f"{pre}_pp3_s_tl", other_arg), "more_slots": (f"{pre}_pp3_s_warm", more_slots), "warm_tokens": (f"{pre}_tp3_s_warm", warm_tokens),
         "base_option": (f"{pre}_pp3_s_base", base_option)}
wrong = []
for name, case in CASES.items():
    root = out / name
    (root / S / "runs").mkdir(parents=True)
    shutil.copy(repo / S / "workload_w1.json", root / S)
    for d in sorted((repo / S / "runs").glob(f"{pre}_*")):
        shutil.copytree(d, root / S / "runs" / d.name)
    if case:
        edit(root, *case)
    p = subprocess.run([os.path.expanduser("~/dev/nocturne-torch/bin/python"), str(repo / S / "check_flags.py")], cwd=root,
                       env=dict(os.environ, PRE=pre, PYTHONPATH=str(repo)), capture_output=True, text=True)
    lines = (p.stdout + p.stderr).strip().splitlines()
    i = next((k for k, l in enumerate(lines) if l.startswith("FAILED")), len(lines) - 1)
    print(f"{name}: exit {p.returncode}"); [print("   ", l[:230]) for l in lines[i:i + 4]]
    if (p.returncode == 0) != (case is None):
        wrong.append(name)
print("every case as expected" if not wrong else f"NOT as expected: {wrong}")
sys.exit(1 if wrong else 0)

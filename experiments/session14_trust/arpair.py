"""arfloor between two peers: b serves on its bind address, a is the client. Usage: arpair.py A B OUT.json [ifname]"""
import yaml, os, subprocess, sys, json, time
d = yaml.safe_load(open(os.path.expanduser('~/.nocturne/peers.yaml')))['peers']
a, b, out = sys.argv[1], sys.argv[2], sys.argv[3]
ifname = sys.argv[4] if len(sys.argv) > 4 else None
REPO = {"surface": "cd ~/dev/nocturne"}
def repo(n):
    return REPO.get(n) or "cd \"$(%s -c 'import nocturne,pathlib;print(pathlib.Path(nocturne.__file__).parents[1])')\"" % d[n]['python']
def argv(n, cmd):
    p = d[n]
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", p['ssh'], cmd] if p.get('ssh') else ["bash", "-lc", cmd]
hide = lambda s: s.replace(str(d[a].get('bind')), '<a>').replace(str(d[b].get('bind')), '<b>')
srv = subprocess.Popen(argv(b, f"{repo(b)} && {d[b]['python']} -m nocturne.engines.torch_tp.arfloor --serve --bind {d[b]['bind']}"),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, stdin=subprocess.DEVNULL)
seen = ""
while True:
    line = srv.stdout.readline()
    if not line or line.startswith("ARFLOOR_READY"):
        break
    seen += line
if not line:
    print("far side did not start:", hide(seen[-400:])); sys.exit(1)
gl = f"--gloo-ifname {ifname}" if ifname else "--no-gloo"
t0 = time.time()
r = subprocess.run(argv(a, f"{repo(a)} && {d[a]['python']} -m nocturne.engines.torch_tp.arfloor --peer {d[b]['bind']} --hidden 3584 --count 57 --repeats 50 {gl} --out /tmp/arfloor_out.json >/tmp/arfloor_out.txt 2>&1; echo RC $?; cat /tmp/arfloor_out.txt; echo ARJSON; cat /tmp/arfloor_out.json"),
                   capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
txt = r.stdout
print(hide(txt.split("ARJSON")[0])[-1800:], hide(r.stderr[-300:]))
try:
    res = json.loads(txt.split("ARJSON", 1)[1])
    res.update({"client": a, "server": b, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t0)), "wall_s": round(time.time() - t0, 1), "gloo_ifname": ifname})
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)
except Exception as e:
    print("no result:", type(e).__name__)
try: srv.wait(timeout=20)
except subprocess.TimeoutExpired: srv.kill()
rest = srv.stdout.read()
if rest.strip(): print("far side said:", hide(rest[-1500:]))

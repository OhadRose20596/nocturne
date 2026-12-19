"""Part 6: hand a tool to a machine on the same LAN that has no ssh, and take its result files back. One port, one upload, then it exits.
Usage: PY lan_handoff.py --bind LAN_ADDRESS --port 50079 --serve DIR --save FILE [--minutes 40]   (no authentication: security deferred by ADR-009)"""
import argparse, http.server, os, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", required=True)
    ap.add_argument("--port", type=int, default=50079)
    ap.add_argument("--serve", required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--minutes", type=float, default=40)
    a = ap.parse_args()
    assert a.bind not in ("0.0.0.0", "", "::"), "bind to the LAN address on purpose"
    root = os.path.realpath(a.serve)
    allowed = {"t1_gap.py", "t1_table.py"} | {"shapes/" + f for f in os.listdir(os.path.join(root, "shapes"))}
    done = {"ok": False}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(time.strftime("%H:%M:%S"), self.client_address[0], fmt % args, flush=True)

        def do_GET(self):
            name = self.path.lstrip("/")
            if name not in allowed:
                self.send_error(404)
                return
            data = open(os.path.join(root, name), "rb").read()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self.path != "/upload" or not 0 < n <= 64 << 20 or done["ok"]:
                self.send_error(400)
                return
            data = self.rfile.read(n)
            open(a.save, "wb").write(data)
            done["ok"] = True
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"received\n")

    srv = http.server.HTTPServer((a.bind, a.port), H)
    srv.timeout = 5
    end = time.time() + a.minutes * 60
    print(f"listening on {a.bind}:{a.port} for {a.minutes:g} minutes", flush=True)
    while not done["ok"] and time.time() < end:
        srv.handle_request()
    print("upload received" if done["ok"] else "no upload, time is up", flush=True)
    sys.exit(0 if done["ok"] else 3)


main()

# Away checklist, 2026-12-19: the Air is the tracker at Ohad's home, the M5 is the requester at Lior's

Written 2026-12-19 by Claude Code, part A of `05_AWAY_RUN.md`. No Hebrew in any path or command here.

## 0. What changed against 05_AWAY_RUN.md

Ohad decided during part A (2026-12-19): no address research between the homes. His words: "make the air the always awake tracker for now and in Lior I'll just be the requestor". This is the alternative of section D, now ADR-011 in `docs/DECISIONS.md`. How it works: `docs/INTERNET.md` section 13.

- The tracker runs on the Air at Ohad's home. The Air is also a worker. One port of Ohad's router goes to the Air: TCP 50080.
- The M5 is operator and coordinator at Lior's. It holds the operator key of the Air's tracker. Nothing is forwarded on Lior's router.
- Lior's machine joins with the one line and dials out only.
- Security is deferred by ADR-009. The tracker port faces the internet with no sign in. The operator key, the job token and the worker keys travel in clear text.

Private values are not in this file. They are on the M5 in `~/.nocturne/away.env` (`TRACKER`, `TRACKER_LAN`, `HOME_PUBLIC_IP`) and `~/.nocturne/operator_keys.json`.

## 1. The Air, before Ohad leaves (at Ohad's home)

State it must be in: lid open, charger in, on the home Wi-Fi at 192.168.1.219, tracker and agent started from Terminal on the Air itself.

1. In Terminal on the Air (not over ssh, see `docs/INTERNET.md` section 13, limits):

```bash
bash ~/.nocturne/bin/tracker_host.sh start --name air
```

2. Check on the Air:

```bash
bash ~/.nocturne/bin/tracker_host.sh status
```

It must say that the tracker and the agent run, and that the tracker answers on 127.0.0.1:50080.

3. System Settings, General, Software Update, the (i) beside Automatic Updates: "Install macOS updates" off for the day. macOS 27.3 was offered to the Air on the morning of 2026-12-19; an automatic install restarts the Air and ends the session.
4. Do not close the lid. A closed lid puts the Air to sleep whatever else runs.
5. If macOS asks whether Python or Terminal may accept incoming connections or use the local network: Allow.

What `pmset -g` said on the Air at 07:46: `sleep 1 (sleep prevented by Claude, powerd, caffeinate, caffeinate)`, `displaysleep 10 (display sleep prevented by caffeinate)`, `womp 1`, `powernap 1`, on AC power, battery 91 percent and charging, lid open. The idle sleep timer is 1 minute, so the Air stays awake only while the two `caffeinate` processes of the start script live. They end with the tracker and the agent.

## 2. Ohad's router (Technicolor gateway of Partner, 192.168.1.1)

It answers neither UPnP nor NAT-PMP, so the forward is made by hand.

1. Open `http://192.168.1.1` in a browser at home and sign in.
2. Card "WAN Services", "Port forwarding table", "Add new IPv4 port map".
3. Name `nocturne`, protocol TCP, WAN port 50080, LAN port 50080, destination 192.168.1.219.
4. Test from a phone on cellular with Wi-Fi off: open `http://HOME_PUBLIC_IP:50080/healthz` (the address is in `~/.nocturne/away.env` on the M5). It must show `ok`.

## 3. The M5, last checks at home

```bash
cd ~/nocturne_repo
source ~/.nocturne/away.env
curl -s --max-time 5 http://$TRACKER_LAN/healthz
curl -s http://$TRACKER_LAN/api/hosts | python3 -m json.tool | grep -E '"host"|"state"'
```

`air` must be `online`.

## 4. The M5 at Lior's home

1. Work VPN off. Then:

```bash
cd ~/nocturne_repo
source ~/.nocturne/away.env
curl -s --max-time 8 http://$TRACKER/healthz
```

It must print `ok`. If not, go to section 6.

2. The M5's own address at Lior's goes into the away peer list (the ranks of the M5 listen on it):

```bash
M5_LAN=$(ipconfig getifaddr en0)
sed -i '' -E "s/^( +bind: ).*/\1$M5_LAN/" ~/.nocturne/peers_away.yaml
grep -n "bind:" ~/.nocturne/peers_away.yaml
```

3. The M5 is the operator (must print `True`), and the Air answers an order:

```bash
~/dev/nocturne-torch/bin/python -c "import os; from nocturne.net.client import Tracker, parse; t = Tracker(*parse(os.environ['TRACKER'])); print(t.whoami()['local']); print(t.run('air', 'status', {'tag': 'x'}, 60))"
```

4. Lior's machine joins. On Lior's machine, with the value of `$TRACKER` typed in place of TRACKER:

```bash
curl -fsSL http://TRACKER/join | bash -s -- --name lior
```

On a Mac paste it into Terminal on that Mac. Then on the M5:

```bash
curl -s http://$TRACKER/api/hosts | python3 -m json.tool | grep -E '"host"|"state"'
```

5. The links, relay only first (asks no router):

```bash
~/dev/nocturne-torch/bin/python -m nocturne.net.netlinks --tracker $TRACKER --hosts m5,air,lior --paths lan,relay --peers ~/.nocturne/peers_away.yaml --out ~/.nocturne/net/away_links.json --peers-out ~/.nocturne/net/away_peers.yaml
```

The full ladder (default `--paths`) asks Lior's router for run ports 50077 and 50078 through the M5 and through Lior's machine. Ohad's go-ahead of 2026-12-09 covers run ports on the two home routers. The mapping list of Lior's router, before and after:

```bash
~/dev/nocturne-torch/bin/python -m nocturne.net.portmap list
```

Ohad's router has no mapping protocol, so there is no list to read there.

## 5. The runs (section C of 05_AWAY_RUN.md)

Predictions go into `PREDICTIONS.md` block I before each step. Every run: `--timeline --link-probe --warmup 1 --network internet`, workload W1. Common part:

```bash
cd ~/nocturne_repo
source ~/.nocturne/away.env
RUN="$HOME/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp.hybrid_run --session-dir experiments/session14_trust --peers $HOME/.nocturne/peers_away.yaml --tracker $TRACKER --workload experiments/session11_measure/workload_w1.json --warmup 1 --link-probe --timeline --network internet"
P=experiments/session14_trust/placements
```

C1, relay only, 1.5B PP2, three runs:

```bash
for r in 1 2 3; do $RUN --placement $P/AW_pp2_15b_m5_air.yaml --paths relay --run-id AW_net_pp2_15b_relay_r$r; done
```

C2, the full ladder, 1.5B then 7B:

```bash
for r in 1 2 3; do $RUN --placement $P/AW_pp2_15b_m5_air.yaml --run-id AW_net_pp2_15b_ladder_r$r; done
for r in 1 2 3; do $RUN --placement $P/AW_pp2_7b_m5_air.yaml --run-id AW_net_pp2_7b_ladder_r$r; done
```

C4, one TP2 run of 7B:

```bash
$RUN --placement $P/V3_r3_tp2_m5_air.yaml --run-id AW_net_tp2_7b_r1
```

A 7B run needs up to 3.5 minutes before its first line while the Air checks its cached slices. That is not a hang.

C3, three hosts: the planner reads the registry of the M5, and the agents are known to the registry of the Air. So `--auto` needs the files of step 4.5 (`--links`, `--peers`) and a profiles file from `netlinks --profiles-out`. This path was not rehearsed at home. If it does not plan, write the placement by hand from `V5_pp3_choice.yaml` with `lior` in place of `gtx`, and say so in the record. The Air's cache holds every whole layer of 7B bf16 from 6 to 28, so any stage of the Air inside that range ships nothing.

C5, the live page: `http://TRACKER/` from a phone shows the workers. It shows no runs in this layout (the run index is on the M5).

What is in the Air's cache (shipped and checked at home on 2026-12-19): 1.5B bf16 layers 14 to 28 with the output layer; 7B bf16 whole layers 6 to 28 with the output layer; the 7 of 28 share of 7B for TP2.

## 6. Reading the Air from Lior's home, and what to do when it does not appear

The Air has no ssh open to the internet, on purpose. Everything is read through the tracker:

- The page `http://TRACKER/` : the table of workers, `air` online or gone.
- `curl -s http://$TRACKER/api/hosts` : state, the seconds since the last sign of life, the code hashes.
- An order as in step 4.3. `preflight` in place of `status` gives the free disk, the power state and the clock offset.

When `http://$TRACKER/healthz` does not answer from the M5:

1. Try it from a phone on cellular. If the phone gets `ok`, the fault is on the M5's side: the work VPN is on, or Lior's network blocks port 50080 going out.
2. If the phone gets nothing, the fault is at Ohad's home, and it cannot be repaired from outside. The causes, most likely first: the Air restarted for an update or went to sleep; the home's public address changed (it is not fixed); the router lost the forward; the Air got another LAN address.
3. Someone at Ohad's home can repair it: run the start line of section 1 in Terminal on the Air, and read the home's address with `curl -4 ifconfig.me`. A new address goes into `~/.nocturne/away.env`, and the operator key must be stored under the new address too (the same key, a second entry in `~/.nocturne/operator_keys.json`).

When the tracker answers and `air` is shown as gone: the agent on the Air died and the tracker did not. There is no order that starts an agent. The runs with the Air cannot run; the M5 and Lior's machine still can.

Do not open the Air's ssh to the internet and do not improvise a tunnel (05_AWAY_RUN.md section D).

## 7. When Ohad is home again

1. On the Air in Terminal: `bash ~/.nocturne/bin/tracker_host.sh stop`. Then the agent may stay or leave, his choice (`curl -fsSL http://TRACKER/join | bash -s -- --leave` needs a running tracker to fetch the script from).
2. Remove the forward of port 50080 in the router. Remove also the forward to the Air's ssh from session 12 if it is still there.
3. Delete `~/.nocturne/tracker/operator.key` on the Air and `~/.nocturne/operator_keys.json` on the M5, so the key of this day is not used again.
4. Turn "Install macOS updates" on again on the Air.
5. The M5 stopped its own `caffeinate`? Check with `pgrep -fl caffeinate`.

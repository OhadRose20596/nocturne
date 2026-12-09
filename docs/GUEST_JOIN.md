# Joining a Nocturne session with your own machine

For a person who lends a Mac or a Linux machine to one session. You paste one line. You remove everything with one line.
The person who runs the session gives you the tracker address. Below it is written `TRACKER:PORT`.

Hebrew version: `docs/he/GUEST_JOIN.md`. How it works inside: `docs/INTERNET.md`.

## Before you start

- macOS on Apple silicon, or Linux (WSL2 on Windows counts as Linux). A terminal. `curl` and `tar`, which both systems have.
- 4 GB of free disk for the install, plus the model weights the session sends you (1.8 GB for the small model, up to about 15 GB for a large one).
- Keep the machine on power and connected. On a Mac the agent keeps the machine awake while it runs.
- You need no administrator password, no router setup, no VPN and no account.

## Join

```bash
curl -fsSL http://TRACKER:PORT/join | bash
```

The script prints every step. When it ends it prints what it changed and the address of the live page.
It took 19 seconds on a Mac with a fast connection. Most of the time is the download of torch, so a slow connection needs a few minutes.
The script installs the torch version that the coordinator of the session runs, not the newest one. It reads the version back after the install and stops when it is another one.

Two options, added after `bash -s --`:

```bash
curl -fsSL http://TRACKER:PORT/join | bash -s -- --name my-mac
```

```bash
curl -fsSL http://TRACKER:PORT/join | bash -s -- --no-map
```

`--name` sets the name your machine is listed under. Without it the name is your hostname.
`--no-map` is explained under "Your router" below.

## What it changes on your machine

Everything is inside one folder, `~/.nocturne`. Nothing else is touched. No shell profile is edited.

| what | where | size |
|---|---|---|
| A Python environment with torch | `~/.nocturne/venv` | about 0.7 GB |
| The installer's downloads (`uv`, and a Python 3.12 if you have none) | `~/.nocturne/uv`, `~/.nocturne/bin` | about 0.7 GB |
| The Nocturne code, as the tracker serves it | `~/.nocturne/src` | 1.5 MB |
| The agent's log and state | `~/.nocturne/agent` | small |
| Model weights, when a run uses your machine | `~/.nocturne/cache` | the size of the model part you hold |

One process runs: the worker agent. It makes outbound connections to the tracker only. It opens no port by itself.
On its first start it makes a random key (`~/.nocturne/agent/worker.json`). The tracker gives orders for your machine's name only to the holder of that key.
It does three kinds of things when the tracker asks: measure your machine (a short benchmark), start and stop the model process of a run, and send back the log files of that run.
It cannot run a shell command. The list of things it can do is fixed in the code you installed.

## The question macOS may ask

During a run macOS may show: "Do you want the application Python to accept incoming network connections?"

- **Allow** gives the fastest path. Other machines of the run can then connect to yours directly.
- **Deny** also works. The run then goes through the relay on the tracker, which is slower.

## Your router

During a run, the agent asks your home router to forward one port to your machine (UPnP or NAT-PMP, the way a BitTorrent client does).
It asks only for the ports of a run (50070 to 50078), never for another port of your machine.
It removes the forward when the run ends, when the agent stops, and on its next start after a crash. A forward your router does not confirm as removed stays written in `~/.nocturne/agent/mappings.json` and is tried again.
Many routers refuse, and that is fine: the run then uses another path.
If you do not want your router to be asked at all, join with `--no-map`.

## Watch

Open `http://TRACKER:PORT/` in a browser. The page shows the machines, the run in flight with the progress of the weights, and the runs that ended.
It is read only. Your machine appears under "Workers" a few seconds after you join.

## Leave

```bash
curl -fsSL http://TRACKER:PORT/join | bash -s -- --leave
```

It stops the agent, removes any port forward the agent made, gives your machine's name back to the tracker, and deletes what the join made, with the weights. It prints every folder it removes.
It removes only what the join made. The join writes down which folders it created (`~/.nocturne/agent/joined.env`). A folder that was in `~/.nocturne` before you joined stays, with everything in it. On a machine that never joined, the line removes nothing.
If your router did not confirm that a port forward is gone, the line says so and stops before it deletes anything. Run it again a few minutes later. A forward ends by itself within two hours.
After it, nothing of Nocturne is left on your machine. If the tracker is off, the line cannot fetch the script. Then stop the agent by hand and delete the folder (only if the whole folder is the join's):

```bash
kill "$(cat ~/.nocturne/agent/agent.pid)"
```

```bash
rm -rf ~/.nocturne
```

## What you should know before you agree

This is a research prototype. Security is deferred on purpose (decision ADR-009 of the project), not solved.

- The connection to the tracker is not encrypted and nobody is authenticated.
- Whoever runs the tracker decides what the agent starts on your machine, inside its fixed list. The code it runs is the code the tracker served.
- A port your router forwards during a run accepts a connection only with the random token of that run. The token is sent in clear text.

So join only a tracker run by someone you know, on a network you trust, and leave when the session ends.

## When something goes wrong

| what you see | what it means |
|---|---|
| `the tracker at ... does not answer` | The address is wrong, or the tracker is off. Ask the person who runs the session |
| `less than 4 GB free` | Free some disk space and paste the line again |
| `the agent stopped at once` | The script prints the agent's last lines. Send them to the person who runs the session |
| Your machine is listed as `gone` | The agent has not been heard for 90 seconds. It reconnects by itself. If the machine slept, wake it |

The agent's log is `~/.nocturne/agent/agent.log`.

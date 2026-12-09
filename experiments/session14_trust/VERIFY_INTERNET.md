# Session 14, part 0: verification record

Kept while the work of `03_INTERNET.md` goes on. Written by Claude Code on the M5. Line numbers are those of commit `580f79d`, before any change of this part.

## 1. What the engine does today (section 0 of the prompt)

| point of the prompt | found | where |
|---|---|---|
| A rank binds the `bind` address of its host, and every peer connects to that same address | Holds. One address per host. It is used to listen and to connect | `launch.py:46` (`host_addrs` reads `bind`), `plan.py:585` (`listen_addrs`), `hybrid.py:880` (`address`: `127.0.0.1` on the same host, else `hosts[host]`), `hybrid.py:894` and `hybrid.py:1114` (the two connects) |
| There is no address for reaching a host from outside its home | Holds. `networks` in `peers.yaml` is read by the bench and the join tool only, never by the engine | `operate.py:99` |
| The coordinator starts remote ranks, the profile and the link probe over ssh | Corrected. It is the operator that does this. The coordinator process needs no ssh | ranks: `operate.py:244` and `bench/runner.py:38`. Profile: `profile.py:315`. Link probe: `linkprofile.py:59`. Preflight, collect, stop: `hybrid_run.py:294`, `operate.py:305`, `operate.py:328` |
| The listeners accept any peer | Holds. A connection needs only a HELLO frame with a role and a gid | `hybrid.py:846` to `hybrid.py:862`, `transport.py:248` |
| No frame is deserialized with pickle | Holds for every frame kind. Table below | section 1.1 |
| Weight slices are cached by sha256, a cut shipment resends only the missing slices | Holds, per slice. A slice that was cut in the middle is dropped and sent again whole | `shipping.py:296` (`cached`), `shipping.py:317` (the need list), `shipping.py:348` (temporary file), `shipping.py:373` (rename after the sha256 matched), `shipping.py:378` (the part file is removed on any abnormal end) |

Two things that the last point hides, for B7:

1. The unit of a resend is the slice, not the chunk. The largest slice of Qwen2.5 7B in bf16 is the embedding, about 1.09 GB when one rank holds all of it. At a home upload of 2.5 MB/s that is 7 minutes of work lost by a cut near its end.
2. Nothing resumes by itself. A cut shipment ends the run (`ENGINE_DESIGN.md` section 8). The next run sends what is missing.

### 1.1 How every frame kind is decoded

Searched `nocturne/` and `scripts/` for `pickle`, `marshal`, `dill`, `shelve`, `torch.load`, `allow_pickle`, `yaml.load(`, `eval(` and `exec(`.
Hits: `np.load` of `first_logits.npz` in `hybrid_run.py:395` and `hybrid_run.py:740` (a local file written by the same run, `allow_pickle` stays at its default, False), and `exec` in `bench/check/graders/code.py:22` (the code grader of the bench, not on any link). Every YAML read is `yaml.safe_load`.

| kind | payload | decoded by | where |
|---|---|---|---|
| every frame | 16 byte header, dims | `struct.unpack` | `transport.py:201`, `transport.py:202` |
| HELLO | JSON | `json.loads` | `hybrid.py:862` (hybrid), `engine.py:359` (the two rank engine), `microbench.py:60` |
| PLAN | JSON | `json.loads`, then `RankSpec.from_json` (a dataclass constructor) and `config_from_json` | `hybrid.py:947`, `plan.py:236` |
| WEIGHTS manifest | JSON, sha256 fields checked as 64 hex digits before they name a file | `json.loads`, `check_manifest` | `shipping.py:312`, `shipping.py:273` |
| WEIGHTS need | JSON list of integers, range checked | `json.loads` | `shipping.py:246` |
| WEIGHTS chunk | raw bytes, CRC32 in the header | written to a file | `shipping.py:352` |
| WEIGHTS end, done | none | header fields | `shipping.py:338` |
| WEIGHTS ack | a reason as text | `bytes.decode` | `shipping.py:265` |
| READY, ERROR | JSON | `json.loads`; an ERROR text is also only decoded | `hybrid.py:1152`, `hybrid.py:1198`, `hybrid.py:1400`, `shipping.py:243`, `probe.py:50` |
| CLOCK | two int64 | `struct.unpack` | `clock.py:53` |
| TOKEN | int64 values | `numpy.frombuffer` | `hybrid.py:742` |
| HIDDEN | raw values in the dtype of the header | `numpy.frombuffer` (dtype name from a fixed table) | `hybrid.py:743`, `engine.py:57`, `transport.py:48` |
| ALLREDUCE | raw values | `torch.frombuffer` | `hybrid.py:462`, `hybrid.py:147` |
| HEAD | index and value in the header, optional logits | header fields, `torch.frombuffer` | `hybrid.py:1203`, `hybrid.py:1205`, `hybrid.py:1410`, `hybrid.py:1412` |
| METRICS, RESET, SHUTDOWN | none | | `hybrid.py:822` to `hybrid.py:830` |
| METRICS_REPLY | JSON | `json.loads` | `hybrid.py:1467`, `engine.py:315` |
| PROBE | random bytes, or a JSON command, or a JSON result | none, `json.loads` | `probe.py:126`, `probe.py:141`, `probe.py:174` |
| STEP (the two rank engine of session 4) | raw values | `numpy.frombuffer` | `engine.py:383` |

Result: no frame is deserialized with pickle. The stop condition of the prompt does not apply.

Found on the way, and handled in this part because the port will face the internet:

- `Link.recv` allocates the payload length of the header before it knows who sent the frame (`transport.py:167`). One 16 byte header can ask a rank for 4 GiB. The new handshake reads the first frame of a connection with a size limit, before anything else is read from it (`docs/INTERNET.md` section 5). The old path is unchanged.
- A dtype code outside the table raises `KeyError` in `transport.py:215`. That ends the link, which is the right outcome.

// Pages of the operator console. Data comes from /api; nothing here is trusted as markup.
import { h, put, chartCard, dataTable, stackedColumns, hBars, stackedRows, dotRange, strip, hideTip } from "/charts.js";

// ---- api and formatting ------------------------------------------------------------------------------------------------------
const api = {
  async get(path) { return (await fetch(path)).json(); },
  async post(path, body) {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Nocturne-Dashboard": "1" }, body: JSON.stringify(body || {}) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "request failed");
    return data;
  },
};
const NA = "n/a";
const int = n => n == null ? NA : Math.round(n).toLocaleString("en-US");
const dur = sec => sec == null ? NA : sec < 10 ? `${sec.toFixed(1)} s` : sec < 60 ? `${Math.round(sec)} s` : sec < 3600 ? `${Math.floor(sec / 60)} min ${Math.round(sec % 60)} s`
  : `${Math.floor(sec / 3600)} h ${Math.round((sec % 3600) / 60)} min`;
const ms = v => v == null ? NA : v < 1 ? `${v.toFixed(2)} ms` : v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(v < 10000 ? 2 : 1)} s`;
const bytes = b => b == null ? NA : b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : b >= 1e3 ? `${(b / 1e3).toFixed(1)} kB` : `${Math.round(b)} B`;
const day = ts => new Date(ts * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
const when = ts => ts == null ? NA : new Date(ts * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
const ago = ts => { if (ts == null) return "never"; const d = Date.now() / 1000 - ts; return d < 90 ? "just now" : d < 3600 ? `${Math.round(d / 60)} min ago` : d < 86400 ? `${Math.round(d / 3600)} h ago` : `${Math.round(d / 86400)} days ago`; };
const shortModel = m => String(m || "unknown").replace("-Instruct", "").replace("-instruct", "");
const median = xs => { const a = [...xs].sort((x, y) => x - y); return a.length ? (a.length % 2 ? a[(a.length - 1) / 2] : (a[a.length / 2 - 1] + a[a.length / 2]) / 2) : null; };
const OUTCOME = { completed: ["good", "Completed"], unfinished: ["warn", "No outcome recorded"], plan_rejected: ["bad", "Plan rejected"], rank_failed: ["bad", "A rank failed"],
  shipped: ["", "Weights shipped"], error: ["bad", "Error"], preflight_failed: ["bad", "Preflight failed"], setup_failed: ["bad", "Setup failed"], coordinator_stalled: ["bad", "Coordinator stalled"] };
const outcomePill = o => { const [cls, label] = OUTCOME[o] || ["bad", o]; return h("span", { class: "pill " + cls }, label); };
const FINISH = { stop: "ended by itself", length: "stopped at the token limit" };
const STATES = [
  { key: "compute", label: "Compute", color: "var(--state-compute)" },
  { key: "transfer", label: "Transfer (copy, send)", color: "var(--state-transfer)" },
  { key: "net_wait", label: "Wait, data in flight", color: "var(--state-net-wait)" },
  { key: "peer_wait", label: "Wait, peer has not started to send", color: "var(--state-peer-wait)" },
  { key: "wait", label: "Wait (network or peer, not separable at this clock bound)", color: "var(--state-wait)" },
  { key: "idle", label: "Idle", color: "var(--state-idle)" },
];
// the server gives a device whose wait split cannot be read one "wait" in place of the two; null is "does not apply to this device"
const stateParts = d => STATES.map(st => st.key in d.ms ? d.ms[st.key] : null);
const splitWords = d => d.split_reliable !== false ? "kept" : d.near_split_share_of_wait == null ? "not separable (the record has no clock bound check)"
  : d.no_clock_ms ? `not separable: ${d.no_clock_ms.toFixed(1)} ms of the two waits has a rank with no clock measurement at one end`
  : `not separable: ${Math.round(100 * d.near_split_share_of_wait)}% of the two waits is within one clock bound (up to ${d.bound_ms.toFixed(2)} ms) of their split point`;
const PARTS = [
  { key: "compute", label: "Compute", color: "var(--s1)", get: m => (m.compute || 0) + (m.other || 0) },
  { key: "transfer", label: "Copy to host and send", color: "var(--s2)", get: m => (m.host_copy || 0) + (m.send || 0) },
  { key: "allreduce", label: "Wait for the group (all-reduce)", color: "var(--s3)", get: m => m.allreduce_wait || 0 },
  { key: "idle", label: "Wait for input", color: "var(--idle)", ink: "var(--idle-ink)", get: m => m.recv_wait || 0 },
];

function select(options, value, onchange, attrs) {
  const el = h("select", { onchange: () => onchange(el.value), ...(attrs || {}) }, options.map(o => Array.isArray(o) ? h("option", { value: o[0] }, o[1]) : o));
  el.value = value;
  return el;
}
function seg(options, value, onchange) {
  const el = h("div", { class: "seg", role: "group" });
  const paint = v => put(el, ...options.map(([val, label]) => h("button", { type: "button", "aria-pressed": String(val === v), onclick: () => { paint(val); onchange(val); } }, label)));
  paint(value);
  return el;
}
const tile = (label, value, note, unit) => h("div", { class: "tile" }, h("div", { class: "label" }, label),
  h("div", { class: "value" }, value, unit ? h("small", null, " " + unit) : null), note ? h("div", { class: "note" }, note) : null);
const head = (title, text, ...actions) => h("div", { class: "head" }, h("div", null, h("h1", null, title), text ? h("p", null, text) : null), h("div", { class: "actions" }, actions));
const copyBtn = text => { const b = h("button", { type: "button", onclick: async () => { await navigator.clipboard.writeText(text); b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy", 1500); } }, "Copy"); return b; };
const ageOf = sec => sec == null ? "age unknown" : sec < 90 ? `${Math.round(sec)} s old` : sec < 5400 ? `${Math.round(sec / 60)} minutes old` : sec < 172800 ? `${Math.round(sec / 3600)} hours old` : `${Math.round(sec / 86400)} days old`;
// Tracker mode (docs/DASHBOARD.md section 13): what the page reads from the tracker, and whether it may give an order.
function guestWords(p, t) {
  if (!p || !t || t.read_only) return null;
  if (p.mode === "off") return "Guest view off: nothing of a run goes to the tracker's page (--publish off).";
  const what = p.mode === "pages" ? "Guest view: the tracker's page shows the run in flight, and when a run ends its run card and its timeline. They hold the model, the workload, the placement, the host names and the times of the run, and anyone who reaches the tracker's port can read them. A page that holds a prompt or answer text of its run is not sent."
    : "Guest view: the tracker's page shows the run in flight. No page of a finished run is sent (--publish live).";
  return what + (p.error ? ` Last try: ${p.error}.` : p.live ? ` ${p.live} run${p.live > 1 ? "s" : ""} shown there now.` : "");
}
function trackerNote(t, push) {
  if (!t) return null;
  const first = t.ok ? `Tracker mode. The hosts and the registry of this page are those of the tracker at ${t.tracker}.`
    : `Tracker mode, but the tracker at ${t.tracker} does not answer${t.error ? " (" + t.error + ")" : ""}. The list is the last one it gave.`;
  return h("div", { class: "callout" + (t.ok ? "" : " bad"), style: { marginBottom: "16px" } }, h("div", null, first),
    h("div", { class: "small" }, t.read_only ? h("span", null, h("b", null, "Read only for hosts behind an agent. "), `${t.why_read_only}. Join now, Benchmark, a plan and a run that need a host behind an agent are refused. What this machine does by itself or over ssh (a plan and a run of its own hosts, enroll, the receiver) still works.`)
      : "This machine holds the operator key: Join now, Benchmark, plans and runs go through the tracker. The key is the only check the tracker makes. Security is deferred by ADR-009, not forgotten."),
    guestWords(push, t) ? h("div", { class: "small" }, guestWords(push, t)) : null);
}
const PATH_NAME = { lan: "direct, same home", mapped: "direct, mapped port", reverse: "direct, dialed back", punch: "direct, hole punched", relay: "relay", loopback: "same machine" };

// ---- shared data ---------------------------------------------------------------------------------------------------------------
const cache = { runs: null, runsAt: 0, peers: null, placements: null };
async function loadRuns(force) {
  if (force || !cache.runs || Date.now() - cache.runsAt > 15000) { const d = await api.get("/api/runs"); cache.runs = d.runs; cache.runsAt = Date.now(); }
  return cache.runs;
}
async function loadPeers(hours = 24) { cache.peers = await api.get("/api/peers?hours=" + hours); return cache.peers; }
const reachable = p => p.status && p.status.ok;

let activeSubs = [], timers = [], lastActive = [], cleanups = [];
async function pollActive() {
  try { lastActive = (await api.get("/api/active")).active; } catch { return; }
  sideFoot();
  activeSubs.forEach(fn => fn(lastActive));
}
function sideFoot() {
  const foot = document.getElementById("side-foot");
  put(foot, lastActive.length ? h("a", { href: "#/run", class: "pill live" }, lastActive.length + " run in flight") : h("span", null, "No run in flight"),
    h("span", null, "Local page. No sign-in."));
}

// ---- pieces ----------------------------------------------------------------------------------------------------------------------
function stagesView(stages, coordinator) {
  const out = [];
  stages.forEach((st, i) => {
    if (i) out.push(h("span", { class: "arrow", "aria-hidden": "true" }, "→"));
    const kind = st.ranks.length > 1 ? `tensor parallel group of ${st.ranks.length}` : stages.length === 1 ? "the whole model on one machine" : "pipeline stage";
    const extra = [st.embed ? "embedding" : null, st.lm_head ? "output head" : null].filter(Boolean).join(", ");
    out.push(h("div", { class: "stage" },
      h("div", null, h("b", null, st.name || "stage " + i), st.layers ? ` · layers ${st.layers[0]} to ${st.layers[1]}` : ""),
      h("div", { class: "cap" }, kind + (extra ? " · " + extra : "")),
      st.ranks.map((r, k) => h("div", { class: "rank" }, h("span", null, h("b", null, r.host), " ", h("span", { class: "muted" }, r.device || "")),
        h("span", { class: "muted" }, [i === 0 && k === 0 && coordinator === r.host ? "coordinator" : null, r.heads && r.heads[0] != null && st.ranks.length > 1 ? `heads ${r.heads[0]} to ${r.heads[1]}` : null].filter(Boolean).join(" · "))))));
  });
  return h("div", { class: "stages" }, out);
}
function stagesOfRun(run) {
  const by = new Map();
  for (const r of run.ranks) { if (!by.has(r.stage)) by.set(r.stage, { name: r.stage, layers: r.layers, ranks: [] }); by.get(r.stage).ranks.push(r); }
  return [...by.values()];
}
function liveCard(a, onDone) {
  const pct = a.prompts_total ? Math.min(100, 100 * a.prompts_done / a.prompts_total) : 0;
  const est = a.estimate && a.estimate.seconds ? Math.max(0, a.estimate.seconds - a.elapsed_s) : null;
  const stop = a.from_dashboard ? h("button", { class: "danger", onclick: async () => {
    if (!confirm(`Stop run ${a.run_id}? The operator interrupts its ranks and its coordinator.`)) return;
    try { await api.post("/api/runs/stop", { run_id: a.run_id }); } catch (e) { alert(e.message); }
    if (onDone) onDone();
  } }, "Stop run") : h("span", { class: "muted small" }, "Started from a terminal. Stop it there.");
  return h("section", { class: "card stack" },
    h("div", { class: "banner" }, h("div", null, h("span", { class: "pill live" }, "Run in flight"), " ", h("b", { class: "mono" }, a.run_id || "unnamed"),
      h("div", { class: "muted small" }, `${a.session} · ${a.placement || ""}`),
      a.phase || a.net ? h("div", { class: "small" }, a.net ? h("span", { class: "chip" }, "through the tracker") : null, a.phase ? ` Now: ${a.phase}.` : "") : null), stop),
    h("div", null, h("div", { class: "progress", role: "progressbar", "aria-valuenow": Math.round(pct), "aria-valuemin": 0, "aria-valuemax": 100 }, h("i", { style: { width: pct + "%" } })),
      h("div", { class: "row small muted", style: { marginTop: "6px" } }, h("span", null, `${a.prompts_done} of ${a.prompts_total} prompts done`), h("span", null, `${int(a.tokens_done)} tokens`),
        a.tokens_per_s != null ? h("span", null, `${a.tokens_per_s.toFixed(2)} tokens per second so far`) : null,
        h("span", null, "running for " + dur(a.elapsed_s)), est != null ? h("span", null, est > 0 ? `about ${dur(est)} left by the estimate` : "past the estimate") : null)),
    ...shipBars(a.ship),
    h("details", null, h("summary", null, "Operator log, last lines"), h("pre", null, (a.log || []).slice(-14).join("\n") || "no output yet")));
}
// Weights on their way to a rank (docs/INTERNET.md section 10): bytes, rate and time left, from the [ship] lines of the log.
function shipBars(ship) {
  return (ship || []).filter(s => s.need > 0).map(s => { const pct = Math.min(100, 100 * s.sent / s.need);
    return h("div", null, h("div", { class: "row small muted" }, h("span", null, `Weights to ${s.rank}: ${bytes(s.sent)} of ${bytes(s.need)}`),
        s.mb_per_s != null ? h("span", null, `${s.mb_per_s.toFixed(2)} MB/s`) : null,
        h("span", null, s.done ? "done" : s.left_s != null ? `about ${dur(s.left_s)} left` : "starting")),
      h("div", { class: "progress", role: "progressbar", "aria-valuenow": Math.round(pct), "aria-valuemin": 0, "aria-valuemax": 100 }, h("i", { style: { width: pct + "%" } }))); });
}
function liveArea(emptyNode) {
  const el = h("div", { class: "stack" });
  const paint = list => put(el, ...(list.length ? list.map(a => liveCard(a, pollActive)) : emptyNode ? [emptyNode] : []));
  paint(lastActive);
  activeSubs.push(paint);
  return el;
}
function runRows(runs, { machines = true, pick = null, onPick = null } = {}) {
  const numeric = ["Tokens", "Per decode step", "Sent per step", "Total time"];
  return h("div", { class: "scroll" }, h("table", null,
    h("thead", null, h("tr", null, [pick ? "Compare" : null, "Started", "Run", "Model", "Split", machines ? "Machines" : null, "Tokens", "Per decode step", "Sent per step", "Total time", "Outcome"].filter(Boolean)
      .map(c => h("th", { class: numeric.includes(c) ? "num" : "" }, c)))),
    h("tbody", null, runs.map(r => h("tr", { class: "click", onclick: () => { location.hash = `#/runs/${r.session}/${r.run_id}`; } },
      pick ? h("td", { onclick: ev => ev.stopPropagation() }, h("input", { type: "checkbox", checked: pick.has(r.id), "aria-label": "Compare " + r.run_id,
        onchange: ev => { if (ev.target.checked) pick.add(r.id); else pick.delete(r.id); onPick(); } })) : null,
      h("td", { class: "num", style: { textAlign: "left" } }, when(r.ts)),
      h("td", null, h("a", { class: "mono", href: `#/runs/${r.session}/${r.run_id}` }, r.run_id),
        h("div", { class: "sub" }, r.session, r.net ? " · net mode" + (r.path_counts ? ": " + Object.entries(r.path_counts).map(([k, n]) => `${n} ${PATH_NAME[k] || k}`).join("; ") : "") : "")),
      h("td", null, shortModel(r.model)), h("td", null, r.mode),
      machines ? h("td", null, r.hosts.join(", ") || NA) : null,
      h("td", { class: "num" }, r.tokens_out ? int(r.tokens_out) : NA), h("td", { class: "num" }, ms(r.ms_per_step)),
      h("td", { class: "num" }, r.bytes_per_step ? bytes(r.bytes_per_step) : NA), h("td", { class: "num" }, dur(r.wall_s)),
      h("td", null, outcomePill(r.outcome)))))));
}

// ---- overview --------------------------------------------------------------------------------------------------------------------
const ovFilter = { range: "30", model: "", mode: "" };
async function pageOverview(main) {
  const [runs, pd] = await Promise.all([loadRuns(), loadPeers()]);
  const body = h("div", { class: "stack" });
  const models = [...new Set(runs.map(r => r.model))].sort();
  const filters = h("div", { class: "filters" },
    seg([["7", "7 days"], ["30", "30 days"], ["90", "90 days"], ["all", "All time"]], ovFilter.range, v => { ovFilter.range = v; draw(); }),
    select([["", "All models"], ...models.map(m => [m, shortModel(m)])], ovFilter.model, v => { ovFilter.model = v; draw(); }, { "aria-label": "Model" }),
    select([["", "All splits"], ["single", "single machine"], ["PP", "PP (pipeline)"], ["TP", "TP (tensor parallel)"], ["hybrid", "hybrid"]], ovFilter.mode, v => { ovFilter.mode = v; draw(); }, { "aria-label": "Split" }));
  main.append(head("Overview", "Machines, runs and where the time of a run goes. Time is background here, not a target (team decision T1)."), liveArea(), filters, body);

  function draw() {
    const now = Date.now() / 1000, since = ovFilter.range === "all" ? 0 : now - Number(ovFilter.range) * 86400;
    const rs = runs.filter(r => (r.ts || 0) >= since && (!ovFilter.model || r.model === ovFilter.model) && (!ovFilter.mode || r.mode === ovFilter.mode));
    const ok = rs.filter(r => r.outcome === "completed"), up = pd.peers.filter(reachable);
    const big = ok.map(r => ({ r, b: r.ranks.reduce((a, k) => a + (k.weight_bytes || 0), 0) })).sort((a, b) => b.b - a.b)[0];
    const tiles = h("div", { class: "tiles" },
      tile("Machines reachable", `${up.length}`, pd.peers.length ? `of ${pd.peers.length} in peers.yaml` + (pd.tracker ? " and on the tracker" : "") : "peers.yaml is empty", null),
      tile("Runs", int(rs.length), rs.length ? `${ok.length} completed, ${rs.length - ok.length} not` : "none in this range"),
      tile("Tokens generated", int(ok.reduce((a, r) => a + (r.tokens_out || 0), 0)), `${int(ok.reduce((a, r) => a + (r.decode_steps || 0), 0))} decode steps`),
      tile("Largest model completed", big && big.b ? bytes(big.b) : NA, big && big.b ? `${shortModel(big.r.model)} on ${big.r.hosts.length} machine${big.r.hosts.length > 1 ? "s" : ""}` : "no completed run in this range"));

    // runs per day or week
    const first = rs.length ? Math.min(...rs.map(r => r.ts || now)) : now;
    const span = Math.max(1, Math.ceil((now - Math.max(since, first)) / 86400) + 1), step = span > 45 ? 7 : 1;
    const start = new Date((now - (Math.ceil(span / step) * step - 1) * 86400) * 1000); start.setHours(0, 0, 0, 0);
    const cols = Array.from({ length: Math.ceil(span / step) }, (_, i) => {
      const t0 = start.getTime() / 1000 + i * step * 86400;
      return { t0, label: day(t0), title: step === 7 ? `week of ${day(t0)}` : day(t0), values: [0, 0] };
    });
    for (const r of rs) { const i = Math.floor(((r.ts || 0) - cols[0].t0) / (step * 86400)); if (cols[i]) cols[i].values[r.outcome === "completed" ? 0 : 1]++; }
    const outSeries = [{ label: "Completed", color: "var(--s1)" }, { label: "Not completed", color: "var(--critical)" }];

    // share of a decode step per machine
    const acc = {};
    for (const r of ok) for (const k of r.ranks) if (k.ms && k.ms.total_ms) {
      const a = acc[k.host] || (acc[k.host] = { n: 0, runs: new Set(), parts: PARTS.map(() => 0) });
      const vals = PARTS.map(p => p.get(k.ms)), tot = vals.reduce((x, y) => x + y, 0) || 1;
      vals.forEach((v, i) => a.parts[i] += v / tot); a.n++; a.runs.add(r.id);
    }
    const shareRows = Object.entries(acc).map(([host, a]) => ({ label: host, sub: `${a.runs.size} run${a.runs.size > 1 ? "s" : ""}`, parts: a.parts.map(v => v / a.n) })).sort((a, b) => b.parts[0] - a.parts[0]);

    // one machine against many: per model, one row per split and number of machines
    const SPLITS = [["single", "One rank"], ["PP", "PP"], ["TP", "TP"], ["hybrid", "Hybrid"]];
    const byModel = new Map();
    for (const r of runs) if ((r.ts || 0) >= since && (!ovFilter.model || r.model === ovFilter.model) && r.outcome === "completed" && r.ms_per_step) {
      if (!byModel.has(r.model)) byModel.set(r.model, new Map());
      const cells = byModel.get(r.model), key = r.mode + "|" + r.hosts.length;
      if (!cells.has(key)) cells.set(key, { mode: r.mode, machines: r.hosts.length, ms: [], by: [], ranks: new Set() });
      const c = cells.get(key); c.ms.push(r.ms_per_step); c.ranks.add(r.n_ranks); if (r.bytes_per_step) c.by.push(r.bytes_per_step);
    }
    const benches = [...byModel.entries()].map(([model, cells]) => {
      const one = cells.get("single|1"), ref = one ? median(one.ms) : null, rows = [];
      for (const [mode, name] of SPLITS) {
        if (ovFilter.mode && mode !== ovFilter.mode && mode !== "single") continue;
        [...cells.values()].filter(c => c.mode === mode).sort((x, y) => x.machines - y.machines).forEach((c, i) => {
          const mid = median(c.ms), ratio = ref && mode !== "single" ? mid / ref : null, by = c.by.length ? median(c.by) : 0;
          const times = ratio ? `${ratio.toFixed(ratio < 10 ? 1 : 0)}x` : null;
          rows.push({ label: `${name} \u00b7 ${c.machines} machine${c.machines > 1 ? "s" : ""}`, split: name, machines: c.machines, gap: i === 0 && rows.length > 0,
            mid, lo: Math.min(...c.ms), hi: Math.max(...c.ms), n: c.ms.length, times, by, ranks: [...c.ranks].sort((x, y) => x - y).join(", "),
            color: c.machines > 1 ? "var(--s2)" : "var(--s1)", text: ms(mid) + (times ? "  " + times : ""),
            tip: [{ label: "median per decode step", value: ms(mid) }, { label: "lowest to highest", value: c.ms.length > 1 ? `${ms(Math.min(...c.ms))} to ${ms(Math.max(...c.ms))}` : "one run" },
              { label: "runs", value: c.ms.length }, { label: "ranks", value: [...c.ranks].sort((x, y) => x - y).join(", ") },
              times ? { label: "against one rank", value: times } : null, { label: "sent per decode step", value: by ? bytes(by) : "nothing" }].filter(Boolean) });
        });
      }
      return { model, ref, rows, n: rows.reduce((t, r) => t + r.n, 0), split: rows.some(r => r.split !== "One rank") };
    }).filter(b => b.split).sort((x, y) => y.n - x.n);
    const MACHINES = [{ label: "One machine", color: "var(--s1)", shape: "dot" }, { label: "More than one machine", color: "var(--s2)", shape: "dot" }];
    const benchCards = benches.map(b => chartCard({ title: shortModel(b.model),
      note: b.ref ? `One rank on one machine takes ${ms(b.ref)} per decode step. The factor on each row is against it.` : "No run of this model on one rank, so there is no factor.",
      legend: MACHINES.filter((_, k) => b.rows.some(r => (r.machines > 1) === (k === 1))),
      draw: w => dotRange(w, b.rows, { fmt: ms, tick: v => v < 1000 ? `${v} ms` : `${v / 1000} s`, labelW: 150, valW: 112, rule: b.ref ? { value: b.ref, label: "one rank" } : null }),
      table: { cols: [{ label: "Split", get: r => r.split }, { label: "Machines", num: true, get: r => r.machines }, { label: "Ranks", num: true, get: r => r.ranks }, { label: "Runs", num: true, get: r => r.n },
        { label: "Median per step", num: true, get: r => ms(r.mid) }, { label: "Lowest", num: true, get: r => ms(r.lo) }, { label: "Highest", num: true, get: r => ms(r.hi) },
        { label: "Against one rank", num: true, get: r => r.times || "" }, { label: "Sent per step", num: true, get: r => r.by ? bytes(r.by) : "0 B" }], rows: b.rows } }));

    const perHost = {};
    for (const r of rs) for (const hname of r.hosts) { const a = perHost[hname] || (perHost[hname] = { n: 0, ok: 0 }); a.n++; if (r.outcome === "completed") a.ok++; }
    const hostRows = Object.entries(perHost).map(([label, a]) => ({ label, value: a.n, text: `${a.n} runs`, tip: [{ label: "runs", value: a.n }, { label: "completed", value: a.ok }] })).sort((a, b) => b.value - a.value);

    put(body, tiles,
      h("div", { class: "grid2" },
        chartCard({ title: step === 7 ? "Runs per week" : "Runs per day", note: "Recorded runs of our engine, by outcome.", legend: outSeries,
          empty: rs.length ? null : "No runs in this range.", draw: w => stackedColumns(w, cols, outSeries),
          table: { cols: [{ label: step === 7 ? "Week of" : "Day", get: c => c.title }, { label: "Completed", num: true, get: c => c.values[0] }, { label: "Not completed", num: true, get: c => c.values[1] }], rows: cols.filter(c => c.values[0] + c.values[1]) } }),
        chartCard({ title: "Runs per machine", note: "Runs in which the machine held at least one rank.",
          empty: hostRows.length ? null : "No runs in this range.", draw: w => hBars(w, hostRows, { labelW: 70 }),
          table: { cols: [{ label: "Machine", get: r => r.label }, { label: "Runs", num: true, get: r => r.value }, { label: "Completed", num: true, get: r => r.tip[1].value }], rows: hostRows } })),
      chartCard({ title: "Where a decode step goes, by machine", legend: PARTS,
        note: "Mean share of the step time of the ranks on each machine, over completed runs recorded with a timeline. Wait for input is mostly the time the other stages compute.",
        empty: shareRows.length ? null : "No completed run with a timeline in this range. Start a run with the timeline option on.",
        draw: w => stackedRows(w, shareRows, PARTS, { share: true, fmt: v => Math.round(v * 100) + "%", labelW: 90 }),
        table: { cols: [{ label: "Machine", get: r => r.label }, { label: "Runs", num: true, get: r => r.sub }, ...PARTS.map((p, i) => ({ label: p.label, num: true, get: r => Math.round(r.parts[i] * 100) + "%" }))], rows: shareRows } }),
      h("div", null, h("div", { class: "section-title", style: { marginTop: "12px" } }, h("h2", null, "One machine against many, by split")),
        h("p", { class: "sub small" }, "Time per decode step. Each panel holds one model, so a split is compared only with the same model on one rank. The dot is the median over completed runs and the line is the range. Log scale. Several ranks on one machine talk over loopback.")),
      benchCards.length ? h("div", { class: "grid-bench" }, benchCards) : h("section", { class: "card" }, h("div", { class: "empty" }, "No completed PP, TP or hybrid run for this filter.")),
      h("section", { class: "card" }, h("header", null, h("div", null, h("h2", null, "Latest runs")), h("a", { class: "btn", href: "#/runs" }, "All runs")),
        rs.length ? runRows(rs.slice(0, 8)) : h("div", { class: "empty" }, "No runs in this range.")));
  }
  draw();
}

// ---- workers ---------------------------------------------------------------------------------------------------------------------
let workerHours = 24;
async function pageWorkers(main) {
  await loadRuns();
  const body = h("div");
  let tk = null, tkPush = null;
  try { const d = await api.get("/api/tracker"); tk = d.tracker; tkPush = d.push; } catch (e) { tk = null; }
  const probe = h("button", { onclick: async () => { probe.disabled = true; try { await api.post("/api/peers/probe"); } finally { probe.disabled = false; } draw(); } }, "Probe now");
  main.append(head("Workers", tk ? "Every machine in peers.yaml and every host the tracker knows, in one list. A machine over ssh is reachable when its ssh port answers; a host behind an agent when the tracker says its agent is online. No login is made."
    : "Every machine in peers.yaml on this operator. Reachable means its ssh port answers; no login is made. The history starts when this page first ran.",
    seg([[24, "24 hours"], [168, "7 days"]], workerHours, v => { workerHours = v; draw(); }), probe), body);

  let reg = { exists: false, hosts: {}, enroll: {} };
  const enrollBox = h("div");
  async function enroll(body) {
    try { await api.post("/api/registry/enroll", body); } catch (e) { alert(e.message); }
    draw();
  }
  function enrollStatus() {
    const e = reg.enroll || {};
    if (e.running) return h("div", { class: "callout" },
      h("div", { class: "row" }, h("span", { class: "pill live" }, e.what.bench ? "Benchmarking" : e.what.links ? "Probing links" : "Joining"), h("span", null, `${e.what.text}, started ${ago(e.since)} (${e.what.why}). No run or plan starts until it ends.`),
        h("button", { onclick: () => enroll({ stop: true }) }, "Stop")),
      e.log.length ? h("pre", { class: "small" }, e.log.join("\n")) : null);
    if (e.last) return h("div", { class: "muted small" }, `Last job: ${e.last.text}, ${dur(e.last.s)}, ${e.last.rc === 0 ? "done" : "ended with code " + e.last.rc}, ${ago(e.last.ended)}.`);
    return null;
  }
  function records(p, up) {
    const r = reg.hosts[p.name];
    if (!reg.exists) return h("div", { class: "small muted", style: { marginTop: "10px" } }, "No registry on this machine yet. The first join creates it.");
    if (!r) return null;
    const b = r.badge, links = r.links || [];
    const closed = p.agent && tk && tk.read_only;
    const off = !up || (reg.enroll || {}).running || closed;
    const how = p.agent ? " The order goes to its agent through the tracker." : "";
    const no = closed ? "This page gives the tracker no order: " + tk.why_read_only : p.agent ? "Its agent is not online" : "The machine does not answer";
    const btn = h("button", { disabled: off, title: up && !closed ? "Join this machine again: its inventory, the memory that is free, its links. A few seconds, no benchmark." + how : no,
      onclick: () => enroll({ peer: p.name }) }, "Join now");
    const benchBtn = h("button", { disabled: off, title: up && !closed ? "Run the fixed test on this machine: the device summary and every profile of the catalog it lacks. Minutes on a GPU, far longer on a slow CPU." + how : no,
      onclick: () => enroll({ peer: p.name, bench: true }) }, "Benchmark");
    const mem = r.memory && r.memory.available_bytes != null && r.memory.total_bytes ? `Memory at join: ${(r.memory.available_bytes / 1e9).toFixed(1)} of ${(r.memory.total_bytes / 1e9).toFixed(1)} GB free, ${ageOf(r.memory.age_s)}.` : "Memory at join: not read.";
    return h("div", { style: { marginTop: "10px" } },
      h("div", { class: "row" }, h("span", { class: "pill " + b.cls }, b.text), h("span", { class: "small muted" }, b.why), btn, benchBtn),
      h("div", { class: "small muted" }, mem),
      h("details", null, h("summary", { class: "small" }, `Registry: ${r.profiles.length} profile${r.profiles.length === 1 ? "" : "s"}, ${r.owed || 0} owed, ${links.length} link${links.length === 1 ? "" : "s"}`),
        r.profiles.length ? dataTable([{ label: "Profile", get: x => x.key.replace("|default", "") }, { label: "State", get: x => x.state + (x.stale.length ? ": " + x.stale.join("; ") : "") },
          { label: "Age", get: x => ageOf(x.age_s) }, { label: "From", get: x => x.source }], r.profiles) : null,
        h("div", { class: "small muted" }, "Device summary: " + (r.state === "cold" ? "none, the host was not benchmarked" : r.device_summary ? `${r.device_summary.state}, ${ageOf(r.device_summary.age_s)}` + ((r.device_summary.stale || []).length ? ` (${r.device_summary.stale.join("; ")})` : "") : "missing")),
        links.length ? dataTable([{ label: "Link", get: x => "to " + x.key.replace("|", " on ") }, { label: "State", get: x => x.state }, { label: "Age", get: x => ageOf(x.age_s) },
          { label: "Round trip", get: x => x.rtt_ms == null ? NA : ms(x.rtt_ms) }, { label: "MB/s", get: x => x.mb_per_s == null ? NA : x.mb_per_s.toFixed(1) }], links) : h("div", { class: "small muted" }, "No link measured."),
        (r.skipped || []).map(x => h("div", { class: "small muted" }, `Skipped ${x.shape_key} (${x.mode}): ${x.why}`))));
  }
  function card(p) {
    const f = (p.join && p.join.facts) || {}, st = p.status, up = reachable(p), t = p.tracker, inv = (t && t.inventory) || {};
    const pill = p.operator ? "This machine" : p.agent ? (t && !t.on_tracker ? "Not on the tracker" : up ? "Agent online" : "Agent gone") : up ? "Reachable" : st ? "Not reachable" : "Not probed yet";
    const sign = t && t.on_tracker ? `agent ${t.state}` + (t.silent_s != null ? `, last sign ${Math.round(t.silent_s)} s ago` : ", no sign since the tracker started") : p.operator ? "it gives the orders; it runs no agent of its own" : "no agent of this name on the tracker";
    const home = t && t.home ? t.home.label + (t.home.with.length ? `, with ${t.home.with.join(", ")}` : t.home.known ? ", no other host of the list" : "") : NA;
    const memNow = t && t.memory ? `${(t.memory.available_bytes / 1e9).toFixed(1)} of ${(t.memory.total_bytes / 1e9).toFixed(1)} GB free, ${ageOf(t.memory.age_s)}` : "not read";
    const fails = p.join ? p.join.checks.filter(c => c.status === "FAIL") : [];
    const result = h("div");
    const check = h("button", { onclick: async () => {
      check.disabled = true; put(result, h("div", { class: "muted small" }, p.agent ? "Reading the hashes its agent announced." : "Logging in and loading torch. This takes a few seconds."));
      try {
        const r = await api.post("/api/peers/check", { peer: p.name });
        put(result, h("div", { class: "callout" + (r.ok && r.engine_matches && (!r.agent || r.all_match) ? "" : " bad") }, r.ok && r.agent
          ? [h("div", null, `The code its agent announced, against this machine: ${r.code.text}. No login was made.`),
            h("div", null, r.all_match ? "Engine, networking and compute files are equal. A run accepts it." : "A run refuses a host whose engine or networking files differ. Pull the repository there; its agent then joins again.")]
          : r.ok
          ? [h("div", null, `torch ${r.torch} on ${r.device}, answered in ${dur(r.seconds)}.`),
            h("div", null, r.engine_matches ? "Engine files match this machine. Preflight will accept it." : "Engine files differ from this machine. Preflight will refuse the run. Pull the repository there.")]
          : "The check failed: " + r.error));
      } catch (e) { put(result, h("div", { class: "callout bad" }, e.message)); }
      check.disabled = false;
    } }, p.agent ? "Check code" : "Check engine");
    return h("section", { class: "card peer" },
      h("h3", null, p.name, h("span", { class: "pill " + (up ? "good" : st ? "bad" : "") }, pill),
        p.operator ? h("span", { class: "chip" }, "operator") : null, t && !p.operator ? h("span", { class: "chip" }, t.reach) : null,
        h("span", { class: "chip" }, p.backend === "metal" ? "Metal" : p.backend === "cuda" ? "CUDA" : (p.backend || "unknown"))),
      h("dl", { class: "kv" },
        h("dt", null, "Host"), h("dd", null, p.host || NA, f.os ? ` · ${f.os}${f.wsl === "1" ? " (WSL2)" : ""}` : inv.os ? ` · ${inv.os}${inv.wsl ? " (WSL2)" : ""}` : ""),
        h("dt", null, "GPU"), h("dd", null, f.gpu ? f.gpu.split(",").slice(0, 2).join(",") : inv.gpu ? String(inv.gpu) : inv.chip ? String(inv.chip) : p.backend === "metal" ? "Apple GPU (Metal)" : NA),
        h("dt", null, "Memory"), h("dd", null, p.mem_gb ? `${p.mem_gb} GB` : NA),
        h("dt", null, "Address"), h("dd", { class: "mono" }, p.bind || NA, f.link_type ? h("span", { class: "muted" }, "  " + f.link_type) : null),
        h("dt", null, "Software"), h("dd", null, f.torch ? `torch ${f.torch.split(" ")[0]}` : inv.torch ? `torch ${String(inv.torch).split(" ")[0]}` : "torch unknown", f.sha ? `, repository ${f.sha}` : ""),
        h("dt", null, "Last seen"), h("dd", null, p.operator ? "always, it runs this page" : up ? (st.ms != null ? `now, ${st.ms.toFixed(0)} ms to connect` : "now, " + st.detail) : ago(p.seen && p.seen.last_ok), !up && st ? h("div", { class: "muted small" }, st.detail) : null),
        t ? [h("dt", null, "On the tracker"), h("dd", null, sign),
          h("dt", null, "Home"), h("dd", null, home),
          h("dt", null, "Code"), h("dd", null, t.code ? (p.operator ? "the operator's own" : `against this machine: ${t.code.text}`) : "not announced"),
          h("dt", null, "Power"), h("dd", null, t.power || "not read"),
          h("dt", null, "Free memory"), h("dd", null, memNow)] : null,
        h("dt", null, "Runs"), h("dd", null, p.runs.count ? [`${p.runs.count} (${p.runs.completed} completed), last `, h("a", { href: "#/runs/" + p.runs.last_id }, when(Date.parse(p.runs.last) / 1000))] : "none yet")),
      p.operator ? null : [strip(p.strip, { hours: workerHours }),
        h("div", { class: "small muted" }, p.probes ? `Reachable in ${Math.round(p.uptime * 100)}% of ${p.probes} probes` : "No probe in this window")],
      p.join ? h("details", { style: { marginTop: "10px" } },
        h("summary", null, `Join report of ${p.join.date ? p.join.date.slice(0, 10) : "unknown date"}: ${fails.length ? fails.length + " check" + (fails.length > 1 ? "s" : "") + " failed" : "all checks passed or were skipped"}`),
        dataTable([{ label: "Check", get: c => c.name }, { label: "Result", get: c => c.status }, { label: "Message", get: c => c.message }], p.join.checks))
        : p.agent ? h("div", { class: "small muted", style: { marginTop: "10px" } }, "It joined through its agent, so this machine holds no join report of it.")
        : h("div", { class: "small muted", style: { marginTop: "10px" } }, "No join report from this machine. ", h("a", { href: "#/connect" }, "Run the join tool on it.")),
      records(p, up),
      h("div", { class: "row", style: { marginTop: "12px" } }, check), result);
  }
  async function draw() {
    const d = await loadPeers(workerHours);
    try { reg = await api.get("/api/registry"); } catch (e) { reg = { exists: false, hosts: {}, enroll: {} }; }
    const up = d.peers.filter(reachable), down = d.peers.filter(p => !reachable(p));
    navCounts();
    tk = d.tracker || tk;
    const pairCols = [{ label: "Pair", get: x => `${x.a} and ${x.b}` }, { label: "Path a run takes now", get: x => x.path === "mixed" ? `there: ${PATH_NAME[x.paths[0]] || x.paths[0]}; back: ${PATH_NAME[x.paths[1]] || x.paths[1]}` : x.path ? (PATH_NAME[x.path] || x.path) : "none measured that still holds" },
      { label: "Round trip", num: true, get: x => x.rtt_ms == null ? NA : ms(x.rtt_ms) }, { label: "MB/s there", num: true, get: x => x.out_mb_per_s == null ? NA : x.out_mb_per_s.toFixed(1) },
      { label: "MB/s back", num: true, get: x => x.back_mb_per_s == null ? NA : x.back_mb_per_s.toFixed(1) }, { label: "Measured", get: x => (x.path === "mixed" ? `there ${ageOf(x.ages[0]).replace(" old", " ago")}, back ${ageOf(x.ages[1]).replace(" old", " ago")}` : ageOf(x.age_s).replace(" old", " ago")) + (x.stale.length ? ` (stale: ${x.stale.join("; ")})` : "") },
      { label: "Paths measured", get: x => x.measured.map(k => PATH_NAME[k] || k).join("; ") + (x.failed.length ? `. Failed: ${x.failed.map(k => PATH_NAME[k] || k).join("; ")}` : "") },
      { label: "Homes", get: x => x.one_home ? "one home" : "two homes, or not known" }];
    put(body, trackerNote(tk, tkPush), enrollStatus(),
      reg.source ? h("div", { class: "muted small", style: { marginBottom: "10px" } }, `Registry: ${reg.source}, read through a copy on this machine, ${reg.pulled || "not pulled yet"}.` + (reg.error ? ` The last pull failed: ${reg.error}.` : "")) : null,
      h("div", { class: "tiles" },
        tile("Reachable now", String(up.length), `of ${d.peers.length} machines`),
        tile("Memory reachable", up.reduce((a, p) => a + (Number(p.mem_gb) || 0), 0).toFixed(0), tk ? "peers.yaml, and what an agent announced" : "sum of the memory in peers.yaml", "GB"),
        tile("Probe", d.probing ? `every ${Math.round(d.interval_s)} s` : "off", d.probing ? (tk ? "ssh port, or the agent's state on the tracker" : "TCP connect to the ssh port") : "started with --probe-interval 0")),
      h("div", { class: "section-title" }, h("h2", null, "Available"), h("span", null, `${up.length} machine${up.length === 1 ? "" : "s"}`)),
      up.length ? h("div", { class: "peer-grid" }, up.map(card)) : h("div", { class: "empty" }, "No machine answers."),
      h("div", { class: "section-title" }, h("h2", null, "Not available"), h("span", null, down.length ? "known machines that do not answer now" : "every known machine answers")),
      down.length ? h("div", { class: "peer-grid" }, down.map(card)) : null,
      tk ? h("section", { class: "card stack", style: { marginTop: "22px" } }, h("h2", null, "Links between the hosts"),
        h("p", { class: "sub small" }, "From the last link measurement of each pair in the tracker's registry. A join measures them; a plan measures a stale one again."),
        (d.pairs || []).length ? h("div", { class: "scroll" }, dataTable(pairCols, d.pairs)) : h("div", { class: "empty" }, "No link of these hosts was measured yet.")) : null,
      h("div", { class: "row", style: { marginTop: "22px" } }, h("a", { class: "btn", href: "#/connect" }, "Connect another device")));
  }
  await draw();
  timers.push(setInterval(draw, tk ? 15000 : 60000));
  timers.push(setInterval(() => { if ((reg.enroll || {}).running) draw(); }, 10000));
}

// ---- connect a device ------------------------------------------------------------------------------------------------------------
async function pageConnect(main) {
  const d = await api.get("/api/join?invite=1");
  const inv = d.invite || {};
  let os = "unix", chosen = null, previewed = null;
  const listenBox = h("div"), inboxBox = h("div"), reportBox = h("div"), applyBox = h("div"), cmdBox = h("div", { class: "stack" });
  const s1 = h("div", { class: "step" }), s3 = h("div", { class: "step" }), s4 = h("div", { class: "step" });
  const tk = d.tracker, agentBox = h("div"), before = new Set(((tk && tk.hosts) || []).map(x => x.host));
  function paintAgents(t) {
    const rows = (t && t.hosts) || [];
    put(agentBox, rows.length ? dataTable([{ label: "Host", get: x => x.host + (before.has(x.host) ? "" : "  (new)") }, { label: "Agent", get: x => x.state },
      { label: "Last sign", get: x => x.silent_s == null ? "none since the tracker started" : `${Math.round(x.silent_s)} s ago` }, { label: "Machine", get: x => x.machine || NA }], rows)
      : h("div", { class: "empty" }, t && !t.ok ? "The tracker does not answer." : "No host has announced to the tracker yet. This list refreshes by itself."));
  }

  function paintCmd() {
    const cmd = inv[os];
    put(cmdBox, seg([["unix", "macOS or Linux"], ["windows", "Windows with WSL2"]], os, v => { os = v; paintCmd(); }),
      cmd ? h("div", { class: "stack", style: { gap: "8px" } }, h("pre", { class: "cmd" }, cmd), h("div", { class: "row" }, copyBtn(cmd),
        h("span", { class: "muted small" }, os === "unix" ? "Paste it in a terminal on the new machine. It asks for the password when a fix needs sudo." : "Paste it in PowerShell on the new machine. It asks twice: the administrator prompt, then the sudo password inside WSL.")))
        : h("div", { class: "callout bad" }, "The join tool gave no command: " + (inv.text || "no output")));
  }
  function paintListener(l) {
    s1.classList.toggle("done", l.running);
    put(listenBox, h("div", { class: "row" },
      h("span", { class: "pill " + (l.running ? "live" : "") }, l.running ? `Receiver is listening on ${inv.address || "the LAN address"}:${inv.port || 50079}` : "Receiver is off"),
      h("button", { class: l.running ? "" : "primary", onclick: async () => paintListener(await api.post("/api/join/listen", { on: !l.running })) }, l.running ? "Stop receiver" : "Start receiver")),
      !l.running && l.rc ? h("pre", null, l.log.join("\n")) : null);
  }
  function paintInbox(list) {
    put(inboxBox, list.length ? h("div", { class: "scroll" }, h("table", null,
      h("thead", null, h("tr", null, ["Received", "Host", "Address", "Device", "Failed checks", "Peer", ""].map(c => h("th", null, c)))),
      h("tbody", null, list.slice(0, 8).map(r => {
        const fails = r.checks.filter(c => c.status === "FAIL").length;
        return h("tr", null, h("td", null, ago(r.mtime)), h("td", null, r.facts.host || NA), h("td", { class: "mono" }, r.facts.ip || NA), h("td", null, r.facts.device || NA),
          h("td", null, fails ? h("span", { class: "pill bad" }, String(fails)) : h("span", { class: "pill good" }, "none")), h("td", null, r.peer || h("span", { class: "muted" }, "new")),
          h("td", null, h("button", { "aria-pressed": String(!!chosen && chosen.file === r.file), onclick: () => { chosen = r; previewed = null; paintInbox(list); paintReport(); } }, chosen && chosen.file === r.file ? "Selected" : "Select")));
      })))) : h("div", { class: "empty" }, "No report yet. This list refreshes by itself."));
  }
  function paintReport() {
    s3.classList.toggle("done", !!chosen);
    if (!chosen) { put(reportBox, ); put(applyBox, h("div", { class: "muted" }, "Select a report first.")); return; }
    const f = chosen.facts, bad = chosen.checks.filter(c => c.status !== "PASS");
    put(reportBox, h("div", { class: "callout" }, `${f.host || "unknown host"}, ${f.os || "unknown OS"}${f.wsl === "1" ? " (WSL2)" : ""}, ${f.ip || "no address"} over ${f.link_type || "an unknown link"}, ${f.gpu ? f.gpu.split(",")[0] : f.device || "no device"}, torch ${f.torch || "not found"}.`),
      bad.length ? dataTable([{ label: "Check", get: c => c.name }, { label: "Result", get: c => c.status }, { label: "Message", get: c => c.message }], bad) : h("div", { class: "muted small" }, "Every check passed."));
    const name = h("input", { value: chosen.suggest, size: 14, "aria-label": "Peer name" }), out = h("div");
    const force = h("input", { type: "checkbox" });
    const run = async (dry) => {
      put(out, h("div", { class: "muted small" }, dry ? "Asking the join tool for the changes." : "Applying. The tool then tests ssh to the machine."));
      try {
        const r = await api.post("/api/join/apply", { report: chosen.file, peer: name.value.trim(), dry_run: dry, force: force.checked });
        previewed = dry && r.ok ? name.value.trim() : null;
        put(out, h("div", { class: "callout" + (r.ok ? "" : " bad") }, r.ok ? (dry ? "Preview only. Nothing was written." : "Applied. Backups are in ~/.nocturne/join/backups.") : `The join tool ended with code ${r.rc}.`), h("pre", null, r.output || "no output"));
        s4.classList.toggle("done", !dry && r.ok);
        applyBtn.disabled = !previewed;
        if (!dry && r.ok) {
          const prog = h("div", { class: "callout" });
          out.append(h("div", { class: "row" }, h("a", { class: "btn", href: "#/workers" }, "See it under Workers")), prog);
          const e = r.enroll || {};
          if (e.error) put(prog, "Not enrolled: " + e.error + " Enroll it on the Workers page.");
          else {
            const tick = async () => {
              let st; try { st = (await api.get("/api/registry")).enroll; } catch (x) { return; }
              put(prog, h("div", null, st.running ? `Joining ${st.what.text}: inventory, free memory, links. A few seconds, no benchmark.` : `Join ${st.last && st.last.rc === 0 ? "done" : "ended"}${st.last ? " in " + dur(st.last.s) : ""}. No benchmark ran; the Workers page has a Benchmark button.`),
                st.log.length ? h("pre", { class: "small" }, st.log.join("\n")) : null);
              if (!st.running) clearInterval(iv);
            };
            const iv = setInterval(tick, 5000); timers.push(iv); tick();
          }
          await api.post("/api/peers/probe"); navCounts(true);
        }
      } catch (e) { put(out, h("div", { class: "callout bad" }, e.message)); }
    };
    const applyBtn = h("button", { class: "primary", disabled: true, onclick: () => { if (confirm(`Write peer "${previewed}" to ~/.ssh/config and peers.yaml?`)) run(false); } }, "Apply");
    name.addEventListener("input", () => { applyBtn.disabled = true; previewed = null; });
    put(applyBox, h("div", { class: "row" }, h("label", { class: "field" }, "Peer name", name), h("button", { onclick: () => run(true), style: { alignSelf: "flex-end" } }, "Preview changes"),
      h("span", { style: { alignSelf: "flex-end" } }, applyBtn)),
      h("label", { class: "check small" }, force, h("span", null, "Apply even if the network or ssh check failed", h("small", null, "The join tool refuses such a report otherwise."))), out);
  }

  s1.append(h("div", null, h("h2", null, "Start the receiver on this machine"), h("p", { class: "sub" }, "The new machine sends its report here when it is done."), listenBox));
  const s2 = h("div", { class: "step" }, h("div", null, h("h2", null, "Run one command on the new machine"),
    h("p", { class: "sub" }, "It checks the machine, fixes what is safe to fix, installs torch and the repository, and writes one report. Both machines must be on the same network, with no VPN."), cmdBox,
    h("p", { class: "muted small" }, "On a machine that is already set up, drop --install (or -Install). A machine that cannot reach this one writes the report to a file: copy it into ~/.nocturne/join on this machine.")));
  s3.append(h("div", null, h("h2", null, "Pick the report"), inboxBox, reportBox));
  s4.append(h("div", null, h("h2", null, "Add the machine to the peer list"), h("p", { class: "sub" }, "This edits ~/.ssh/config and ~/.nocturne/peers.yaml through the join tool. Preview first."), applyBox));
  main.append(head("Connect a device", tk ? "Through the tracker: one line on the new machine, at any home. On this LAN over ssh: the four steps below." : "Four steps. The join tool does the work; this page calls it and shows what it says."));
  if (tk) {
    main.append(trackerNote(tk), h("section", { class: "card stack", style: { marginBottom: "18px" } }, h("h2", null, "Join through the tracker"),
      h("p", { class: "sub" }, "Paste this line in a terminal on the new machine (macOS, Linux, or WSL2 on Windows). It starts an agent that dials out to the tracker. The machine appears in the list below, and under Workers, by itself. docs/GUEST_JOIN.md says what the line does."),
      h("pre", { class: "cmd" }, tk.line), h("div", { class: "row" }, copyBtn(tk.line), h("span", { class: "muted small" }, `The address in the line is ${tk.address}. The tracker has no sign in. Security is deferred by ADR-009, not forgotten.`)),
      h("details", null, h("summary", { class: "small" }, "The line that leaves"), h("pre", { class: "cmd" }, tk.leave), h("div", { class: "row" }, copyBtn(tk.leave))),
      h("h3", { class: "small" }, "Hosts of the tracker now"), agentBox),
      h("div", { class: "section-title" }, h("h2", null, "A machine on this LAN, over ssh"), h("span", null, "four steps")));
    paintAgents(tk);
  }
  main.append(
    h("div", { class: "callout", style: { marginBottom: "18px" } }, "Run this only on a network you trust. The join script opens ssh and ports 50070 to 50079 to the local network and authorizes this machine's key. The receiver has no authentication. Security is deferred by ADR-009, not forgotten."),
    h("div", { class: "steps" }, s1, s2, s3, s4));
  paintCmd(); paintListener(d.listener); paintInbox(d.inbox); paintReport();
  timers.push(setInterval(async () => {
    const n = await api.get("/api/join");
    if (tk) paintAgents(n.tracker);
    if (!document.activeElement || document.activeElement.tagName !== "BUTTON") paintListener(n.listener);
    if (JSON.stringify(n.inbox.map(r => r.file)) !== JSON.stringify(d.inbox.map(r => r.file))) { d.inbox = n.inbox; paintInbox(n.inbox); }
  }, 3000));
}

// ---- new run ---------------------------------------------------------------------------------------------------------------------
const form = { source: "model", model: null, ctx: 4096, split: "auto", k: 1, extra: false, machines: null, placement: null, mode: "custom", prompts: [""], max_tokens: 128,
  subset: 8, tokens: 32, long: 1, fixed: 256, timeline: true, ship_weights: true };
const SPLIT_NAME = { single: "One rank", PP: "PP", hybrid: "Hybrid", TP: "TP" };
const FORM_NAME = { single: "One rank", PP: "Pipeline", interleaved: "Interleaved pipeline", hybrid: "Hybrid", TP: "Tensor parallel" };
const fx = (v, nd = 1) => v == null ? "" : v.toFixed(nd);
async function pageRun(main) {
  const [pl, pd, md] = await Promise.all([api.get("/api/placements"), loadPeers(), api.get("/api/models")]);
  const placements = pl.placements;
  if (!placements.find(p => p.file === form.placement)) form.placement = placements.length ? placements[0].file : null;
  if (!md.models.find(m => m.path === form.model)) form.model = md.models.length ? md.models[0].path : null;
  form.machines = form.machines || {};
  for (const m of md.machines) if (!form.machines[m.name]) form.machines[m.name] = { on: m.operator || m.reachable, budget: m.budget_gb };
  const current = () => placements.find(p => p.file === form.placement);
  const diagram = h("div", { class: "stack" }), estBox = h("div", { class: "estimate" }), promptBox = h("div", { class: "stack" }), msg = h("div"), editBox = h("div", { class: "stack" });
  const sourceBox = h("div", { class: "stack" }), decisionBox = h("section", { class: "card stack" });
  const launchBtn = h("button", { class: "primary", onclick: launch }, "Start run");
  let estTimer = null, decideTimer = null, decideSeq = 0, decision = null, decideErr = null, deciding = false, started = null;
  const v2 = md.planner !== "v1";           // v2: the partition planner (docs/PLANNER.md), asked on a button. v1: placement/auto.py, asked on every change
  const chosen = () => !decision || decision.chosen == null ? null : v2 ? decision.rows[decision.chosen] : decision.candidates[decision.chosen];
  const ready = () => form.source === "file" ? !!current() : !!chosen();
  const gate = () => { launchBtn.disabled = lastActive.length > 0 || deciding || !ready(); };

  const num = (key, label, min, max) => h("label", { class: "field" }, label, h("input", { type: "number", min, max, value: form[key], style: { width: "92px" }, oninput: ev => { form[key] = Number(ev.target.value); estimateSoon(); } }));
  function paintPrompts() {
    put(promptBox, seg([["custom", "My prompts"], ["eval", "Evaluation set"]], form.mode, v => { form.mode = v; paintPrompts(); estimateSoon(); }),
      form.mode === "custom" ? [
        form.prompts.map((t, i) => h("div", { class: "row", style: { alignItems: "flex-start", flexWrap: "nowrap" } },
          h("textarea", { rows: 3, placeholder: "Write a prompt. It is sent as one user message.", value: t, "aria-label": "Prompt " + (i + 1), oninput: ev => { form.prompts[i] = ev.target.value; estimateSoon(); } }),
          form.prompts.length > 1 ? h("button", { class: "ghost", "aria-label": "Remove prompt " + (i + 1), onclick: () => { form.prompts.splice(i, 1); paintPrompts(); estimateSoon(); } }, "Remove") : null)),
        h("div", { class: "row" }, h("button", { onclick: () => { form.prompts.push(""); paintPrompts(); } }, "Add a prompt"), num("max_tokens", "Tokens per prompt, at most", 1, 4096)),
        h("p", { class: "muted small" }, "Greedy decoding. A prompt stops at the end-of-text token or at the limit. These runs are not compared with a reference.")]
        : [h("div", { class: "row" }, num("subset", "Short prompts", 0, 64), num("tokens", "Tokens each, at most", 1, 4096), num("long", "Long prompts", 0, 10), num("fixed", "Tokens each, fixed", 1, 4096)),
          h("p", { class: "muted small" }, "The graded set of the bench (arithmetic and extraction) and the long open prompts. The run is compared with the latest reference of the same model, when one exists in the dashboard session.")]);
  }

  // ---- source: a model and machines (the engine places it), or a placement file
  function decideSoon() {
    if (v2) { decideSeq++; decision = null; decideErr = null; deciding = false; gate(); paintDecision(); paintEstimate(); return; }
    clearTimeout(decideTimer); deciding = true; gate(); paintDecision(); decideTimer = setTimeout(decide, 450);
  }
  async function plan() {
    if (!form.model) return;
    const seq = ++decideSeq;
    deciding = true; decision = null; decideErr = null; gate(); paintDecision(); paintEstimate();
    try {
      const d = await api.post("/api/placements/plan", { model: form.model, max_seq_len: form.ctx, k: form.k, allow_extra_hosts: form.extra,
        machines: md.machines.filter(m => form.machines[m.name].on).map(m => ({ name: m.name, budget_gb: form.machines[m.name].budget })) });
      if (seq !== decideSeq) return;
      decision = d;
    } catch (e) { if (seq !== decideSeq) return; decideErr = e.message; }
    deciding = false; paintDecision(); paintEstimate(); gate();
  }
  function paintPlan() {
    decisionBox.style.opacity = "1";
    const btn = h("button", { type: "button", class: decision ? "" : "primary", disabled: deciding || !form.model, onclick: plan }, decision || decideErr ? "Plan again" : "Plan");
    if (deciding) { put(decisionBox, h("h2", null, "Placement"), h("div", { class: "empty" }, "The planner is at work. It probes the links between the machines. The first time on a machine it also times a layer there, about a minute.")); return; }
    if (decideErr) { put(decisionBox, h("h2", null, "Placement"), h("div", { class: "callout bad" }, decideErr), h("div", { class: "row" }, btn)); return; }
    if (!decision) {
      put(decisionBox, h("h2", null, "Placement"), h("p", { class: "sub small" }, form.model ? "The partition planner times a layer on each machine, probes the links, and compares the layouts that fit. Press Plan when the model, the machines and K are set."
        : "No model file found under ~/models."), h("div", { class: "row" }, btn));
      return;
    }
    const c = chosen(), s = decision.summary, prof = decision.profile || {};
    const why = s.reason.charAt(0).toUpperCase() + s.reason.slice(1) + ".";
    const mem = r => Object.entries(r.memory_gb || {}).map(([hn, [a, b]]) => `${hn} ${a.toFixed(1)} of ${b.toFixed(1)}`).join(", ");
    const cols = [{ label: "#", num: true, get: r => r.rank }, { label: "Form", get: r => FORM_NAME[r.form] || r.form }, { label: "Layout", get: r => r.layout + (r.chosen ? " (taken)" : "") },
      { label: "K", num: true, get: r => r.feasible ? r.k : "" }, { label: "ms per token, one request", num: true, get: r => fx(r.tau1_ms) },
      ...Array.from({ length: s.k_max }, (_, i) => ({ label: `R(${i + 1}), tokens/s`, num: true, get: r => fx((r.rate || {})[String(i + 1)], 2) })),
      { label: "Best K", num: true, get: r => r.recommended_k == null ? "" : r.recommended_k },
      { label: "Workload, tokens/s", num: true, get: r => r.workload ? fx(r.workload.tokens_per_s, 2) : "" },
      { label: "Bytes per token", num: true, get: r => r.bytes_per_token == null ? "" : int(r.bytes_per_token) },
      { label: "What limits it at K", get: r => r.bottleneck || "" }, { label: "Memory planned, GB", get: r => r.feasible ? mem(r) : "" },
      { label: "Note", get: r => r.note || (r.feasible ? "" : r.reason) }];
    const hostLine = Object.entries(prof.hosts || {}).map(([hn, p]) => `${hn} ${p.kinds && p.kinds.length ? fx(p.kinds[0].decode_ms, 2) : fx(p.decode_ms, 2)} ms per layer`
      + (p.cache ? (p.cache.used ? ", cached profile" : ", measured now") : "")).join("; ");
    const linkLine = Object.entries(prof.links || {}).map(([k, l]) => `${k} ${fx(l.rtt_ms)} ms`).join("; ");
    put(decisionBox,
      h("header", null, h("div", null, h("h2", null, c ? `${FORM_NAME[c.form] || c.form} on ${c.hosts.join(", ")}` : "No placement fits"),
        h("p", null, c ? "Chosen by the partition planner. The engine's memory check accepts it." : "No layout of the ticked machines holds this model.")),
        h("span", { class: "row" }, decision.badge ? h("span", { class: "pill " + decision.badge.cls, title: decision.badge.why }, decision.badge.text) : null,
          c ? h("span", { class: "pill good" }, "Fits") : h("span", { class: "pill bad" }, "Does not fit"))),
      h("div", { class: c ? "callout" : "callout bad" }, why),
      decision.badge && decision.badge.text.startsWith("estimated") ? h("div", { class: "callout" + (decision.badge.cls === "bad" ? " bad" : "") },
        `This plan is ${decision.badge.text}: ${decision.badge.why}. Plan again after the Workers page shows the profile.`) : null,
      decision.registry_note ? h("div", { class: "muted small" }, `Profiles and links of this plan: ${decision.registry_note}.`) : null,
      s.allow_extra_hosts ? h("div", { class: "callout" }, "More machines than needed were allowed (--allow-extra-hosts). This is for experiments. The run record says so.") : null,
      c ? [stagesView(c.stages, s.requester),
        h("div", { class: "tiles" },
          tile("Predicted rate", fx(c.workload ? c.workload.tokens_per_s : (c.rate || {})[String(c.k)], 1), c.workload ? `the standard workload at K = ${c.k}` : `steady state at K = ${c.k}`, "tokens/s"),
          tile("One request alone", fx(c.tau1_ms, 0), "per generated token", "ms"),
          tile("First token", c.ttft_ms == null ? NA : fx(c.ttft_ms, 0), c.workload ? "mean over the workload, with queueing" : "one request alone", "ms"),
          tile("Sent per token", c.bytes_per_token == null ? NA : bytes(c.bytes_per_token), c.bottleneck || "")),
        h("p", { class: "muted small" }, `K asked ${s.k_asked}, K used ${s.k}. The model predicts a rate of ${Object.entries(c.rate || {}).map(([k, v]) => `${fx(v, 1)} at K = ${k}`).join(", ")} tokens per second. Memory planned: ${mem(c)} GB.`)] : null,
      h("details", { open: !c }, h("summary", null, `What the planner compared (${decision.rows.length} layouts, ${s.feasible} fit)`),
        h("div", { class: "scroll wide" }, dataTable(cols, decision.rows)),
        h("p", { class: "muted small" }, "Rule: the smallest group of machines that holds the model, always with this machine. Inside that group, the layout with the highest predicted token rate at the K asked. "
          + "Larger groups are computed for the table and not chosen. The numbers are predictions of a cost model with measured limits (docs/PLANNER.md)."),
        hostLine ? h("p", { class: "muted small" }, `Compute profiles: ${hostLine}.` + (linkLine ? ` Round trips: ${linkLine}.` : "")) : null,
        (decision.source_lines || []).length ? h("p", { class: "muted small" }, "Where the numbers come from: " + decision.source_lines.join("; ") + ".") : null,
        (s.notes || []).map(n => h("p", { class: "muted small" }, n))),
      h("div", { class: "row" }, btn, h("span", { class: "muted small" }, "A change of the model, the machines, a budget or K needs a new plan.")));
  }
  async function decide() {
    if (!form.model) { deciding = false; return; }
    const seq = ++decideSeq;
    try {
      const d = await api.post("/api/placements/auto", { model: form.model, max_seq_len: form.ctx, split: form.split,
        machines: md.machines.filter(m => form.machines[m.name].on).map(m => ({ name: m.name, budget_gb: form.machines[m.name].budget })) });
      if (seq !== decideSeq) return;
      decision = d; decideErr = null;
    } catch (e) { if (seq !== decideSeq) return; decision = null; decideErr = e.message; }
    deciding = false; paintDecision(); paintEstimate(); gate();
  }
  function paintDecision() {
    if (v2) { paintPlan(); return; }
    decisionBox.style.opacity = deciding && (decision || decideErr) ? "0.55" : "1";
    if (!decision && !decideErr) { put(decisionBox, h("h2", null, "Placement"), h("div", { class: "empty" }, form.model ? "Asking the engine planner. This takes about three seconds." : "No model file found under ~/models.")); return; }
    if (decideErr) { put(decisionBox, h("h2", null, "Placement"), h("div", { class: "callout bad" }, decideErr)); return; }
    const c = chosen(), why = decision.reason.charAt(0).toUpperCase() + decision.reason.slice(1) + ".";
    const exp = k => !k.expected ? "not measured" : k.mode === "single" ? (k.expected.ms ? ms(k.expected.ms) : "the reference")
      : `${k.expected.factor.toFixed(1)}x one rank` + (k.expected.ms ? `, about ${ms(k.expected.ms)}` : "");
    put(decisionBox,
      h("header", null, h("div", null, h("h2", null, c ? `${SPLIT_NAME[c.mode]} on ${c.hosts.join(", ")}` : "No placement fits"),
        h("p", null, form.split === "auto" ? "Chosen by the engine. The planner accepts it." : c ? "The split you asked for. The planner accepts it." : "The split you asked for.")),
        c ? h("span", { class: "pill good" }, "Fits") : h("span", { class: "pill bad" }, "Does not fit")),
      h("div", { class: c ? "callout" : "callout bad" }, why),
      c ? [stagesView(c.stages, c.coordinator),
        h("div", { class: "scroll" }, dataTable([{ label: "Rank", get: r => r.name }, { label: "Machine", get: r => r.host }, { label: "Layers", get: r => `${r.layers[0]} to ${r.layers[1]}` },
          { label: "Heads", get: r => r.group_size > 1 ? `${r.heads[0]} to ${r.heads[1]}` : "all" }, { label: "Planned memory", num: true, get: r => bytes(r.planned_bytes) },
          { label: "Budget", num: true, get: r => bytes(r.budget_bytes) }, { label: "Used", num: true, get: r => Math.round(100 * r.planned_bytes / r.budget_bytes) + "%" }], c.ranks)),
        h("p", { class: "muted small" }, `Predicted by the planner: ${c.frames_per_step} frames and ${bytes(c.bytes_per_step)} sent per decode step.`)] : null,
      h("details", { open: !c }, h("summary", null, "What the engine compared"),
        h("div", { class: "scroll wide" }, dataTable([{ label: "Split", get: k => SPLIT_NAME[k.mode] + (c && k.mode === c.mode ? " (taken)" : "") }, { label: "Machines", get: k => k.hosts.join(", ") },
          { label: "Fits", get: k => k.feasible ? "yes" : "no: " + k.reason }, { label: "Expected per decode step", get: k => k.feasible ? exp(k) : "" },
          { label: "Evidence", get: k => k.feasible && k.expected && k.mode !== "single" ? k.expected.basis : "" }], decision.candidates)),
        h("p", { class: "muted small" }, "Rule: one rank when the model fits on this machine. Otherwise the fewest machines, and among the splits that fit, the lowest expected time per decode step. Expected times come from the recorded runs.")));
  }
  function paintSource() {
    const pick = seg([["model", "Choose a model"], ["file", "Use a placement file"]], form.source, v => { form.source = v; paintSource(); paintEstimate(); gate(); });
    if (form.source === "file") {
      const groups = {};
      for (const p of placements) (groups[p.session] || (groups[p.session] = [])).push(p);
      const picker = select(Object.entries(groups).map(([sname, list]) => h("optgroup", { label: sname }, list.map(p => h("option", { value: p.file }, `${p.name}  (${shortModel(p.model)}, ${p.mode}, ${p.hosts.join("+")})`)))),
        form.placement, v => { form.placement = v; paintPlacement(); estimateSoon(); gate(); }, { "aria-label": "Placement", style: { width: "100%" } });
      put(sourceBox, pick, h("section", { class: "card stack" }, h("h2", null, "Placement file"), h("p", { class: "sub small" }, "A placement written by hand: the model, the stages and which machine holds which layers."), picker, diagram,
        h("details", null, h("summary", null, "Edit as a new placement"), editBox)));
      paintPlacement();
      return;
    }
    const kinds = {};
    for (const m of md.models) (kinds[m.kind] || (kinds[m.kind] = [])).push(m);
    const modelPick = select(Object.entries(kinds).map(([kind, list]) => h("optgroup", { label: kind }, list.map(m => h("option", { value: m.path }, `${m.name}  (${bytes(m.bytes)})`)))),
      form.model, v => { form.model = v; decideSoon(); }, { "aria-label": "Model", style: { width: "100%" } });
    const rows = md.machines.map(m => {
      const st = form.machines[m.name];
      return h("div", { class: "mrow" },
        h("input", { type: "checkbox", checked: st.on, disabled: m.operator, "aria-label": "Use " + m.name, onchange: ev => { st.on = ev.target.checked; decideSoon(); } }),
        h("div", null, h("b", null, m.name), " ", h("span", { class: "chip" }, m.device), " ",
          m.operator ? h("span", { class: "muted small" }, "this machine: holds the model, coordinates") : h("span", { class: "pill " + (m.reachable ? "good" : "bad") }, m.agent ? (m.reachable ? "Agent online" : "Agent gone") : m.reachable ? "Reachable" : "Not reachable"),
          md.tracker && !m.operator ? [" ", h("span", { class: "chip" }, m.reach)] : null,
          h("div", { class: "muted small" }, m.budget_note)),
        h("label", { class: "field" }, "Budget, GB", h("input", { type: "number", min: 0.5, max: 512, step: 0.1, value: st.budget, style: { width: "84px" }, oninput: ev => { st.budget = Number(ev.target.value); if (st.budget >= 0.5) decideSoon(); } })));
    });
    put(sourceBox, pick,
      h("section", { class: "card stack" }, h("h2", null, "Model"), h("p", { class: "sub small" }, "Model files on this machine. This machine coordinates the run and ships each worker its slice."),
        modelPick,
        h("div", { class: "row" }, h("label", { class: "field" }, "Context length", select(md.contexts.map(c => [String(c), `${c} tokens`]), String(form.ctx), v => { form.ctx = Number(v); decideSoon(); })),
          h("span", { class: "muted small", style: { alignSelf: "flex-end" } }, "The longest prompt plus answer. A shorter context needs less memory."))),
      h("section", { class: "card stack" }, h("h2", null, "Machines"), h("p", { class: "sub small" }, "The engine may use the checked machines. The budget is what a rank may plan on that machine."),
        h("div", null, rows),
        v2 ? h("div", { class: "row" },
          h("label", { class: "field" }, "Requests in flight (K)", select(Array.from({ length: md.k_max || 4 }, (_, i) => [String(i + 1), String(i + 1)]), String(form.k), v => { form.k = Number(v); decideSoon(); })),
          h("label", { class: "check" }, h("input", { type: "checkbox", checked: form.extra, onchange: ev => { form.extra = ev.target.checked; decideSoon(); } }),
            h("span", null, "Allow more machines than needed", h("small", null, "Experiments only. Off: the smallest group that holds the model."))))
          : h("div", { class: "row" }, h("span", { class: "small muted" }, "Split"),
            seg([["auto", "Automatic"], ["single", "One rank"], ["PP", "PP"], ["hybrid", "Hybrid"], ["TP", "TP"]], form.split, v => { form.split = v; decideSoon(); }))),
      decisionBox);
    paintDecision();
    if (!v2 && !decision && !decideErr) decideSoon();
  }
  function paintPlacement() {
    const p = current();
    if (!p) { put(diagram, h("div", { class: "empty" }, "No placement file found under experiments/*/placements.")); return; }
    const down = p.hosts.filter(hn => { const peer = pd.peers.find(x => x.name === hn); return !peer || !reachable(peer); });
    put(diagram,
      h("div", { class: "row small" }, h("span", { class: "chip" }, shortModel(p.model)), h("span", { class: "chip" }, p.mode), h("span", { class: "muted" }, `coordinator ${p.coordinator}, it holds the model file`)),
      p.note ? h("p", { class: "muted small" }, p.note) : null, stagesView(p.stages, p.coordinator),
      down.length ? h("div", { class: "callout bad" }, `Not reachable now: ${down.join(", ")}. The run would fail in preflight.`) : null);
    put(editBox, h("label", { class: "field" }, "Name of the new placement", h("input", { value: p.name + "_edit", id: "pl-name", size: 28 })),
      h("textarea", { class: "code", rows: 16, id: "pl-yaml", value: p.yaml, spellcheck: false }),
      h("div", { class: "row" }, h("button", { onclick: async () => {
        try {
          const saved = await api.post("/api/placements/save", { name: document.getElementById("pl-name").value.trim(), yaml: document.getElementById("pl-yaml").value });
          placements.unshift(saved); form.placement = saved.file; render();
        } catch (e) { alert(e.message); }
      } }, "Save as a new placement"), h("span", { class: "muted small" }, "Saved under experiments/dashboard/placements. The planner checks it when the run starts.")));
  }

  // ---- estimate and start
  const spec = () => ({ mode: form.mode, prompts: form.prompts.filter(t => t.trim()), max_tokens: form.max_tokens, subset: form.subset, tokens: form.tokens, long: form.long, fixed: form.fixed,
    timeline: form.timeline, ship_weights: form.ship_weights });
  function estimateSoon() { clearTimeout(estTimer); estTimer = setTimeout(paintEstimate, 250); }
  async function paintEstimate() {
    const c = chosen();
    if (!ready()) { put(estBox, h("div", { class: "muted small" }, "Estimated time"), h("div", { class: "muted" }, deciding ? "Waiting for the placement." : "No placement yet.")); return; }
    let e;
    try {
      e = await api.post("/api/estimate", form.source === "file" ? { ...spec(), placement: form.placement }
        : { ...spec(), placement_info: v2 ? { sha256: decision.placement.sha256, model: decision.placement.model, mode: decision.placement.mode, hosts: c.hosts }
          : { sha256: c.sha256, model: c.model, mode: c.mode, hosts: c.hosts } });
    } catch (err) { put(estBox, h("div", { class: "muted" }, err.message)); return; }
    if (!e.prompts) { put(estBox, h("div", { class: "label muted" }, "Estimated time"), h("div", { class: "muted" }, "Write a prompt to get an estimate.")); return; }
    put(estBox, h("div", { class: "muted small" }, "Estimated time"),
      e.seconds == null ? [h("div", { class: "big" }, "No estimate"), h("p", { class: "muted small" }, "No completed run of this placement, or of the same model, split and machines, exists yet. The first run sets the baseline.")]
        : [h("div", { class: "big" }, (e.upper_bound ? "At most " : "About ") + dur(e.seconds)),
          h("p", { class: "muted small" }, (e.runs > 1 && Math.round(e.high) > Math.round(e.low) ? `Between ${dur(e.low)} and ${dur(e.high)}, from ` : "From ") + `${e.runs} completed run${e.runs > 1 ? "s" : ""} of ${e.basis}. `
            + `Setup and load ${dur(e.parts.setup_s)}, first token ${dur(e.parts.first_token_s)} per prompt, then ${int(e.steps)} decode steps at ${ms(e.parts.ms_per_step)}.`
            + (e.upper_bound ? " A prompt that stops early ends sooner." : "")),
          form.ship_weights ? h("p", { class: "muted small" }, "Shipping weights is not counted. A machine with its slice in the cache receives nothing."
            + (e.parts.ship_s_max > 1 ? ` With an empty cache it took ${dur(e.parts.ship_s_max)} in these runs.` : "")) : null]);
  }
  async function launch() {
    launchBtn.disabled = true; put(msg);
    try {
      let file = form.placement;
      if (form.source === "model" && !v2) { const c = chosen(); file = (await api.post("/api/placements/save", { name: c.name, yaml: c.yaml })).file; }
      const r = await api.post("/api/runs/launch", form.source === "model" && v2 ? { ...spec(), plan: decision.plan } : { ...spec(), placement: file });
      put(msg, h("div", { class: "callout" }, "Started ", h("b", { class: "mono" }, r.run_id), r.net ? " as a net mode run, through the tracker" : "", ". When it ends it appears under ", h("a", { href: `#/runs/${r.session}/${r.run_id}` }, "Runs"), "."));
      started = r; await pollActive();
    } catch (e) { put(msg, h("div", { class: "callout bad" }, e.message)); }
    gate();
  }
  activeSubs.push(list => {
    gate();
    if (started && !list.find(a => a.run_id === started.run_id)) { const r = started; started = null; cache.runsAt = 0; location.hash = `#/runs/${r.session}/${r.run_id}`; }
  });

  main.append(head("New run", "Choose a model and the machines. The planner decides how to split it. The run is recorded like any other, under experiments/dashboard."), trackerNote(md.tracker, md.push) || "",
    md.tracker ? h("p", { class: "muted small", style: { marginBottom: "12px" } }, "The planner reads the profiles and links of every ticked host from the tracker's registry. A run with a host behind an agent starts as a net mode run (hybrid_run --tracker).") : "",
    liveArea(h("div")),
    h("div", { class: "split", style: { marginTop: "16px" } },
      h("div", { class: "stack" }, sourceBox, h("section", { class: "card stack" }, h("h2", null, "Prompts"), promptBox)),
      h("div", { class: "stack" },
        h("section", { class: "card stack" }, h("h2", null, "Options"),
          h("label", { class: "check" }, h("input", { type: "checkbox", checked: form.timeline, onchange: ev => { form.timeline = ev.target.checked; } }), h("span", null, "Record a timeline", h("small", null, "Compute, copies, sends and waits per rank. Needed for the time breakdown."))),
          h("label", { class: "check" }, h("input", { type: "checkbox", checked: form.ship_weights, onchange: ev => { form.ship_weights = ev.target.checked; paintEstimate(); } }), h("span", null, "Ship weights from the coordinator", h("small", null, "Workers need no model file. Off: every machine reads its own copy.")))),
        h("section", { class: "card stack" }, estBox, h("div", { class: "row" }, launchBtn, h("span", { class: "muted small" }, "One run at a time. The ranks share ports.")), msg))));
  paintPrompts(); paintSource(); paintEstimate(); gate();
}

// ---- runs ------------------------------------------------------------------------------------------------------------------------
const runFilter = { q: "", outcome: "", model: "", host: "", mode: "" };
const picked = new Set();
async function pageRuns(main) {
  const runs = await loadRuns();
  const body = h("div"), bar = h("div", { class: "row", style: { marginBottom: "10px" } });
  async function compare() {
    put(bar, h("span", { class: "muted small" }, `Building the comparison of ${picked.size} runs.`));
    try {
      const r = await api.post("/api/compare", { runs: [...picked] });
      put(bar, h("div", { class: "callout" }, h("a", { href: r.url, target: "_blank", rel: "noopener" }, "Open the comparison"),
        `: ${r.configs.map(c => `${c.name} (${c.runs.length} run${c.runs.length > 1 ? "s" : ""})`).join(", ")}` + (r.baseline ? `. Baseline: ${r.baseline}, the config of the oldest run.` : ".")
        + r.configs.filter(c => (c.notes || []).length).map(c => ` ${c.name}: ${c.notes.join("; ")}.`).join("")
        + ((r.left_out || []).length ? ` Left out, not completed: ${r.left_out.map(x => `${x.run_id} (${x.outcome || "no outcome recorded"})`).join(", ")}.` : "")),
        h("button", { type: "button", class: "ghost", onclick: () => { picked.clear(); draw(); } }, "Clear"));
    } catch (e) {
      put(bar, h("div", { class: "callout bad" }, h("b", null, "Not compared. "), e.message), h("button", { type: "button", class: "ghost", onclick: paintBar }, "Back"));
    }
  }
  function paintBar() {
    const two = [...picked];
    put(bar, picked.size ? [h("button", { type: "button", class: "btn", disabled: picked.size < 2, onclick: compare }, `Compare ${picked.size} run${picked.size > 1 ? "s" : ""}`),
      h("button", { type: "button", class: "btn", disabled: picked.size !== 2, title: picked.size === 2 ? "Both timelines on one shared time axis, one above the other" : "Tick exactly two runs",
        onclick: () => { location.hash = "#/pair/" + two.map(id => id.split("/").map(encodeURIComponent).join("/")).join("/"); } }, "Open on one time axis"),
      h("button", { type: "button", class: "ghost", onclick: () => { picked.clear(); draw(); } }, "Clear"),
      h("span", { class: "muted small" }, "Runs of the same experiment are averaged as one config. Runs that differ are set side by side.")]
      : h("span", { class: "muted small" }, "Tick two or more runs to compare them."));
  }
  const uniq = f => [...new Set(runs.flatMap(f))].filter(Boolean).sort();
  const set = k => v => { runFilter[k] = v; draw(); };
  main.append(head("Runs", "Every recorded run of our engine under experiments/*/runs. Open one for its machines, prompts and time breakdown."),
    h("div", { class: "filters" },
      h("input", { type: "search", placeholder: "Search run id or prompt set", value: runFilter.q, "aria-label": "Search", oninput: ev => set("q")(ev.target.value) }),
      select([["", "All outcomes"], ["completed", "Completed"], ["failed", "Not completed"]], runFilter.outcome, set("outcome"), { "aria-label": "Outcome" }),
      select([["", "All models"], ...uniq(r => [r.model]).map(m => [m, shortModel(m)])], runFilter.model, set("model"), { "aria-label": "Model" }),
      select([["", "All machines"], ...uniq(r => r.hosts).map(m => [m, m])], runFilter.host, set("host"), { "aria-label": "Machine" }),
      select([["", "All splits"], ...uniq(r => [r.mode]).map(m => [m, m])], runFilter.mode, set("mode"), { "aria-label": "Split" })), body);
  function draw() {
    const q = runFilter.q.toLowerCase();
    const rs = runs.filter(r => (!q || (r.run_id + " " + r.session).toLowerCase().includes(q)) && (!runFilter.model || r.model === runFilter.model) && (!runFilter.host || r.hosts.includes(runFilter.host))
      && (!runFilter.mode || r.mode === runFilter.mode) && (!runFilter.outcome || (runFilter.outcome === "completed") === (r.outcome === "completed")));
    paintBar();
    put(body, h("p", { class: "muted small", style: { marginBottom: "8px" } }, `${rs.length} of ${runs.length} runs`), bar,
      h("section", { class: "card" }, rs.length ? runRows(rs.slice(0, 200), { pick: picked, onPick: paintBar }) : h("div", { class: "empty" }, "No run matches.")));
  }
  draw();
}

// The network part of a net mode run (docs/INTERNET.md sections 5 to 9): the path of each pair, the routers, the relay.
function networkCard(n) {
  const f = n.final, relay = n.relay;
  const answer = a => !a ? "not asked" : a.status === "complete" ? `${a.backend || "the router"} answered: ${a.entries} mapping${a.entries === 1 ? "" : "s"}, ${a.ours} of them ours` + (a.held.length ? `; the run holds port ${a.held.join(", ")}` : "")
    : `${a.status || "no answer"}${a.why ? ": " + a.why : ""}`;
  const left = r => r.clean === true ? "nothing of this run left" : r.clean === false ? `left on the router: ${r.left.join(", ") || "not listed"}` : "not known" + (r.cleanup_why ? `: ${r.cleanup_why}` : "");
  const ports = r => Object.entries(r.ports).map(([port, v]) => `${port} ${v}`).join("; ") || "none asked";
  const steps = x => x.steps.filter(st => st.ok || (st.why && st.why !== "off")).map(st => `${PATH_NAME[st.step] || st.step}: ${st.ok ? "taken" : st.why}`).join("; ");
  return h("section", { class: "card stack" }, h("h2", null, "Network"),
    h("p", { class: "sub small" }, `A net mode run: ${n.agent_hosts.length ? n.agent_hosts.join(", ") + " behind an agent" : "no host behind an agent"}. Steps of the ladder that were allowed: ${n.steps.map(k => PATH_NAME[k] || k).join("; ") || "not recorded"}. No address is shown here.`),
    f ? h("div", { class: "callout" + (f.before_first_request ? "" : " bad") }, f.before_first_request
      ? `Every link was on its final path ${f.gap_s == null ? "" : dur(f.gap_s) + " "}before the first request. The last one to settle was ${f.last_link}.`
      : `Not every link was on its final path before the first request (last: ${f.last_link || "not known"}). The token rate of this run is not clean.`,
      f.without_moment.length || f.one_end.length ? ` Links with no moment recorded: ${f.without_moment.join(", ") || "none"}. Links timed at one end only: ${f.one_end.join(", ") || "none"}.` : "",
      f.rule ? h("div", { class: "small muted" }, "Rule: " + f.rule + ".") : null)
      : h("div", { class: "callout bad" }, "The record does not say when the links took their final path."),
    h("h3", { class: "small" }, "The path of each pair"),
    h("div", { class: "scroll" }, dataTable([{ label: "Link", get: x => x.link }, { label: "Kind", get: x => x.kind }, { label: "Hosts", get: x => (x.hosts || []).join(" and ") },
      { label: "Ranks", get: x => (x.ranks || []).join(" and ") }, { label: "Path", get: x => PATH_NAME[x.path] || x.path }, { label: "Dialed by", get: x => x.dialed_by || NA },
      { label: "Time to connect", num: true, get: x => x.total_s == null ? NA : ms(x.total_s * 1000) }, { label: "Bytes through the relay", num: true, get: x => x.relay_bytes ? bytes(x.relay_bytes) : "0 B" },
      { label: "Moved off the relay", get: x => x.moved ? (x.on_relay_s == null ? "yes" : `yes, after ${ms(x.on_relay_s * 1000)}`) : x.path === "relay" ? "no, it stayed" : "no" }, { label: "Why this path", get: steps }], n.paths)),
    h("h3", { class: "small" }, "What each router answered"),
    n.routers.length ? h("div", { class: "scroll" }, dataTable([{ label: "Host", get: r => r.host }, { label: "Ports of the run", get: ports },
      { label: "Before", get: r => answer(r.before) }, { label: "During", get: r => answer(r.during) }, { label: "After", get: r => answer(r.after) },
      { label: "Removed", get: r => r.removed.join(", ") || "none" }, { label: "After the run", get: left }], n.routers)) : h("div", { class: "muted small" }, "No router was asked for a port in this run."),
    relay ? h("p", { class: "muted small" }, `Relay: ${bytes(relay.bytes)} passed through it, of a cap of ${bytes(relay.cap_bytes)}; ${relay.links == null ? "links through it not counted" : relay.links + " link" + (relay.links === 1 ? "" : "s") + " through it"}; closed: ${relay.closed || "not recorded"}.`) : null);
}

// The guest view of one finished run (section 16): is it on the tracker's read only page, put it there, take it off.
function guestRow(session, runId) {
  const box = h("div", { class: "row small", style: { marginBottom: "12px", alignItems: "center", gap: "10px" } });
  const act = async (path, btn) => { btn.disabled = true; try { const g = await api.post(path, { session, run_id: runId }); if (g && g.error) alert(g.error); } catch (e) { alert(e.message); } draw(); };
  async function draw() {
    let d; try { d = await api.get("/api/published"); } catch (e) { return; }
    if (!d.tracker) { put(box); box.style.display = "none"; return; }
    const pages = d.published[`${session}/${runId}`];
    const show = h("button", { type: "button", disabled: !d.can, title: d.can ? "" : (d.why || "This machine holds no operator key the tracker accepts"), onclick: () => {
      if (confirm(`Show ${runId} on the tracker's page? Its run card and timeline hold the model, the workload, the placement, the host names and the times of the run, and anyone who reaches the tracker's port can read them. A page that holds a prompt or answer text this machine knows is not sent; a text it does not know cannot be checked.`)) act("/api/runs/publish", show); } }, pages ? "Send again" : "Show on the tracker's page");
    const hide = pages ? h("button", { type: "button", disabled: !d.can_remove, onclick: () => act("/api/runs/unpublish", hide) }, "Remove from the tracker's page") : null;
    put(box, h("span", { class: "muted" }, pages ? `On the tracker's page at ${d.tracker}` + (pages.length ? ` with ${pages.map(p => p.replace(".html", "").replace("_", " ")).join(" and ")}.` : ", with no page.")
      : `Not on the tracker's page at ${d.tracker}.`), show, hide);
  }
  draw();
  return box;
}

// The timeline of one run: two lanes per device, drawn by /lanes.js (the renderer of timeline.html), and the table under it.
function lanesCard(session, runId) {
  const box = h("div", null, h("p", { class: "muted small" }, "Reading the recorded timeline. A long TP run takes some seconds.")), tbl = h("div", { class: "scroll" });
  const sub = h("p", null, ""), pick = h("div", { class: "row" });
  async function load(req) {
    const d = await api.get(`/api/runs/${encodeURIComponent(session)}/${encodeURIComponent(runId)}/lanes` + (req != null && req !== "" ? `?req=${req}` : ""));
    if (d.error) { put(box, h("div", { class: "empty" }, String(d.error))); return; }
    sub.textContent = `Shown: ${d.scope}. Compute in the upper lane of each device, communication in the lower one, idle is empty space.` +
      (d.spans > d.limit ? ` The run has ${int(d.spans)} recorded spans, so it is drawn one request at a time.` : "");
    put(pick, select([...(d.spans > d.limit ? [] : [["", "Whole run"]]), ...d.requests.map(q => [String(q), "Request " + q])], d.req == null ? "" : String(d.req), v => load(v), { "aria-label": "Request" }));
    box.replaceChildren(); Lanes.mount(box, d.lanes); Lanes.table(tbl, d.table);
  }
  load(null);
  return h("section", { class: "card stack" }, h("header", null, h("div", null, h("h2", null, "Timeline"), sub), pick), box,
    h("h3", { class: "small" }, "Seconds per device, and bytes at both ends of every link (the whole run)"), tbl);
}

async function pageRunDetail(main, session, runId) {
  const r = await api.get(`/api/runs/${encodeURIComponent(session)}/${encodeURIComponent(runId)}`);
  if (r.error) { main.append(head("Run not found", `${session}/${runId} has no record yet. A run in flight appears here when it ends.`, h("a", { class: "btn", href: "#/runs" }, "All runs")), liveArea()); return; }
  const file = name => `/files/${encodeURIComponent(session)}/${encodeURIComponent(runId)}/${encodeURIComponent(name)}`;
  const timed = r.ranks.filter(k => k.ms && k.ms.total_ms);
  const rankRows = timed.map(k => ({ label: `${k.name} · ${k.host}`, sub: k.device, parts: PARTS.map(p => p.get(k.ms)) }));
  const c = r.correctness;
  const allParts = (r.states || []).map(stateParts), used = STATES.map((_, i) => i).filter(i => allParts.some(p => p[i] != null));
  const stateSeries = used.map(i => STATES[i]), merged = (r.states || []).filter(d => d.split_reliable === false);
  const stateRows = (r.states || []).map((d, j) => ({ label: d.device, sub: `${d.ranks.length} rank${d.ranks.length > 1 ? "s" : ""}`, parts: used.map(i => allParts[j][i]), split: splitWords(d) }));
  main.append(
    head(r.run_id, `${when(r.ts)} · ${shortModel(r.model)} · ${r.mode} · coordinator ${r.coordinator || NA} · ${r.session}`,
      outcomePill(r.outcome), r.has_card ? h("a", { class: "btn", href: file("run_card.html"), target: "_blank", rel: "noopener" }, "Open run card") : null,
      r.files.includes("timeline.html") ? h("a", { class: "btn", href: file("timeline.html"), target: "_blank", rel: "noopener" }, "Open timeline") : null, h("a", { class: "btn", href: "#/runs" }, "All runs")),
    guestRow(session, runId),
    r.error ? h("div", { class: "callout bad", style: { marginBottom: "16px" } }, h("b", null, "Error. "), String(r.error)) : "",
    r.record_from === "masked copy" ? h("div", { class: "callout", style: { marginBottom: "16px" } }, "The record of this run is the masked copy kept under away/records of its session: the run went through a public address, so its record.json and operator log are not in the repository.") : "",
    h("div", { class: "stack" },
      h("div", { class: "tiles" },
        tile("Total time", dur(r.wall_s), r.has_log === false ? "the operator log is not kept with this run" : "from start to the last line of the operator log"),
        tile("Load", dur(r.load_s), r.shipped_bytes ? `${bytes(r.shipped_bytes)} of weights shipped` : r.shipped_bytes === 0 ? "weights came from the slice cache" : "weights read locally"),
        tile("Generation", dur(r.gen_s), r.first_token_s != null ? `first token after ${dur(r.first_token_s)} (median)` : "prefill not recorded"),
        tile("Per decode step", ms(r.ms_per_step), r.tok_per_s ? `${r.tok_per_s.toFixed(2)} tokens per second, pooled` : null),
        tile("Sent per decode step", r.bytes_per_step ? bytes(r.bytes_per_step) : r.bytes_per_step === 0 ? "0 B" : NA, r.frames_per_step != null ? `${r.frames_per_step} frames, ${r.frames_predicted} predicted` : null),
        tile("Tokens", int(r.tokens_out), `${r.prompts_n} prompt${r.prompts_n === 1 ? "" : "s"}`),
        tile("Answers", r.accuracy != null ? Math.round(r.accuracy * 100) + "%" : NA, c ? `${c.identical} of ${c.of} identical to ${c.reference}` : r.accuracy != null ? "graded prompts correct" : "not graded")),
      r.ranks.length ? h("section", { class: "card stack" }, h("h2", null, "Machines and split"), stagesView(stagesOfRun(r), r.coordinator),
        h("div", { class: "scroll" }, dataTable([
          { label: "Rank", get: k => k.name }, { label: "Machine", get: k => k.host }, { label: "Device", get: k => k.device },
          { label: "Layers", get: k => k.layers ? `${k.layers[0]} to ${k.layers[1]}` : NA }, { label: "Weights", num: true, get: k => bytes(k.weight_bytes) },
          { label: "Planned memory", num: true, get: k => bytes(k.planned_bytes) }, { label: "Peak memory", num: true, get: k => bytes(k.peak_bytes) },
          { label: "Shipped", num: true, get: k => k.shipped_bytes == null ? NA : k.shipped_bytes ? bytes(k.shipped_bytes) : "cached" },
          { label: "Compute", num: true, get: k => k.ms ? ms(PARTS[0].get(k.ms)) : NA }, { label: "Copy and send", num: true, get: k => k.ms ? ms(PARTS[1].get(k.ms)) : NA },
          { label: "Group wait", num: true, get: k => k.ms ? ms(PARTS[2].get(k.ms)) : NA }, { label: "Input wait", num: true, get: k => k.ms ? ms(PARTS[3].get(k.ms)) : NA }], r.ranks)),
        h("p", { class: "muted small" }, "The last four columns are per decode step and exist only for runs recorded with a timeline. Definitions are in docs/MEASUREMENT.md.")) : null,
      stateRows.length ? chartCard({ title: "Where the time of each device went", legend: stateSeries,
        note: "The inference window of the run, per device. Every instant is in exactly one state, so a row adds up to the window. The colors are the ones of the run card. Definitions: docs/MEASUREMENT.md section 10."
          + (merged.length ? " One wait segment: " + merged.map(d => `${d.device}, ${splitWords(d)}`).join("; ") + ". Compute and transfer do not depend on it." : ""),
        draw: w => stackedRows(w, stateRows, stateSeries, { fmt: ms, labelW: 130 }),
        table: { cols: [{ label: "Device", get: x => x.label }, ...stateSeries.map((p, i) => ({ label: p.label, num: true, get: x => ms(x.parts[i]) })),
          { label: "Wait split", get: x => x.split }], rows: stateRows } }) : null,
      r.network ? networkCard(r.network) : null,
      r.has_timeline ? lanesCard(session, runId) : null,
      chartCard({ title: "Time per decode step, by rank", legend: PARTS,
        note: "Each rank's step, split into what it did. Wait for input is mostly the time the other stages compute, so it is not network time alone.",
        empty: rankRows.length ? null : (r.timeline_error ? "The timeline failed: " + r.timeline_error : "This run was recorded without a timeline."),
        draw: w => stackedRows(w, rankRows, PARTS, { fmt: ms, labelW: 130 }),
        table: { cols: [{ label: "Rank", get: x => x.label }, ...PARTS.map((p, i) => ({ label: p.label, num: true, get: x => ms(x.parts[i]) }))], rows: rankRows } }),
      h("section", { class: "card" }, h("header", null, h("div", null, h("h2", null, "Prompts and answers"), h("p", null, `${r.prompts.length} prompt${r.prompts.length === 1 ? "" : "s"}, in the order they ran.`))),
        r.prompts.length ? r.prompts.map(p => h("div", { class: "prompt" },
          h("div", { class: "q" }, p.prompt || `(${p.id}: prompt text not kept with this run)`), h("div", { class: "a" }, p.text != null ? p.text : h("span", { class: "muted" }, `${p.tokens} tokens, text not decoded in the record`)),
          h("div", { class: "meta" }, h("span", null, p.id), h("span", null, `${p.prompt_tokens ?? "?"} prompt tokens`), h("span", null, `${p.tokens} generated, ${FINISH[p.finish] || p.finish || "no finish reason"}`),
            p.total_s != null ? h("span", null, `${dur(p.total_s)} in all`) : null, p.first_token_s != null ? h("span", null, `first token ${dur(p.first_token_s)}`) : null,
            p.ms_per_step != null ? h("span", null, `${ms(p.ms_per_step)} per step`) : null, p.score != null ? h("span", null, p.score >= 1 ? "graded correct" : "graded wrong") : null)))
          : h("div", { class: "empty" }, "The run recorded no prompt.")),
      h("section", { class: "card stack" }, h("h2", null, "Files of the run"), h("p", { class: "sub small" }, `${r.placement_file || "placement unknown"} · git ${r.git || "unknown"}`),
        h("div", { class: "row" }, r.files.filter(f => /\.(html|json|log|csv)$/.test(f)).map(f => h("a", { class: "btn", href: file(f), target: "_blank", rel: "noopener" }, f))))));
}

// Two runs on one time axis (docs/DASHBOARD.md section 14): both timelines share the axis and move together, and the bar on
// top shows the part in view. The renderer is /lanes.js with opt.domain, opt.onView and opt.endLabel, as the published explorer uses it.
async function pagePair(main, sa, ra, sb, rb) {
  const ids = [[sa, ra], [sb, rb]];
  const runs = await Promise.all(ids.map(([s, r]) => api.get(`/api/runs/${encodeURIComponent(s)}/${encodeURIComponent(r)}`)));
  const bad = runs.findIndex(r => r.error);
  if (bad >= 0) { main.append(head("Run not found", `${ids[bad].join("/")} has no record.`, h("a", { class: "btn", href: "#/runs" }, "All runs"))); return; }
  const fmt = v => v >= 1000 ? `${(v / 1000).toFixed(v >= 100000 ? 0 : v >= 10000 ? 1 : 2)} s` : `${v.toFixed(v >= 10 ? 0 : 2)} ms`;
  const track = h("div", { class: "axis-track", title: "The part of the time axis in view. Drag it to move, click the track to jump." }), thumb = h("div", { class: "axis-thumb" }), txt = h("span", { class: "muted small" });
  track.append(thumb);
  const panels = ids.map(() => ({ tl: null, d: null, req: null, box: h("div"), tab: h("div", { class: "scroll" }), info: h("p", { class: "muted small" }), pick: h("span") }));
  let dom = [0, 1], view = [0, 1], syncing = false;
  const go = (a, b) => { const p = panels.find(x => x.tl); if (p) p.tl.setView(a, b); };
  const zoomBy = k => { const c = (view[0] + view[1]) / 2, half = (view[1] - view[0]) * k / 2; go(c - half, c + half); };
  const moveBy = k => { const d = (view[1] - view[0]) * k; go(view[0] + d, view[1] + d); };
  function setNav(v) {
    view = v.slice(); const d = dom[1] - dom[0] || 1;
    thumb.style.left = (100 * (v[0] - dom[0]) / d) + "%"; thumb.style.width = (100 * (v[1] - v[0]) / d) + "%";
    txt.textContent = `in view ${fmt(v[0])} to ${fmt(v[1])} of ${fmt(dom[1])}`;
  }
  function sync(v, self) {
    setNav(v);
    if (syncing) return;
    syncing = true; panels.forEach(p => { if (p !== self && p.tl) p.tl.setView(v[0], v[1]); }); syncing = false;
  }
  const ends = () => panels.filter(p => p.d).map(p => p.d.lanes.domain[1]);
  function mount() {
    const got = panels.filter(p => p.d);
    if (!got.length) return;
    dom = [0, Math.max(...ends())]; setNav(dom);
    panels.forEach((p, i) => {
      if (!p.d) return;
      const r = runs[i], whole = p.d.req == null, end = p.d.lanes.domain[1];
      p.info.textContent = `Shown: ${p.d.scope}. ` + (whole ? `${int(r.tokens_out)} tokens in ${fmt(end)}` + (r.tokens_out && end ? `, ${(r.tokens_out / (end / 1000)).toFixed(2)} tokens per second over the window.` : ".")
        : `This run has ${int(p.d.spans)} recorded spans, so it is drawn one request at a time: its axis starts where that request starts.`);
      put(p.pick, select([...(p.d.spans > p.d.limit ? [] : [["", "Whole run"]]), ...p.d.requests.map(q => [String(q), "Request " + q])], p.d.req == null ? "" : String(p.d.req), v => load(i, v), { "aria-label": "Request of " + r.run_id }));
      p.box.replaceChildren();
      p.tl = Lanes.mount(p.box, p.d.lanes, { domain: dom, view: dom, endLabel: whole ? `all ${int(r.tokens_out)} tokens done: ${fmt(end)}` : `request ${p.d.req} done: ${fmt(end)}`, onView: v => sync(v, p) });
      Lanes.table(p.tab, p.d.table);
    });
  }
  async function load(i, req) {
    const [s, r] = ids[i], p = panels[i];
    put(p.box, h("p", { class: "muted small" }, "Reading the recorded timeline. A long TP run takes some seconds."));
    const d = await api.get(`/api/runs/${encodeURIComponent(s)}/${encodeURIComponent(r)}/lanes` + (req != null && req !== "" ? `?req=${req}` : ""));
    if (d.error) { p.d = null; p.tl = null; put(p.box, h("div", { class: "empty" }, String(d.error))); put(p.tab); put(p.pick); p.info.textContent = ""; }
    else p.d = d;
    mount();
  }
  const btn = (label, fn) => h("button", { type: "button", onclick: fn }, label);
  main.append(head("Two runs on one time axis", "Both timelines share the axis and move together. The dashed line marks where a run has finished. The bar shows the part in view.",
      h("a", { class: "btn", href: "#/runs" }, "All runs")),
    h("div", { class: "axis-nav" }, btn("Zoom in", () => zoomBy(.5)), btn("Zoom out", () => zoomBy(2)), btn("Earlier", () => moveBy(-.5)), btn("Later", () => moveBy(.5)),
      btn("Whole time axis", () => go(dom[0], dom[1])), btn("Up to the faster run's end", () => { const e = ends(); if (e.length) go(0, Math.min(...e) * 1.04); }), track, txt),
    h("div", { class: "stack" }, panels.map((p, i) => { const r = runs[i];
      return h("section", { class: "card stack" }, h("header", null, h("div", null,
          h("h2", null, h("a", { class: "mono", href: `#/runs/${r.session}/${r.run_id}` }, r.run_id), " ", outcomePill(r.outcome)),
          h("p", null, `${when(r.ts)} · ${shortModel(r.model)} · ${r.mode} · ${r.hosts.join(", ") || NA} · ${ms(r.ms_per_step)} per decode step` + (r.net ? " · net mode" : "")), p.info), p.pick),
        p.box, h("h3", { class: "small" }, "Seconds per device, and bytes at both ends of every link (the whole run)"), p.tab); })));
  let dr = null;
  track.addEventListener("pointerdown", ev => {
    const bb = track.getBoundingClientRect(), d = dom[1] - dom[0], t = dom[0] + (ev.clientX - bb.left) / bb.width * d;
    if (ev.target !== thumb) { const half = (view[1] - view[0]) / 2; go(t - half, t + half); }
    dr = { x: ev.clientX, v: view.slice(), w: bb.width, d }; try { track.setPointerCapture(ev.pointerId); } catch (e) { /* a pointer that cannot be captured still drags */ }
  });
  track.addEventListener("pointermove", ev => { if (!dr) return; const dt = (ev.clientX - dr.x) / dr.w * dr.d; go(dr.v[0] + dt, dr.v[1] + dt); });
  const up = () => { dr = null; }; track.addEventListener("pointerup", up); track.addEventListener("pointercancel", up);
  const keys = ev => {
    if (/^(SELECT|INPUT|TEXTAREA|BUTTON)$/.test(ev.target.tagName)) return;
    if (ev.key === "+" || ev.key === "=") zoomBy(.5); else if (ev.key === "-") zoomBy(2);
    else if (ev.key === "ArrowLeft") moveBy(-.2); else if (ev.key === "ArrowRight") moveBy(.2); else return;
    ev.preventDefault();
  };
  addEventListener("keydown", keys); cleanups.push(() => removeEventListener("keydown", keys));
  load(0, null); load(1, null);
}

// ---- router ----------------------------------------------------------------------------------------------------------------------
const NAV = [["overview", "Overview"], ["workers", "Workers"], ["connect", "Connect a device"], ["run", "New run"], ["runs", "Runs"]];
function navCounts(reload) {
  const paint = () => {
    const at = (location.hash.split("/")[1] || "overview"), page = at === "pair" ? "runs" : at;
    const counts = { workers: cache.peers ? `${cache.peers.peers.filter(reachable).length}/${cache.peers.peers.length}` : "", runs: cache.runs ? String(cache.runs.length) : "" };
    document.getElementById("nav").replaceChildren(...NAV.map(([id, label]) => h("a", { href: "#/" + id, "aria-current": page === id ? "page" : null }, label, counts[id] ? h("span", { class: "count" }, counts[id]) : null)));
  };
  if (reload) loadPeers().then(paint); else paint();
}
async function render() {
  timers.forEach(clearInterval); timers = []; activeSubs = []; cleanups.forEach(fn => fn()); cleanups = []; hideTip();
  const main = document.getElementById("main"), parts = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  const page = parts[0] || "overview";
  put(main, h("div", { class: "empty" }, "Loading."));
  const fresh = document.createDocumentFragment();
  try {
    if (page === "overview") await pageOverview(fresh);
    else if (page === "workers") await pageWorkers(fresh);
    else if (page === "connect") await pageConnect(fresh);
    else if (page === "run") await pageRun(fresh);
    else if (page === "runs" && parts.length >= 3) await pageRunDetail(fresh, parts[1], parts[2]);
    else if (page === "runs") await pageRuns(fresh);
    else if (page === "pair" && parts.length >= 5) await pagePair(fresh, parts[1], parts[2], parts[3], parts[4]);
    else fresh.append(head("Not found", "No such page.", h("a", { class: "btn", href: "#/overview" }, "Overview")));
  } catch (e) {
    put(fresh, head("Something failed", String(e.message || e)));
  }
  put(main, fresh);
  navCounts(); window.scrollTo(0, 0);
}
window.addEventListener("hashchange", render);
pollActive().then(render);
setInterval(pollActive, 4000);

// Two lanes per device, one renderer for the timeline page, the dashboard run page and the explorer export (session 14, C1 to C4).
// Usage: Lanes.mount(element, data, opt) with the data of timeline.lanes_data(); Lanes.table(element, data.table). docs/MEASUREMENT.md section 23.
// opt: mode, view, domain (a time axis shared by two runs), onView (called with the view after every change, so two panels move together),
// endLabel (a dashed line with this text where the run ends).
const Lanes = (function () {
  const KIND = ["copy", "send", "read", "wait", "net_wait", "peer_wait"];
  const WORDS = { copy: "copy between the device and the host", send: "send call", read: "receive, the read", wait: "wait (network or peer, not separable)",
                  net_wait: "wait, data in flight", peer_wait: "wait, the peer has not started to send" };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const ms = v => v == null ? "not known" : v >= 1000 ? (v / 1000).toFixed(v >= 10000 ? 2 : 3) + " s" : v >= 10 ? v.toFixed(1) + " ms" : v >= 0.1 ? v.toFixed(3) + " ms" : (v * 1000).toFixed(1) + " µs";
  const nb = b => b == null ? "not recorded" : Number(b).toLocaleString("en-US");
  const lower = (a, t) => { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m][0] < t) lo = m + 1; else hi = m; } return lo; };
  function ticks(a, b, n) {
    const span = b - a || 1, raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = [1, 2, 5, 10].find(m => m * p >= raw) * p, out = [];
    for (let t = Math.ceil(a / m) * m; t <= b + 1e-9; t += m) out.push(Math.round(t / m) * m);
    return [out, m];
  }
  function style() {
    if (document.getElementById("lanes-style")) return;
    const s = document.createElement("style");
    s.id = "lanes-style";
    s.textContent = ".lanes-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:6px 0;font-size:12px}" +
      ".lanes-bar button{font:inherit;font-size:12px;color:inherit;background:transparent;border:1px solid currentColor;border-radius:6px;padding:3px 10px;cursor:pointer;opacity:.75}" +
      ".lanes-bar button[aria-pressed=true]{opacity:1;font-weight:600}.lanes-bar .sep{width:10px}.lanes-bar .hint{opacity:.7}" +
      ".lanes-wrap{position:relative}.lanes-wrap canvas{display:block;width:100%;border-radius:6px;cursor:grab}" +
      ".lanes-legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin:8px 0 4px;font-size:12px}.lanes-legend span{display:inline-flex;align-items:center;gap:6px}" +
      ".lanes-legend canvas{border-radius:2px}.lanes-def{font-size:12.5px;max-width:92ch;margin:4px 0 8px;opacity:.85}" +
      ".lanes-tip{position:fixed;pointer-events:none;display:none;max-width:340px;font-size:12px;line-height:1.4;padding:6px 9px;border-radius:6px;z-index:50}" +
      ".lanes-table{border-collapse:collapse;font-size:12.5px;margin:6px 0 12px;font-variant-numeric:tabular-nums}" +
      ".lanes-table th,.lanes-table td{text-align:right;padding:4px 14px 4px 0;border-bottom:1px solid var(--grid, currentColor);white-space:nowrap}" +
      ".lanes-table th:first-child,.lanes-table td:first-child{text-align:left}.lanes-table tr.total td{font-weight:600}";
    document.head.appendChild(s);
  }

  function mount(el, D, opt) {
    opt = opt || {};
    style();
    const DOM = opt.domain || D.domain;   // the time axis: the run's own, or one shared by two runs
    const C = D.colors, R = D.ranks, DV = D.devices, dpr = window.devicePixelRatio || 1;
    const SLOTS = Math.min(6, Math.max(1, ...(D.requests || []).map(q => (Number.isInteger(q[4]) ? q[4] : 0) + 1)));      // one row of the request band per slot
    const LW = 176, RP = 14, TOP = 8, REQ_ROW = 19, REQ_H = REQ_ROW * SLOTS - 3, AX = 48, GAP = 20;
    const FLIGHTS_MAX = 400;       // more frames in flight than this in one view: no line is drawn, a line of text says so
    let mode = opt.mode || "two", view = (opt.view || DOM).slice(), W = 0, H = 0, rows = [], sub = {}, crowded = false;
    el.innerHTML = "";
    const bar = document.createElement("div"), wrap = document.createElement("div"), cv = document.createElement("canvas"), leg = document.createElement("div"),
          def = document.createElement("p"), tip = document.createElement("div");
    bar.className = "lanes-bar"; wrap.className = "lanes-wrap"; leg.className = "lanes-legend"; def.className = "lanes-def"; tip.className = "lanes-tip";
    tip.style.background = C.surface; tip.style.color = C.text; tip.style.border = "1px solid " + C.grid;
    cv.setAttribute("role", "img");
    cv.setAttribute("aria-label", "Timeline per device: a compute lane and a communication lane. The table below holds the same seconds.");
    wrap.appendChild(cv); el.append(bar, wrap, leg, def); document.body.appendChild(tip);
    const ctx = cv.getContext("2d");

    // ---- data per rank lane, sorted by start ----
    const mk = () => { const a = []; a.maxDur = 0; return a; };
    const comp = R.map(mk), comm = R.map(() => KIND.map(mk)), fl = mk(), st = DV.map(() => [0, 1, 2, 3, 4, 5].map(mk));
    const put = (a, it) => { a.push(it); a.maxDur = Math.max(a.maxDur, it[1] - it[0]); };
    D.compute.forEach(c => put(comp[c[0]], [c[1], c[2], c[3], c[4], c[5]]));                       // t0, t1, req, step, sync
    D.comm.forEach(c => put(comm[c[0]][c[1]], [c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10]]));   // t0, t1, req, peer, bytes, far bytes, frame, step, holds the read
    const blind = f => f[8] == null ? (D.has_read ? 0 : 1) : f[8];                                  // the end kind of a flight; pages from before it had one flag
    D.flights.forEach(f => put(fl, [f[2], f[3], f[0], f[1], f[4], f[5], f[6], f[7], blind(f)]));   // t0, t1, from, to, bytes, req, frame, far bytes, end kind
    (D.states || []).forEach(s => put(st[s[0]][s[1]], [s[2], s[3], s[1]]));                         // t0, t1, state
    [fl].concat(comp, ...st, ...comm).forEach(a => a.sort((x, y) => x[0] - y[0]));

    // ---- fills ----
    function pattern(color, cross) {
      const c = document.createElement("canvas"), n = 6 * dpr; c.width = c.height = n;
      const g = c.getContext("2d"); g.scale(dpr, dpr); g.fillStyle = color; g.fillRect(0, 0, 6, 6);
      g.strokeStyle = C.surface; g.globalAlpha = .85; g.lineWidth = 1.4; g.beginPath();
      if (cross) { g.moveTo(0, 0); g.lineTo(6, 6); g.moveTo(6, 0); g.lineTo(0, 6); }
      else { g.moveTo(-1, 7); g.lineTo(7, -1); g.moveTo(-1, 1); g.lineTo(1, -1); g.moveTo(5, 7); g.lineTo(7, 5); }
      g.stroke();
      const p = ctx.createPattern(c, "repeat");
      if (p.setTransform) p.setTransform(new DOMMatrix().scale(1 / dpr));
      return p;
    }
    const F = { compute: C.state.compute, transfer: C.state.transfer, net_wait: pattern(C.state.net_wait, false), peer_wait: pattern(C.state.peer_wait, false),
                wait: pattern(C.wait, true), idle: C.state.idle };
    const warmFill = {};         // a warm-up request: its color, hatched
    const warm = r => { const k = r % C.request.length; return warmFill[k] || (warmFill[k] = pattern(C.request[k], false)); };
    const stateFill = C.order.map(k => C.hatched.includes(k) ? F[k] : C.state[k]).concat([F.wait]);
    const stateName = C.order.map(k => C.label[k]).concat([C.wait_label]);

    // ---- layout ----
    function layout() {
      rows = []; sub = {};
      let y = TOP + REQ_H + 10;
      DV.forEach((d, di) => {
        const rk = d.ranks.map(n => R.indexOf(n)), n = rk.length, h = mode === "one" ? 22 : (n > 1 ? 14 : 20);
        const row = { di, y0: y, lanes: [] };
        if (mode === "one") { row.lanes.push({ kind: "state", y, h }); y += h; }
        else {
          rk.forEach((r, k) => { row.lanes.push({ kind: "compute", r, y, h }); sub[r] = { c: y, h }; y += h + 1; });
          y += 3;
          rk.forEach((r, k) => { row.lanes.push({ kind: "comm", r, y, h }); sub[r].m = y; y += h + 1; });
        }
        row.y1 = y; rows.push(row); y += GAP;
      });
      H = y - GAP + 8 + AX;
    }
    const reqRow = q => (Number.isInteger(q[4]) ? q[4] : 0) % SLOTS;
    const X = t => LW + (t - view[0]) / (view[1] - view[0]) * (W - LW - RP);
    const Tm = x => view[0] + (x - LW) / (W - LW - RP) * (view[1] - view[0]);

    function blocks(list, y, h, fill, deco) {
      const x0v = LW, x1v = W - RP;
      let px = -1, cov = 0;
      const flush = () => { if (px >= 0 && cov > 0) { ctx.globalAlpha = Math.min(1, cov); ctx.fillStyle = fill; ctx.fillRect(px, y, 1, h); ctx.globalAlpha = 1; } px = -1; cov = 0; };
      for (let i = lower(list, view[0] - list.maxDur); i < list.length; i++) {
        const it = list[i];
        if (it[0] > view[1]) break;
        if (it[1] < view[0]) continue;
        const a = Math.max(X(it[0]), x0v), b = Math.min(X(it[1]), x1v), w = b - a;
        if (w >= 1) {
          flush(); ctx.fillStyle = fill; ctx.fillRect(a, y, w, h);
          if (deco) deco(it, a, w, y, h);
        } else { const p = Math.floor(a); if (p !== px) { flush(); px = p; } cov += Math.max(w, 0); }
      }
      flush();
    }
    function tag(ink, halo) {    // the request of a block: a strip in its color, and its number where the block is wide enough for it
      return (it, a, w, y, h) => {
        if (!Number.isInteger(it[2]) || it[2] < 0) return;
        ctx.fillStyle = C.request[it[2] % C.request.length]; ctx.fillRect(a, y, w, 3);
        const s = String(it[2]);
        if (w < ctx.measureText(s).width + 6) return;          // too narrow: the request row above and the tooltip name the request
        if (halo) { ctx.lineWidth = 3; ctx.strokeStyle = C.surface; ctx.strokeText(s, a + 3, y + h - 3); ctx.lineWidth = 1; }
        ctx.fillStyle = ink; ctx.fillText(s, a + 3, y + h - 3);
      };
    }
    function outline(it, a, w, y, h) {      // a copy: a box with the transfer color on its edge
      ctx.fillStyle = C.surface; if (w > 2) ctx.fillRect(a + 1, y + 1, w - 2, h - 2);
    }

    function draw() {
      W = wrap.clientWidth || 900; layout();
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.height = H + "px";
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, W, H);
      ctx.font = "11px -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"; ctx.textBaseline = "alphabetic";
      const yb = H - AX, span = view[1] - view[0], sec = span >= 5000;
      const [tk, step] = ticks(view[0], view[1], Math.max(4, Math.floor((W - LW) / 110)));
      ctx.strokeStyle = C.grid; ctx.lineWidth = 1; ctx.fillStyle = C.text2; ctx.textAlign = "center";
      tk.forEach(t => { const x = Math.round(X(t)) + .5; ctx.beginPath(); ctx.moveTo(x, TOP); ctx.lineTo(x, yb); ctx.stroke();
        ctx.fillText(sec ? (t / 1000).toFixed(step >= 1000 ? 0 : step >= 100 ? 1 : 2) : t.toFixed(step >= 1 ? 0 : step >= .1 ? 1 : 2), x, yb + 14); });
      ctx.fillText(`${D.origin || "time"} (${sec ? "s" : "ms"}), coordinator clock`, LW + (W - LW - RP) / 2, yb + 28);
      ctx.save(); ctx.beginPath(); ctx.rect(LW, 0, W - LW - RP, H); ctx.clip();
      // requests: one band per request in the row of its slot, hatched for a warm-up request, with its number under it
      (D.requests || []).forEach(q => {
        const a = Math.max(X(q[1]), LW), b = Math.min(X(q[2]), W - RP);
        if (b <= LW || a >= W - RP || !Number.isInteger(q[0])) return;
        const y = TOP + reqRow(q) * REQ_ROW, w = Math.max(b - a, 1);
        ctx.fillStyle = q[3] ? warm(q[0]) : C.request[q[0] % C.request.length]; ctx.fillRect(a, y, w, 7);
        const full = (q[3] ? "warm-up " : "request ") + q[0], brief = (q[3] ? "w" : "") + q[0];
        const s = w >= ctx.measureText(full).width + 6 ? full : w >= ctx.measureText(brief).width + 2 ? brief : null;     // narrower still: the tooltip of the band
        if (s) { ctx.textAlign = "left"; ctx.fillStyle = C.text; ctx.fillText(s, a + (s === full ? 3 : 1), y + 17); }
      });
      rows.forEach(row => row.lanes.forEach(L => {
        ctx.fillStyle = C.grid; ctx.fillRect(LW, L.y + L.h, W - LW - RP, 1);
        if (L.kind === "state") st[row.di].forEach((list, k) => blocks(list, L.y, L.h, stateFill[k]));
        else if (L.kind === "compute") blocks(comp[L.r], L.y, L.h, F.compute, tag(C.surface));
        else {
          const h2 = Math.floor(L.h / 2), M = comm[L.r];
          ctx.fillStyle = C.state.transfer; blocks(M[0], L.y, L.h, C.state.transfer, outline);
          blocks(M[1], L.y, h2, F.transfer, tag(C.surface));
          [[3, F.wait], [4, F.net_wait], [5, F.peer_wait]].forEach(([k, f]) => blocks(M[k], L.y + h2, L.h - h2, f, tag(C.text, true)));
          blocks(M[2], L.y + h2, L.h - h2, F.transfer, tag(C.surface));
        }
      }));
      // frames in flight: a thin line from the end of the send call to the start of the read
      const seen = [];
      ctx.strokeStyle = C.flight; ctx.lineWidth = 1;
      let inView = 0;
      for (let i = lower(fl, view[0] - fl.maxDur); i < fl.length; i++) { if (fl[i][0] > view[1]) break; if (fl[i][1] >= view[0]) inView++; }
      crowded = inView > FLIGHTS_MAX;
      for (let i = lower(fl, view[0] - fl.maxDur); i < fl.length && !crowded; i++) {
        const f = fl[i];
        if (f[0] > view[1]) break;
        if (f[1] < view[0]) continue;
        const p = ends(f); if (!p) continue;
        ctx.setLineDash(f[8] ? [4, 3] : []);       // dashed: the start of the read was not recorded, the line ends with the wait and read
        ctx.globalAlpha = .55; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(p[2], p[3]); ctx.stroke(); ctx.globalAlpha = 1; ctx.setLineDash([]);
        if (p[2] - p[0] >= 64) {
          const s = "in flight " + ms(f[1] - f[0]), w = ctx.measureText(s).width, mx = (p[0] + p[2]) / 2, my = (p[1] + p[3]) / 2 - 3;
          if (!seen.some(b => Math.abs(b[0] - mx) < (b[2] + w) / 2 + 6 && Math.abs(b[1] - my) < 12)) {
            seen.push([mx, my, w]); ctx.textAlign = "center"; ctx.lineWidth = 3; ctx.strokeStyle = C.surface; ctx.strokeText(s, mx, my);
            ctx.fillStyle = C.text; ctx.fillText(s, mx, my); ctx.lineWidth = 1; ctx.strokeStyle = C.flight;
          }
        }
      }
      if (opt.endLabel) {            // where this run has finished all its tokens
        const xe = X(D.domain[1]);
        if (xe >= LW && xe <= W - RP) {
          ctx.save(); ctx.strokeStyle = C.text; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(xe, TOP - 4); ctx.lineTo(xe, H - AX); ctx.stroke(); ctx.restore();
          ctx.font = "600 12px -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"; const tw = ctx.measureText(opt.endLabel).width, lx = Math.min(xe + 6, W - RP - tw - 4);
          ctx.textAlign = "left"; ctx.fillStyle = C.surface; ctx.fillRect(lx - 3, TOP - 2, tw + 6, 16); ctx.fillStyle = C.text; ctx.fillText(opt.endLabel, lx, TOP + 10);
          ctx.font = "11px -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif";
        }
      }
      ctx.restore();
      if (crowded) { ctx.textAlign = "center"; ctx.fillStyle = C.text2; ctx.fillText(`${inView.toLocaleString("en-US")} frames in flight in this view: zoom in to see each one`, LW + (W - LW - RP) / 2, H - 6); }
      // labels
      ctx.textAlign = "left";
      ctx.fillStyle = C.text2; ctx.fillText("requests", 8, TOP + 11);
      rows.forEach(row => {
        const d = DV[row.di];
        ctx.fillStyle = C.text; ctx.font = "600 12px -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"; ctx.fillText(d.name, 8, row.y0 + 11);
        ctx.font = "11px -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"; ctx.fillStyle = C.text2;
        ctx.fillText(d.host + (d.aligned === false ? ", clock not aligned" : ""), 8, row.y0 + 24);
        ctx.textAlign = "right";
        row.lanes.forEach((L, k) => {
          const first = k === 0 || row.lanes[k - 1].kind !== L.kind, many = d.ranks.length > 1 && L.kind !== "state";
          const s = L.kind === "state" ? "state" : (many ? R[L.r] + " " : "") + (first || !many ? (L.kind === "compute" ? "compute" : many ? "comm." : "communication") : (L.kind === "compute" ? "compute" : "comm."));
          ctx.fillText(s, LW - 6, L.y + L.h - (L.h > 16 ? 6 : 3));
        });
        ctx.textAlign = "left";
      });
    }
    function ends(f) {           // the two ends of a flight line on the canvas
      const a = sub[f[2]], b = sub[f[3]];
      let ya, yb2;
      if (mode === "one") {
        const ra = rows.find(r => DV[r.di].ranks.includes(R[f[2]])), rb = rows.find(r => DV[r.di].ranks.includes(R[f[3]]));
        if (!ra || !rb || ra === rb) return null;
        ya = ra.y0 < rb.y0 ? ra.y1 : ra.y0; yb2 = ra.y0 < rb.y0 ? rb.y0 : rb.y1;
      } else {
        if (!a || !b) return null;
        ya = a.m + Math.floor(a.h / 4); yb2 = b.m + Math.floor(b.h / 2) + Math.floor(b.h / 4);
      }
      return [X(f[0]), ya, Math.max(X(f[1]), X(f[0])), yb2];
    }

    // ---- hover ----
    function hit(px, py) {
      const t = Tm(px), tol = (view[1] - view[0]) / (W - LW - RP) * 2;
      const pick = (list) => { let best = null; for (let i = lower(list, t - tol - list.maxDur); i < list.length; i++) { const it = list[i]; if (it[0] > t + tol) break;
        if (it[1] + tol >= t && (!best || it[1] - it[0] < best[1] - best[0])) best = it; } return best; };
      for (let i = lower(fl, view[0] - fl.maxDur); i < fl.length && !crowded; i++) {
        const f = fl[i]; if (f[0] > view[1]) break; if (f[1] < view[0]) continue;
        const p = ends(f); if (!p) continue;
        const dx = p[2] - p[0], dy = p[3] - p[1], u = Math.max(0, Math.min(1, ((px - p[0]) * dx + (py - p[1]) * dy) / (dx * dx + dy * dy || 1)));
        const ex = p[0] + u * dx - px, ey = p[1] + u * dy - py;
        if (ex * ex + ey * ey <= 9 && !(mode === "two" && u < .04) && !(mode === "two" && u > .96)) return { kind: "flight", it: f };
      }
      if (py >= TOP && py < TOP + SLOTS * REQ_ROW) {
        const k = Math.floor((py - TOP) / REQ_ROW), q = (D.requests || []).find(q => reqRow(q) === k && t >= q[1] - tol && t <= q[2] + tol);
        return q ? { kind: "request", it: [q[1], q[2], q[0], q[3], q[4]] } : null;
      }
      for (const row of rows) for (const L of row.lanes) {
        if (py < L.y || py > L.y + L.h) continue;
        if (L.kind === "state") { for (const list of st[row.di]) { const it = pick(list); if (it) return { kind: "state", it, di: row.di }; } return null; }
        if (L.kind === "compute") { const it = pick(comp[L.r]); return it && { kind: "compute", it, r: L.r }; }
        const upper = py < L.y + Math.floor(L.h / 2), order = upper ? [1, 0] : [2, 3, 4, 5, 0];
        for (const k of order) { const it = pick(comm[L.r][k]); if (it) return { kind: KIND[k], it, r: L.r }; }
        return null;
      }
      return null;
    }
    function words(h) {
      // every field written here is a whole number, a number formatted by ms() or nb(), or text through esc()
      const it = h.it, int = v => Number.isInteger(v) ? v : null, at = `<br>at ${Number(it[0]).toFixed(3)} ms, for ${ms(it[1] - it[0])}`;
      const rq = q => int(q) == null || q < 0 ? "" : ` · request ${int(q)}`, stp = v => int(v) != null && v >= 0 ? " · step " + int(v) : "";
      if (h.kind === "request") return `<b>${it[3] ? "warm-up request" : "request"} ${int(it[2])}</b>${it[3] ? " (not counted)" : ""} · slot ${int(it[4]) == null ? 0 : int(it[4])}${at}`;
      if (h.kind === "flight") return `<b>frame in flight</b>${rq(it[5])}<br>${esc(R[it[2]])} to ${esc(R[it[3]])}, frame ${int(it[6]) == null ? "?" : int(it[6])} of its socket<br>` +
        `bytes sent ${nb(it[4])}, bytes received ${nb(it[7])}<br>from the end of the send call to ` +
        `${it[8] ? "the end of the receiver's wait and read (the start of this read was not recorded)" : "the start of the read"}: ${ms(it[1] - it[0])}`;
      if (h.kind === "state") return `<b>${esc(DV[h.di].name)}</b><br>${esc(stateName[it[2]])}${at}`;
      const who = `<b>${esc(R[h.r])}</b>`;
      if (h.kind === "compute") return `${who}${rq(it[2])}${stp(it[3])}<br>compute${it[4] ? " (the wait for the device before an all-reduce)" : ""}${at}`;
      const peer = int(it[3]) != null && it[3] >= 0 && it[3] < R.length ? esc(R[it[3]]) : "the coordinator";
      const fr = int(it[6]) == null ? "" : `<br>frame ${int(it[6])} of its socket`;
      if (h.kind === "send") return `${who}${rq(it[2])}${stp(it[7])}<br>send call to ${peer}${fr}<br>bytes sent ${nb(it[4])}, bytes received at the other end ${nb(it[5])}${at}`;
      if (h.kind === "read") return `${who}${rq(it[2])}${stp(it[7])}<br>receive from ${peer}: the read${fr}<br>bytes received ${nb(it[4])}, bytes sent at the other end ${nb(it[5])}${at}`;
      if (h.kind === "copy") return `${who}${rq(it[2])}${stp(it[7])}<br>${WORDS.copy}${at}`;
      return `${who}${rq(it[2])}${stp(it[7])}<br>${WORDS[h.kind]}${it[8] ? " and the read of the frame (the start of this read was not recorded)" : ""}, for a frame from ${peer}${fr}` +
        `${it[4] == null ? "" : `<br>bytes received ${nb(it[4])}, bytes sent at the other end ${nb(it[5])}`}${at}`;
    }
    // Pointer events (mouse, pen, touch). The wheel zooms at the cursor with no key. A sideways swipe, or Shift and the wheel, moves.
    // Drag moves, Shift and drag zooms to a range. A touch drag moves, and vertical page scrolling stays with the browser.
    // One pointer at a time: a second one is ignored. A range that the browser cancels, or whose capture is lost, zooms nothing.
    let drag = null, sel = null, active = null;
    const pid = ev => ev.pointerId == null ? 0 : ev.pointerId;
    cv.style.touchAction = "pan-y";
    const rel = ev => { const bb = cv.getBoundingClientRect(); return [ev.clientX - bb.left, ev.clientY - bb.top]; };
    function drawSel() { if (!sel) return; const a = Math.min(sel[0], sel[1]), b = Math.max(sel[0], sel[1]);
      ctx.save(); ctx.globalAlpha = C.select_fill || .12; ctx.fillStyle = C.select || C.text; ctx.fillRect(a, 0, b - a, H);     // the colors of palette.py; older data has no select
      ctx.globalAlpha = 1; ctx.strokeStyle = C.select || C.text; ctx.lineWidth = 1; ctx.strokeRect(a + .5, .5, b - a, H - 1); ctx.restore(); }
    cv.addEventListener("pointerdown", ev => {
      if (ev.button !== 0 || active !== null) return;
      const [x] = rel(ev); if (x < LW) return;
      try { cv.setPointerCapture(ev.pointerId); } catch (e) {}
      active = pid(ev);
      tip.style.display = "none";
      if (ev.shiftKey) sel = [x, x]; else { drag = { x, v: view.slice() }; cv.style.cursor = "grabbing"; }
    });
    cv.addEventListener("pointermove", ev => {
      const [px, py] = rel(ev);
      if (active !== null && pid(ev) !== active) return;
      if (sel) { sel[1] = Math.max(LW, Math.min(px, W - RP)); draw(); drawSel(); return; }
      if (drag) { const dt = (drag.x - px) / (W - LW - RP) * (drag.v[1] - drag.v[0]); setView(drag.v[0] + dt, drag.v[1] + dt); return; }
      if (ev.pointerType && ev.pointerType !== "mouse") return;
      const h = px >= LW ? hit(px, py) : null;
      if (!h) { tip.style.display = "none"; return; }
      tip.innerHTML = words(h); tip.style.display = "block";
      tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
    });
    const endDrag = (ev, commit) => {
      if (active === null || pid(ev) !== active) return;
      if (sel) { const a = Math.min(sel[0], sel[1]), b = Math.max(sel[0], sel[1]); sel = null; if (commit && b - a > 4) setView(Tm(a), Tm(b)); else draw(); }
      drag = null; active = null; cv.style.cursor = "grab";
    };
    cv.addEventListener("pointerup", ev => endDrag(ev, true)); cv.addEventListener("pointercancel", ev => endDrag(ev, false));
    cv.addEventListener("lostpointercapture", ev => endDrag(ev, false));
    cv.addEventListener("mouseleave", () => { tip.style.display = "none"; });
    cv.addEventListener("dblclick", ev => zoom(ev.shiftKey ? 4 : .25, Tm(rel(ev)[0])));
    cv.addEventListener("wheel", ev => {
      const [x] = rel(ev); if (x < LW) return;
      ev.preventDefault();
      const unit = ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? 400 : 1, dx = ev.deltaX * unit, dy = ev.deltaY * unit, span = view[1] - view[0];
      if (ev.shiftKey || Math.abs(dx) > Math.abs(dy)) { const d = (Math.abs(dx) > Math.abs(dy) ? dx : dy) / (W - LW - RP) * span; setView(view[0] + d, view[1] + d); }
      else zoom(Math.exp(Math.max(-300, Math.min(300, dy)) * 0.002), Tm(x));
    }, { passive: false });

    function setView(a, b) {
      const full = DOM[1] - DOM[0], w = Math.min(Math.max(b - a, full * 1e-7), full);
      a = Math.min(Math.max(a, DOM[0]), DOM[1] - w);
      view = [a, a + w]; draw(); mark();
      if (opt.onView) opt.onView(view.slice());
    }
    function zoom(k, at) { if (at == null) at = (view[0] + view[1]) / 2; setView(at - (at - view[0]) * k, at + (view[1] - at) * k); }

    // ---- controls ----
    const presets = [[opt.domain ? "whole time axis" : "whole window", DOM[0], DOM[1]]].concat(D.presets || []);
    function controls() {
      const b = (label, on, pressed) => { const x = document.createElement("button"); x.textContent = label; if (pressed != null) x.setAttribute("aria-pressed", pressed); x.onclick = on; return x; };
      const sep = () => { const s = document.createElement("span"); s.className = "sep"; return s; };
      bar.innerHTML = "";
      bar.append(b("two lanes per device", () => setMode("two"), mode === "two"), b("one lane per device, the view before session 14", () => setMode("one"), mode === "one"), sep());
      presets.forEach((p, k) => { const x = b(p[0], () => setView(p[1], p[2]), false); x.dataset.p = k; bar.append(x); });
      bar.append(sep(), b("zoom in", () => zoom(.5)), b("zoom out", () => zoom(2)), b("earlier", () => setView(view[0] - (view[1] - view[0]) / 2, view[1] - (view[1] - view[0]) / 2)),
                 b("later", () => setView(view[0] + (view[1] - view[0]) / 2, view[1] + (view[1] - view[0]) / 2)));
      const hint = document.createElement("span"); hint.className = "hint"; hint.textContent = "Wheel: zoom at the cursor. Drag, a sideways swipe, or Shift and the wheel: move. Shift and drag: zoom to a range. Double click: zoom in (Shift: out)."; bar.append(hint);
    }
    function mark() { bar.querySelectorAll("button[data-p]").forEach(x => { const p = presets[x.dataset.p]; x.setAttribute("aria-pressed", Math.abs(p[1] - view[0]) < 1e-6 && Math.abs(p[2] - view[1]) < 1e-6); }); }
    function setMode(m) { mode = m; controls(); legend(); draw(); mark(); }

    // ---- legend ----
    function legend() {
      leg.innerHTML = "";
      const sw = (label, paint) => { const s = document.createElement("span"), c = document.createElement("canvas"); c.width = 22 * dpr; c.height = 14 * dpr; c.style.width = "22px"; c.style.height = "14px";
        const g = c.getContext("2d"); g.scale(dpr, dpr); g.fillStyle = C.surface; g.fillRect(0, 0, 22, 14); paint(g); s.append(c, document.createTextNode(label)); leg.append(s); };
      const fill = (f, y, h) => g => { g.fillStyle = f; g.fillRect(0, y, 22, h); };
      if (mode === "one") {
        const used = new Set(); st.forEach(a => a.forEach((list, k) => { if (list.length) used.add(k); }));
        stateFill.forEach((f, k) => { if (used.has(k)) sw(stateName[k], fill(f, 0, 14)); });
      } else {
        const has = k => comm.some(M => M[k].length);
        sw("compute", fill(F.compute, 0, 14));
        if (has(0)) sw(WORDS.copy, g => { g.fillStyle = C.state.transfer; g.fillRect(0, 0, 22, 14); g.fillStyle = C.surface; g.fillRect(1, 1, 20, 12); });
        sw("send call (upper half)", fill(F.transfer, 0, 7));
        if (has(2)) sw("receive: the read (lower half)", fill(F.transfer, 7, 7));
        if (has(4)) sw(WORDS.net_wait, fill(F.net_wait, 7, 7));
        if (has(5)) sw(WORDS.peer_wait, fill(F.peer_wait, 7, 7));
        if (has(3)) sw(WORDS.wait, fill(F.wait, 7, 7));
      }
      const line = dash => g => { g.strokeStyle = C.flight; g.globalAlpha = .55; g.setLineDash(dash); g.beginPath(); g.moveTo(1, 3); g.lineTo(21, 11); g.stroke(); };
      if (fl.some(f => !f[8]) || !fl.length) sw("frame in flight", line([]));
      if (fl.some(f => f[8])) sw("frame in flight, the start of its read not recorded (dashed)", line([4, 3]));
      if ((D.requests || []).some(q => q[3])) sw("warm-up request (hatched, not counted)", g => { g.fillStyle = warm((D.requests.find(q => q[3]) || [0])[0]); g.fillRect(0, 3, 22, 7); });
      if (mode === "two") sw("request: a strip in its color, its number where it fits", g => { g.fillStyle = F.compute; g.fillRect(0, 0, 22, 14); g.fillStyle = C.request[1]; g.fillRect(0, 0, 22, 3);
        g.fillStyle = C.surface; g.font = "10px sans-serif"; g.fillText("1", 3, 12); });
      def.textContent = mode === "one"
        ? "One lane per device: every instant has one state, and idle is a block. This is the view of the run card and of the pages before session 14."
        : "Compute is the upper lane, communication the lower one. Idle is empty space. A send block is the send call only. It is narrow: the call hands the bytes " +
          "to the kernel and returns. A receive block is the read only. The hatched block before it is the wait: the receiver was ready and the frame had not arrived, " +
          "so the receive side is wider than the send side. The thin line between two rows is the frame in flight, from the end of the send call to the start of the " +
          "read, with its duration. Time in the buffer of a busy receiver counts as in flight. The bytes are the same at both ends: the sender records what it sent, " +
          "the receiver what it read, and a tooltip shows both with the frame number. The row above the lanes has one band per request, with its number; " +
          "a block too narrow for its number names its request in the tooltip." + (D.notes && D.notes.length ? " " + D.notes.join(" ") : "");
    }

    controls(); legend();
    if (window.ResizeObserver) new ResizeObserver(() => { if ((wrap.clientWidth || 0) !== W) draw(); }).observe(wrap);
    draw(); mark();
    return { setView, setMode, view: () => view.slice(), mode: () => mode, hit, redraw: draw };
  }

  function table(el, T) {
    style();
    if (!T) { el.innerHTML = ""; return; }
    const tab = (rows, total) => "<table class='lanes-table'>" + rows.map((r, i) => `<tr${total && i === rows.length - 1 ? " class='total'" : ""}>` +
      r.map(c => i ? `<td>${esc(c)}</td>` : `<th>${esc(c)}</th>`).join("") + "</tr>").join("") + "</table>";
    el.innerHTML = (T.lines || []).map(l => `<p class='lanes-def'>${esc(l)}</p>`).join("") + tab(T.rows, true) + (T.links && T.links.length > 1 ? tab(T.links, false) : "");
  }
  return { mount, table };
})();

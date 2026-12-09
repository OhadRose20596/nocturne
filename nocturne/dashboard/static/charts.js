// Small SVG charts for the dashboard. No library. Every label goes in as text, never as markup.
const NS = "http://www.w3.org/2000/svg";

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(el.style, v);
    else if (k in el && k !== "list" && k !== "form") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}

export function put(el, ...kids) {
  el.replaceChildren(...kids.flat(Infinity).filter(k => k != null && k !== false).map(k => k.nodeType ? k : document.createTextNode(String(k))));
  return el;
}

export function s(tag, attrs, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) el.setAttribute(k, v);
  for (const kid of kids.flat(Infinity)) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}

// ---- tooltip ---------------------------------------------------------------------------------------------------------------
const tip = () => document.getElementById("tip");

export function showTip(ev, title, rows) {
  const t = tip();
  put(t, title ? h("div", { class: "ttitle" }, title) : null,
    ...(rows || []).map(r => h("div", { class: "trow" },
      h("span", null, r.color ? h("i", { class: "sw line", style: { background: r.color } }) : null, r.label), h("b", null, r.value))));
  t.style.display = "block";
  const pad = 14, w = t.offsetWidth, ht = t.offsetHeight;
  const x = ev.clientX ?? ev.target.getBoundingClientRect().right, y = ev.clientY ?? ev.target.getBoundingClientRect().top;
  t.style.left = Math.max(8, Math.min(x + pad, window.innerWidth - w - 8)) + "px";
  t.style.top = Math.max(8, (y + pad + ht > window.innerHeight ? y - ht - pad : y + pad)) + "px";
}

export function hideTip() { tip().style.display = "none"; }

function hover(el, title, rows) {
  el.setAttribute("tabindex", "0");
  el.addEventListener("pointermove", ev => showTip(ev, title, rows));
  el.addEventListener("pointerleave", hideTip);
  el.addEventListener("focus", ev => showTip(ev, title, rows));
  el.addEventListener("blur", hideTip);
  return el;
}

// ---- chart card: title, legend, plot that redraws on resize, table twin ----------------------------------------------------
export function chartCard({ title, note, legend, draw, table, empty }) {
  const plot = h("div", { class: "plot" });
  const tableEl = table ? dataTable(table.cols, table.rows) : null;
  const wrap = tableEl ? h("div", { class: "scroll", hidden: true }, tableEl) : null;
  const toggle = tableEl ? h("button", { class: "ghost", "aria-pressed": "false", onclick: () => {
    wrap.hidden = !wrap.hidden;
    toggle.setAttribute("aria-pressed", String(!wrap.hidden));
    toggle.textContent = wrap.hidden ? "Show table" : "Hide table";
  } }, "Show table") : null;
  const card = h("section", { class: "card" },
    h("header", null, h("div", null, h("h2", null, title), note ? h("p", null, note) : null), toggle),
    legend && legend.length > 1 ? h("div", { class: "legend" }, legend.map(l =>
      h("span", null, h("i", { class: "sw " + (l.shape || ""), style: { background: l.color } }), l.label))) : null,
    plot, wrap);
  if (empty) { plot.append(h("div", { class: "empty" }, empty)); return card; }
  let last = 0;
  const redraw = () => {
    const w = Math.floor(plot.clientWidth);
    if (w && w !== last) { last = w; plot.replaceChildren(draw(w)); }
  };
  new ResizeObserver(redraw).observe(plot);
  return card;
}

export function dataTable(cols, rows) {
  return h("table", { class: "plain" },
    h("thead", null, h("tr", null, cols.map(c => h("th", { class: c.num ? "num" : "" }, c.label)))),
    h("tbody", null, rows.map(r => h("tr", null, cols.map(c => h("td", { class: c.num ? "num" : "" }, c.get(r) ?? ""))))));
}

const niceMax = v => { if (v <= 0) return 1; const p = 10 ** Math.floor(Math.log10(v)); const m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; };
const topRound = (x, y, w, ht, r) => `M${x},${y + ht}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + ht}Z`;
const rightRound = (x, y, w, ht, r) => `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + ht - r}Q${x + w},${y + ht} ${x + w - r},${y + ht}H${x}Z`;

// ---- stacked columns over an ordered x (runs per day) ------------------------------------------------------------------------
// cols: [{label, title, values: [n per series]}], series: [{label, color}]
export function stackedColumns(width, cols, series, { height = 190, yLabel = "" } = {}) {
  const m = { l: 30, r: 8, t: 10, b: 24 }, pw = width - m.l - m.r, ph = height - m.t - m.b;
  const max = niceMax(Math.max(1, ...cols.map(c => c.values.reduce((a, b) => a + b, 0))));
  const ticks = max <= 4 ? Array.from({ length: max + 1 }, (_, i) => i) : [0, max / 4, max / 2, 3 * max / 4, max].filter(Number.isInteger);
  const y = v => m.t + ph - (v / max) * ph, band = pw / cols.length, bw = Math.max(2, Math.min(24, band - 2));
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, height, role: "img", "aria-label": yLabel });
  for (const t of ticks) svg.append(s("line", { x1: m.l, x2: width - m.r, y1: y(t), y2: y(t), stroke: t ? "var(--grid)" : "var(--axis)" }),
    s("text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end" }, t));
  const every = Math.ceil(cols.length / Math.max(1, Math.floor(pw / 64)));
  cols.forEach((c, i) => {
    const x = m.l + i * band + (band - bw) / 2, g = s("g", { class: "rowg" });
    let acc = 0;
    const live = c.values.map((v, k) => ({ v, k })).filter(d => d.v > 0);
    live.forEach((d, j) => {
      const y1 = y(acc + d.v), ht = y(acc) - y1 - (j ? 2 : 0), top = j === live.length - 1;
      if (ht > 0) g.append(top ? s("path", { class: "mark", d: topRound(x, y1, bw, ht, Math.min(4, bw / 2, ht)), fill: series[d.k].color })
        : s("rect", { class: "mark", x, y: y1, width: bw, height: ht, fill: series[d.k].color }));
      acc += d.v;
    });
    g.append(hover(s("rect", { class: "hit", x: m.l + i * band, y: m.t, width: band, height: ph }), c.title || c.label,
      series.map((sr, k) => ({ label: sr.label, value: c.values[k], color: sr.color }))));
    svg.append(g);
    if (i % every === 0) svg.append(s("text", { x: m.l + i * band + band / 2, y: height - 7, "text-anchor": "middle" }, c.label));
  });
  return svg;
}

// ---- ranked horizontal bars, one hue ---------------------------------------------------------------------------------------
// rows: [{label, value, text, tip: [{label, value}]}]
export function hBars(width, rows, { color = "var(--s1)", labelW = 120 } = {}) {
  const narrow = width < 420, lw = narrow ? 0 : labelW, rh = narrow ? 40 : 28, valW = 78;
  const max = Math.max(1e-9, ...rows.map(r => r.value)), pw = Math.max(40, width - lw - valW);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${width} ${rows.length * rh + 4}`, height: rows.length * rh + 4, role: "img" });
  rows.forEach((r, i) => {
    const y0 = i * rh, by = y0 + (narrow ? 20 : 7), w = Math.max(2, (r.value / max) * pw), g = s("g", { class: "rowg" });
    g.append(s("text", { class: "lab", x: 0, y: narrow ? y0 + 13 : by + 11 }, r.label),
      s("path", { class: "mark", d: rightRound(lw, by, w, 14, Math.min(4, w)), fill: color }),
      s("text", { class: "val", x: lw + w + 6, y: by + 11 }, r.text ?? r.value),
      hover(s("rect", { class: "hit", x: 0, y: y0, width, height: rh }), r.label, r.tip || [{ label: "value", value: r.text ?? r.value }]));
    svg.append(g);
  });
  return svg;
}

// ---- stacked horizontal bars: one row per item, parts in fixed order ---------------------------------------------------------
// rows: [{label, sub, parts: [value per series]}]; share: true scales every row to 100 percent
export function stackedRows(width, rows, series, { share = false, fmt = v => v, labelW = 150 } = {}) {
  const narrow = width < 520, lw = narrow ? 0 : labelW, rh = narrow ? 46 : 34, bh = 18, valW = share ? 0 : 76;
  const max = share ? 1 : Math.max(1e-9, ...rows.map(r => r.parts.reduce((a, b) => a + b, 0))), pw = Math.max(40, width - lw - valW);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${width} ${rows.length * rh + 2}`, height: rows.length * rh + 2, role: "img" });
  rows.forEach((r, i) => {
    const tot = r.parts.reduce((a, b) => a + b, 0) || 1, y0 = i * rh, by = y0 + (narrow ? 22 : 8), g = s("g", { class: "rowg" });
    g.append(s("text", { class: "lab", x: 0, y: narrow ? y0 + 13 : by + 13 }, r.label));
    if (r.sub && !narrow) g.append(s("text", { x: 0, y: by + 26 }, r.sub));
    let x = lw;
    const live = r.parts.map((v, k) => ({ v, k })).filter(d => d.v > 0);
    live.forEach((d, j) => {
      const full = (d.v / (share ? tot : max)) * pw, w = full - (j < live.length - 1 ? 2 : 0), sr = series[d.k];
      if (w >= 0.5) {
        g.append(j === live.length - 1 ? s("path", { class: "mark", d: rightRound(x, by, w, bh, Math.min(4, w)), fill: sr.color })
          : s("rect", { class: "mark", x, y: by, width: w, height: bh, fill: sr.color }));
        const pct = Math.round(100 * d.v / tot) + "%";
        if (share && w > 40) g.append(s("text", { x: x + 6, y: by + 13, style: `fill:${sr.ink || "var(--on-series)"};font-size:11px` }, pct));
      }
      x += full;
    });
    if (!share) g.append(s("text", { class: "val", x: x + 6, y: by + 13 }, fmt(tot)));
    g.append(hover(s("rect", { class: "hit", x: 0, y: y0, width, height: rh }), r.label + (r.sub ? ", " + r.sub : ""),
      series.map((sr, k) => ({ label: sr.label, color: sr.color, value: fmt(r.parts[k]) + (share ? "  (" + Math.round(100 * r.parts[k] / tot) + "%)" : "") }))));
    svg.append(g);
  });
  return svg;
}

// ---- dot and range on a log axis: one row per configuration ------------------------------------------------------------------
// rows: [{label, mid, lo, hi, n, color, text, tip, gap}]; gap opens a new group; rule: {value, label} is one reference line
export function dotRange(width, rows, { fmt = v => v, tick = fmt, labelW = 230, valW = 92, rule = null } = {}) {
  const narrow = width < 560, lw = narrow ? 0 : labelW, vw = narrow ? 0 : valW, rh = narrow ? 44 : 30, top = rule ? 20 : 4, axisH = 22, pad = narrow ? 8 : 0;
  const vals = rows.flatMap(r => [r.lo, r.hi, r.mid]).concat(rule ? [rule.value] : []).filter(v => v > 0);
  const lo = Math.min(...vals) / 1.35, hi = Math.max(...vals) * 1.35;
  const pw = Math.max(60, width - lw - vw - 2 * pad), x = v => lw + pad + (Math.log(v / lo) / Math.log(hi / lo)) * pw;
  let ticks = [];
  for (let p = 10 ** Math.floor(Math.log10(lo)); p <= hi; p *= 10) for (const m of [1, 2, 5]) if (m * p >= lo && m * p <= hi) ticks.push(m * p);
  if (ticks.length > Math.max(2, Math.floor(pw / 58))) ticks = ticks.filter(t => /^1/.test(String(t / 10 ** Math.floor(Math.log10(t)))));
  let y = top;
  const ys = rows.map(r => { if (r.gap) y += 10; const y0 = y; y += rh; return y0; });
  const bottom = y, ht = bottom + axisH;
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${width} ${ht}`, height: ht, role: "img" });
  for (const t of ticks) svg.append(
    s("line", { x1: x(t), x2: x(t), y1: top, y2: bottom, stroke: "var(--grid)" }),
    s("text", { x: x(t), y: ht - 6, "text-anchor": "middle" }, tick(Number(t.toPrecision(1)))));
  if (rule) svg.append(s("line", { x1: x(rule.value), x2: x(rule.value), y1: top - 4, y2: bottom, stroke: "var(--muted)" }),
    s("text", { x: x(rule.value), y: top - 8, "text-anchor": x(rule.value) - lw < 40 ? "start" : "middle" }, rule.label));
  rows.forEach((r, i) => {
    const y0 = ys[i], cy = y0 + (narrow ? 30 : rh / 2), g = s("g", { class: "rowg" }), color = r.color || "var(--s1)";
    g.append(s("text", { class: "lab", x: 0, y: narrow ? y0 + 14 : cy + 4 }, r.label));
    if (r.hi > r.lo) g.append(s("line", { class: "mark", x1: x(r.lo), x2: x(r.hi), y1: cy, y2: cy, stroke: color, "stroke-opacity": 0.35, "stroke-width": 4, "stroke-linecap": "round" }));
    g.append(s("circle", { class: "mark", cx: x(r.mid), cy, r: 5, fill: color, stroke: "var(--surface)", "stroke-width": 2 }),
      narrow ? s("text", { class: "val", x: width, y: y0 + 14, "text-anchor": "end" }, r.text ?? fmt(r.mid))
        : s("text", { class: "val", x: lw + pw + 10, y: cy + 4 }, r.text ?? fmt(r.mid)),
      hover(s("rect", { class: "hit", x: 0, y: y0, width, height: rh }), r.label, r.tip || [
        { label: "median", value: fmt(r.mid) }, { label: "lowest", value: fmt(r.lo) }, { label: "highest", value: fmt(r.hi) },
        { label: "runs", value: r.n }]));
    svg.append(g);
  });
  return svg;
}

// ---- availability strip: one cell per time window ----------------------------------------------------------------------------
export function strip(cells, { hours, now = Date.now() }) {
  const w = hours * 3600e3 / cells.length, f = t => new Date(t).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  return h("div", null,
    h("div", { class: "strip", role: "img", "aria-label": "Reachability over the last " + (hours >= 48 ? hours / 24 + " days" : hours + " hours") },
      cells.map((c, i) => {
        const el = h("i", { class: c == null ? "" : c >= 0.999 ? "up" : c <= 0.001 ? "down" : "part" });
        const t0 = now - (cells.length - i) * w;
        el.addEventListener("pointermove", ev => showTip(ev, f(t0) + " to " + f(t0 + w),
          [{ label: c == null ? "no probe ran" : "probes answered", value: c == null ? "" : Math.round(c * 100) + "%" }]));
        el.addEventListener("pointerleave", hideTip);
        return el;
      })),
    h("div", { class: "strip-ends" }, h("span", null, hours >= 48 ? hours / 24 + " days ago" : hours + " h ago"), h("span", null, "now")));
}

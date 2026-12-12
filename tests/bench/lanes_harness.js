// Runs lanes.js against a canvas that records every drawing call (tests/bench/test_session14_pages.py).
// Usage: node tests/bench/lanes_harness.js LANES_JS INPUT_JSON; INPUT_JSON is {data, width, view, mode, moves: [[x, y], ...]}; prints JSON.
const fs = require("fs"), vm = require("vm");
const input = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const els = [];
function context(canvas, log) {
  let fill = null, dash = [];
  const name = f => (f && typeof f === "object" ? { pattern: f.pattern } : f);
  return {
    set fillStyle(v) { fill = v; }, get fillStyle() { return fill; },
    strokeStyle: null, lineWidth: 1, globalAlpha: 1, font: "", textAlign: "left", textBaseline: "alphabetic",
    fillRect(x, y, w, h) { if (canvas._color === undefined) canvas._color = fill; if (log) log.push(["rect", name(fill), x, y, w, h]); },
    fillText(s, x, y) { if (log) log.push(["text", String(s), x, y]); },
    strokeText() {}, measureText: s => ({ width: String(s).length * 6 }),
    beginPath() {}, moveTo() {}, lineTo() {}, rect() {}, clip() {}, save() {}, restore() {}, setTransform() {}, scale() {},
    stroke() { if (log) log.push(["line", dash.slice()]); }, setLineDash(d) { dash = d; },
    createPattern: c => ({ pattern: c._color }),
  };
}
function element(tag) {
  const e = { tag, style: {}, className: "", dataset: {}, children: [], listeners: {}, innerHTML: "", textContent: "", clientWidth: input.width || 1000,
    offsetWidth: 100, offsetHeight: 40, width: 0, height: 0, attrs: {},
    setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k]; },
    appendChild(c) { this.children.push(c); return c; }, append(...c) { this.children.push(...c); },
    addEventListener(t, f) { this.listeners[t] = f; }, querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
    getContext() { return this._ctx || (this._ctx = context(this, this.main ? this.log : null)); } };
  els.push(e);
  return e;
}
const document = { createElement: element, createTextNode: t => ({ text: String(t) }), getElementById: () => null, head: element("head"), body: element("body") };
const sandbox = { document, window: { devicePixelRatio: 1, addEventListener() {} }, innerWidth: 1400, innerHeight: 900, console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8") + "\n;globalThis.Lanes = Lanes;", sandbox);
const root = element("div"), log = [];
const create = document.createElement;
let first = true;
document.createElement = tag => { const e = create(tag); if (tag === "canvas" && first) { first = false; e.main = true; e.log = log; } return e; };
const view = sandbox.Lanes.mount(root, input.data, { mode: input.mode || "two", view: input.view });
const canvas = els.find(e => e.main), tip = els.find(e => e.className === "lanes-tip"), legend = els.find(e => e.className === "lanes-legend");
const tips = (input.moves || []).map(([x, y]) => { canvas.listeners.mousemove({ clientX: x, clientY: y }); return tip.style.display === "none" ? null : tip.innerHTML; });
const labels = legend.children.map(s => s.children.map(c => c.text).filter(Boolean).join(""));
process.stdout.write(JSON.stringify({ calls: log, tips, legend: labels, height: canvas.style.height }));

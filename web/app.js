"use strict";
// Two panels: the a-plane with the precomputed gray lines (left) and the graph of Q(z; a, λ) (right).
// All numerics run in worker.js (Pyodide); this file only draws.

const FAMILIES = [
  ["cubic", "cubic"],
  ["quartic", "quartic"],
  ["sextic", "sextic"],
];
const COLORS = { gray: "#59595e", fol: "#c7c7cc", stokes: "#111111", anti: "#1f5fbf", saddle: "#c0392b", zero: "#e67e22", mark: "#1f5fbf" };
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ worker
const worker = new Worker("worker.js", { type: "module" });
let pyReady = false;
let nextId = 1;
const pending = new Map();
function call(cmd, ...args) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, cmd, args });
  });
}
worker.onerror = (e) => status("py-status", "Python worker failed: " + (e.message || "cannot start"), "err");
worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "ready") {
    pyReady = true;
    status("py-status", `Python ready (${(m.ms / 1000).toFixed(1)} s)`);
    if (state.map) loadMapIntoWorker();
  } else if (m.type === "fatal") {
    status("py-status", "Python failed to load: " + m.error, "err");
  } else if (m.type === "result") {
    const p = pending.get(m.id);
    pending.delete(m.id);
    if (m.error) p.reject(new Error(m.error));
    else p.resolve(m.out);
  }
};
const t0Load = performance.now();
const loadTimer = setInterval(() => {
  if (pyReady) return clearInterval(loadTimer);
  status("py-status", `loading Python + numpy… ${((performance.now() - t0Load) / 1000).toFixed(0)} s`, "busy");
}, 500);

function status(id, text, cls = "") {
  const el = $(id);
  el.textContent = text;
  el.className = "status " + cls;
}

// ------------------------------------------------------------------ a zoomable, equal-aspect canvas
class Plot {
  constructor(canvas, draw) {
    this.c = canvas;
    this.ctx = canvas.getContext("2d");
    this.drawFn = draw;
    this.view = { cx: 0, cy: 0, half: 1 };
    this.home = { ...this.view };
    this.onClick = null;
    new ResizeObserver(() => this.resize()).observe(canvas);
    let drag = null;
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      drag = { x: e.offsetX, y: e.offsetY, v: { ...this.view }, moved: false, button: e.button, shift: e.shiftKey };
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.offsetX - drag.x,
        dy = e.offsetY - drag.y;
      if (Math.hypot(dx, dy) > 4) drag.moved = true;
      if (drag.moved && drag.button === 0) {
        const s = this.scale();
        this.view.cx = drag.v.cx - dx / s;
        this.view.cy = drag.v.cy + dy / s;
        this.draw();
      }
    });
    canvas.addEventListener("pointerup", (e) => {
      if (drag && !drag.moved && this.onClick) {
        const [x, y] = this.toWorld(e.offsetX, e.offsetY);
        this.onClick(x, y, drag.button === 2 || drag.shift);
      }
      drag = null;
    });
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const [x, y] = this.toWorld(e.offsetX, e.offsetY);
        const f = Math.exp(e.deltaY * 0.0015);
        this.view.half *= f;
        this.view.cx = x + (this.view.cx - x) * f;
        this.view.cy = y + (this.view.cy - y) * f;
        this.draw();
      },
      { passive: false },
    );
  }
  setHome(cx, cy, half) {
    this.home = { cx, cy, half };
    this.view = { cx, cy, half };
    this.draw();
  }
  reset() {
    this.view = { ...this.home };
    this.draw();
  }
  resize() {
    const r = this.c.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.c.width = Math.round(r.width * dpr);
    this.c.height = Math.round(r.height * dpr);
    this.w = r.width;
    this.h = r.height;
    this.draw();
  }
  scale() {
    return Math.min(this.w, this.h) / (2 * this.view.half);
  }
  toPx(x, y) {
    const s = this.scale();
    return [this.w / 2 + (x - this.view.cx) * s, this.h / 2 - (y - this.view.cy) * s];
  }
  toWorld(px, py) {
    const s = this.scale();
    return [this.view.cx + (px - this.w / 2) / s, this.view.cy - (py - this.h / 2) / s];
  }
  draw() {
    if (!this.w) return;
    const ctx = this.ctx,
      dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    this.axes();
    this.drawFn(this);
  }
  axes() {
    const ctx = this.ctx;
    const [x0, y1] = this.toWorld(0, 0),
      [x1, y0] = this.toWorld(this.w, this.h);
    const step = niceStep((x1 - x0) / 6);
    ctx.font = "10.5px -apple-system, Helvetica, Arial, sans-serif";
    ctx.fillStyle = "#9a9aa0";
    ctx.lineWidth = 1;
    for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) {
      const [px] = this.toPx(x, 0);
      ctx.strokeStyle = Math.abs(x) < step / 2 ? "#cfcfd4" : "#f0f0f2";
      line(ctx, px, 0, px, this.h);
      ctx.fillText(fmtTick(x), px + 2, this.h - 4);
    }
    for (let y = Math.ceil(y0 / step) * step; y <= y1; y += step) {
      const [, py] = this.toPx(0, y);
      ctx.strokeStyle = Math.abs(y) < step / 2 ? "#cfcfd4" : "#f0f0f2";
      line(ctx, 0, py, this.w, py);
      ctx.fillText(fmtTick(y), 3, py - 2);
    }
  }
  poly(re, im, color, lw, dash) {
    const ctx = this.ctx;
    ctx.beginPath();
    for (let i = 0; i < re.length; i++) {
      const [px, py] = this.toPx(re[i], im[i]);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash || []);
    ctx.lineJoin = ctx.lineCap = "round";
    ctx.stroke();
    ctx.setLineDash([]);
  }
  dot(x, y, r, fill, stroke) {
    const ctx = this.ctx,
      [px, py] = this.toPx(x, y);
    ctx.beginPath();
    ctx.arc(px, py, r, 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  cross(x, y, r, color) {
    const ctx = this.ctx,
      [px, py] = this.toPx(x, y);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    line(ctx, px - r, py - r, px + r, py + r);
    line(ctx, px - r, py + r, px + r, py - r);
  }
}
function line(ctx, a, b, c, d) {
  ctx.beginPath();
  ctx.moveTo(a, b);
  ctx.lineTo(c, d);
  ctx.stroke();
}
function niceStep(x) {
  const p = Math.pow(10, Math.floor(Math.log10(x))),
    m = x / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}
function fmtTick(v) {
  return Math.abs(v) < 1e-9 ? "0" : +v.toPrecision(6) + "";
}
function fmtC(re, im, d = 5) {
  return `${re.toFixed(d)}${im < 0 ? "−" : "+"}${Math.abs(im).toFixed(d)}i`;
}
function fmtE(x) {
  return x === 0 ? "0" : x.toExponential(0).replace("e", "e");
}

// ------------------------------------------------------------------ state
const state = {
  fam: null,
  map: null,
  maps: {},
  a: null, // [re, im]
  lam: null,
  rel: null,
  snapped: false,
  prevLam: null,
  which: "anti",
  graph: null,
  busy: false,
  queued: null,
  token: 0,
};

const mapPlot = new Plot($("map"), drawMap);
const graphPlot = new Plot($("graph"), drawGraph);
mapPlot.onClick = (x, y, snap) => onMapClick(x, y, snap);

function drawMap(P) {
  const M = state.map;
  if (!M) return;
  for (const cv of M.curves) P.poly(cv.a[0], cv.a[1], COLORS.gray, 1.7);
  const [lr, li] = M.landmarks;
  for (let i = 0; i < lr.length; i++) P.dot(lr[i], li[i], 4.2, "#fff", "#000");
  if (state.a) {
    const [px, py] = P.toPx(state.a[0], state.a[1]);
    P.ctx.strokeStyle = COLORS.mark;
    P.ctx.lineWidth = 1.8;
    P.ctx.strokeRect(px - 6, py - 6, 12, 12);
  }
}

function drawGraph(P) {
  const G = state.graph;
  if (!G) return;
  for (const f of G.foliation) P.poly(f[0], f[1], COLORS.fol, 0.6);
  const both = G.which === "both";
  for (const L of G.layers) {
    for (const cv of L.curves) {
      const col = cv.saddle && L.kind === "stokes" ? COLORS.saddle : COLORS[L.kind];
      const dash = both && L.kind === "anti" ? [6, 4] : null;
      P.poly(cv.p[0], cv.p[1], col, cv.saddle ? 1.9 : 1.25, dash);
    }
  }
  const [zr, zi] = G.zeros;
  for (let i = 0; i < zr.length; i++) {
    const k = G.zero_orders[i];
    if (k > 1) {
      // merged turning points: a ring around the point and a label, so the merge is visible
      const [px, py] = P.toPx(zr[i], zi[i]);
      P.ctx.beginPath();
      P.ctx.arc(px, py, 10, 0, 2 * Math.PI);
      P.ctx.strokeStyle = COLORS.saddle;
      P.ctx.lineWidth = 2;
      P.ctx.stroke();
      P.dot(zr[i], zi[i], 5.5, COLORS.saddle, "#000");
      P.ctx.font = "600 12px -apple-system, Helvetica, Arial, sans-serif";
      P.ctx.fillStyle = COLORS.saddle;
      P.ctx.fillText(k === 2 ? "double zero" : k === 3 ? "triple zero" : `zero of order ${k}`, px + 13, py - 9);
    } else P.dot(zr[i], zi[i], 4.2, COLORS.zero, "#000");
  }
  const [pr, pi] = G.poles;
  for (let i = 0; i < pr.length; i++) P.cross(pr[i], pi[i], 5, "#000");
}

// ------------------------------------------------------------------ family switch
const famBox = $("fam");
for (const [key, label] of FAMILIES) {
  const b = document.createElement("button");
  b.textContent = label;
  b.dataset.f = key;
  b.onclick = () => selectFamily(key);
  famBox.appendChild(b);
}

async function selectFamily(key) {
  if (state.busy) return;
  state.fam = key;
  for (const b of famBox.children) b.classList.toggle("on", b.dataset.f === key);
  $("map-info").textContent = "loading map…";
  if (!state.maps[key]) {
    const r = await fetch(`data/${key}.json`);
    if (!r.ok) {
      $("map-info").textContent = `no precomputed map for ${key} (run build_maps.py)`;
      return;
    }
    state.maps[key] = await r.json();
  }
  if (state.fam !== key) return;
  const M = (state.map = state.maps[key]);
  Object.assign(state, { a: null, lam: null, graph: null, prevLam: null, token: state.token + 1, queued: null });
  const consts = Object.entries(M.consts)
    .map(([k, v]) => `${k}=${v}`)
    .join(" ");
  $("map-info").textContent =
    `Q = ${M.expr}${consts ? "\n    " + consts : ""}\n${M.curves.length} gray lines, ${M.landmarks[0].length} triple points` +
    (M.n_free_ends ? `, ${M.n_free_ends} free ends` : "");
  $("map-info").className = "info";
  const [x0, x1, y0, y1] = M.window;
  mapPlot.setHome((x0 + x1) / 2, (y0 + y1) / 2, Math.max(x1 - x0, y1 - y0) / 2);
  graphPlot.draw();
  setGraphText("click a point of the a-plane", true);
  overlay("");
  if (pyReady) loadMapIntoWorker();
  history.replaceState(null, "", "#" + key);
}

// loads are chained, so a quick family switch can never leave another family's map in the worker
let mapInWorker = null;
let mapLoading = Promise.resolve();
function loadMapIntoWorker() {
  mapLoading = mapLoading.then(async () => {
    const key = state.fam;
    if (mapInWorker === key || !state.maps[key]) return;
    mapInWorker = null;
    await call("set_map", JSON.stringify(state.maps[key]));
    mapInWorker = key;
  });
  return mapLoading;
}

// ------------------------------------------------------------------ clicks
const SNAP_PX = 6; // a plain click this close to a gray line lands on it

function onMapClick(x, y, snap) {
  if (!state.map) return;
  let best = null;
  state.map.curves.forEach((cv) => {
    const [ar, ai] = cv.a;
    for (let i = 0; i < ar.length; i++) {
      const d = (ar[i] - x) ** 2 + (ai[i] - y) ** 2;
      if (!best || d < best.d) best = { d, a: [ar[i], ai[i]], lam: [cv.lam[0][i], cv.lam[1][i]] };
    }
  });
  if (best && !snap) snap = Math.sqrt(best.d) * mapPlot.scale() <= SNAP_PX;
  if (snap) {
    // near a triple point: take it (curve ends there carry the lam of the triple zero)
    const [lr, li] = state.map.landmarks;
    for (let k = 0; k < lr.length; k++) {
      if (Math.hypot(lr[k] - x, li[k] - y) * mapPlot.scale() > SNAP_PX) continue;
      for (const cv of state.map.curves) {
        for (const e of [0, cv.a[0].length - 1]) {
          if (Math.hypot(cv.a[0][e] - lr[k], cv.a[1][e] - li[k]) < 1e-9 * (1 + Math.hypot(lr[k], li[k])))
            best = { d: 0, a: [lr[k], li[k]], lam: [cv.lam[0][e], cv.lam[1][e]] };
        }
      }
    }
  }
  if (snap) {
    if (!best) return;
    request({ a: best.a, lam: best.lam, snapped: true });
  } else {
    request({ a: [x, y], lam: null, snapped: false });
  }
}

function request(job) {
  state.a = job.a;
  mapPlot.draw();
  if (state.busy) {
    state.queued = job; // only the latest click waits
    return;
  }
  run(job);
}

async function run(job) {
  state.busy = true;
  const token = state.token;
  const t0 = performance.now();
  try {
    if (!pyReady) {
      status("calc-status", "waiting for Python…", "busy");
      overlay("Python is loading (5–10 s the first time)…");
      while (!pyReady) await new Promise((r) => setTimeout(r, 200));
    }
    await loadMapIntoWorker();
    let lam = job.lam,
      rel = 0,
      nsol = 1;
    if (!job.snapped) {
      status("calc-status", "solving the Boutroux condition…", "busy");
      overlay("solving the Boutroux condition…");
      const p = state.prevLam;
      const r = JSON.parse(await call("boutroux", job.a[0], job.a[1], p ? p[0] : undefined, p ? p[1] : undefined));
      if (token !== state.token) return;
      if (!r.ok) {
        state.graph = null;
        graphPlot.draw();
        overlay("");
        setGraphText(`a = ${fmtC(job.a[0], job.a[1], 4)}\nno Boutroux λ found`, false);
        status("calc-status", `${((performance.now() - t0) / 1000).toFixed(1)} s`);
        return;
      }
      lam = r.lam;
      rel = r.rel;
      nsol = r.n_sol;
    }
    state.prevLam = lam;
    Object.assign(state, { lam, rel, nsol, snapped: job.snapped });
    await drawCurrent(token, t0);
  } catch (e) {
    status("calc-status", "error: " + e.message, "err");
    overlay("");
  } finally {
    state.busy = false;
    if (state.queued) {
      const q = state.queued;
      state.queued = null;
      run(q);
    }
  }
}

async function drawCurrent(token, t0) {
  status("calc-status", "drawing the graph…", "busy");
  overlay(state.graph ? "" : "drawing the graph…");
  const which = state.which;
  const G = JSON.parse(await call("graph", state.a[0], state.a[1], state.lam[0], state.lam[1], which));
  if (token !== state.token) return;
  const fresh = !state.graph;
  state.graph = G;
  if (fresh || !state.keepGraphView) graphPlot.setHome(G.center[0], G.center[1], G.R);
  else graphPlot.draw();
  overlay("");
  const dt = (performance.now() - t0) / 1000;
  const how = state.snapped ? "on a gray line (stored λ)" : `Boutroux, max|Re P|/|P| = ${fmtE(state.rel)}`;
  const kmax = Math.max(...G.zero_orders),
    iz = G.zero_orders.indexOf(kmax);
  const dz = kmax > 1 ? `, ${kmax === 2 ? "double" : kmax === 3 ? "triple" : "order-" + kmax} zero at ${fmtC(G.zeros[0][iz], G.zeros[1][iz], 3)}` : "";
  const names = { anti: "anti-Stokes graph", stokes: "Stokes graph", both: "Stokes + anti-Stokes" };
  setGraphText(
    `a = ${fmtC(state.a[0], state.a[1], 4)},  λ = ${fmtC(state.lam[0], state.lam[1], 8)}\n` +
      `${how}${dz}\n${names[G.which]}: ${saddles(G)}, drift ${fmtE(G.max_drift)}`,
    false,
  );
  status("calc-status", `${dt.toFixed(1)} s`);
  legend(G.which);
}

function saddles(G) {
  if (G.which !== "both") return `${G.n_saddles} saddle connection(s)`;
  const n = Object.fromEntries(G.layers.map((L) => [L.kind, L.n_saddles]));
  return `saddle connections: Stokes ${n.stokes}, anti-Stokes ${n.anti}`;
}

function setGraphText(t, dim) {
  $("graph-info").textContent = t;
  $("graph-info").className = "info" + (dim ? " dim" : "");
}
function overlay(t) {
  $("graph-overlay").textContent = t;
}
function legend(which) {
  const items = [];
  if (which !== "anti") items.push([COLORS.stokes, "Stokes"], [COLORS.saddle, "Stokes saddle connection"]);
  if (which !== "stokes") items.push([COLORS.anti, "anti-Stokes" + (which === "both" ? " (dashed)" : "")]);
  items.push([COLORS.fol, "foliation"]);
  $("legend").innerHTML =
    items.map(([c, t]) => `<span><i style="border-color:${c}"></i>${t}</span>`).join("") +
    `<span><span style="color:${COLORS.zero}">●</span> turning points</span>` +
    `<span><span style="color:${COLORS.saddle}">◉</span> merged turning points</span><span>× poles</span>`;
}

// ------------------------------------------------------------------ graph type switch, view resets
for (const b of $("which").children) {
  b.onclick = async () => {
    if (state.which === b.dataset.w) return;
    state.which = b.dataset.w;
    for (const x of $("which").children) x.classList.toggle("on", x === b);
    if (!state.lam || state.busy) return;
    state.busy = true;
    state.keepGraphView = true;
    try {
      await drawCurrent(state.token, performance.now());
    } catch (e) {
      status("calc-status", "error: " + e.message, "err");
    } finally {
      state.keepGraphView = false;
      state.busy = false;
    }
  };
}
$("reset-map").onclick = () => mapPlot.reset();
$("reset-graph").onclick = () => graphPlot.reset();
legend("anti");

const start = location.hash.slice(1);
selectFamily(FAMILIES.some(([k]) => k === start) ? start : "quartic");

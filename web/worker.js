// Module Web Worker: Pyodide + numpy + the WKB library; all numerics run here, the page never freezes.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const FILES = ["stokes_wkb.py", "wkb_expr.py", "boutroux.py", "web_api.py"];

let py = null;
const ready = (async () => {
  const t0 = performance.now();
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage("numpy");
  for (const f of FILES) {
    const r = await fetch("py/" + f, { cache: "no-cache" });
    if (!r.ok) throw new Error("cannot load py/" + f);
    py.FS.writeFile(f, await r.text());
  }
  py.runPython("import sys; sys.path.insert(0, '.'); import web_api");
  postMessage({ type: "ready", ms: performance.now() - t0 });
})().catch((e) => postMessage({ type: "fatal", error: String(e) }));

onmessage = async (ev) => {
  const { id, cmd, args } = ev.data;
  try {
    await ready;
    const api = py.globals.get("web_api");
    const f = api[cmd];
    let out = f(...args);
    if (out && out.toJs) out = out.toJs();
    f.destroy && f.destroy();
    api.destroy();
    postMessage({ type: "result", id, out });
  } catch (e) {
    postMessage({ type: "result", id, error: String(e) });
  }
};

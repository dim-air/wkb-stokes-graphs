# Interactive gray-line map (web)

A static page, no server: **https://dim-air.github.io/wkb-stokes-graphs/**

- **left**: the plane of the parameter $a$ with the precomputed gray lines and triple points;
  switch the family (cubic / quartic / sextic) above the map;
- **click** a point → $\lambda$ from the Boutroux condition $\operatorname{Re}\int_{e_i}^{e_j}\sqrt Q\,dz=0$
  (solved live in the browser) → the anti-Stokes / Stokes graph of $Q(z;a,\lambda)$ on the right;
- **right click** or **Shift+click** → snap to the nearest point of a gray line and use the stored
  $\lambda$ there (a graph with a double zero);
- the switch above the graph: anti-Stokes / Stokes / both; the header shows $a$, $\lambda$, the residual
  $\max|\operatorname{Re}P|/|P|$, the number of saddle connections and the drift
  (≈1e-9 for correct curves);
- drag to pan, wheel to zoom, "reset view" to go back.

The page is a demo of the `exact-wkb` Claude skill ([`skills/exact-wkb`](../skills/exact-wkb)); the
pages workflow zips that folder into `exact-wkb.zip`, offered for download at the top of the page.

The numerics are the library in [`wkb/`](../wkb), unchanged: [Pyodide](https://pyodide.org) (Python +
numpy compiled to WebAssembly, from cdn.jsdelivr.net) runs `stokes_wkb.py`, `wkb_expr.py`,
`boutroux.py` in a Web Worker, so the page does not freeze. The first visit downloads Python and
numpy (5–10 s, then cached by the browser).

| family | Q | constants | a-window | grid | gray lines | triple points |
|---|---|---|---|---|---|---|
| cubic | `x**3 + a*x + lam` | — | −3 3 −3 3 | 60 | 5 | 1 |
| quartic | `x**4 + a*x**2 + 2*x + lam` | — | −7.42 6.22 −6.82 6.82 | 60 | 12 | 3 |
| sextic ([arXiv:2606.30357](https://arxiv.org/abs/2606.30357); z = x², Langer correction, a = b/√2) | `(x**4 + 2*(s2*a)*x**3 + ((s2*a)**2 - 2*M - 3)*x**2 - lam*x + n**2)/(4*x**2)` | s2=√2, M=17.5, n=9 | −12 12 −12 12 | 100 | 28 | 8 |

## Files

| file | what |
|---|---|
| `build_maps.py` | precomputes the maps with `gray_lines.gray_lines` → `data/<family>.json` (a, λ, c, d per line, landmarks) |
| `web_api.py` | the thin Python layer called from the worker: `set_map`, `boutroux` (seeds as in `explore_gray.py`: λ of the previous click, nearest points of the 3 nearest gray lines, then a grid), `graph` (the calls of `stokes_wkb.quick_plot` without matplotlib, curves returned as arrays) |
| `worker.js` | loads Pyodide + numpy + the four Python files, answers the page |
| `index.html`, `app.js` | the two panels, drawn on canvas with equal axis scales |
| `serve.sh` | local preview |

## Recompute the maps

```bash
python3 -m pip install -r requirements.txt
python3 wkb/check_reference.py --fast       # ALL PASS
cd web && python3 build_maps.py             # all three (cubic ~10 s, quartic ~30 s, sextic ~3–5 min)
python3 build_maps.py quartic               # or one of them
```

A new family: add an entry to `FAMILIES` in `build_maps.py` and to `FAMILIES` in `app.js`.

## Preview and deploy

```bash
bash web/serve.sh                           # http://localhost:8000/
```

Deploy is automatic: a push to `main` that touches `web/` or the three library files runs
[`.github/workflows/pages.yml`](../.github/workflows/pages.yml), which assembles `_site/` (the page,
`data/`, and the library files under `py/`) and publishes it to GitHub Pages
(Settings → Pages → Source: GitHub Actions). It can also be started by hand from the Actions tab.

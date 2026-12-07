---
name: wkb-stokes-graphs
description: "Plot constant-phase (horizontal) trajectories and Stokes graphs of a quadratic differential Q(z)dz^2 for exact WKB analysis (eps^2 psi'' = Q psi): turning points, saddle connections, anti-Stokes graph, branch cuts, and maps of walls (parameter values where a saddle connection appears) for a family Q(z;lambda). Spectral networks, Voros periods, wall-crossing. Граф Стокса, седловые связки, стенки."
---

# WKB: constant-phase trajectories, Stokes graphs, walls

For $\varepsilon^2\psi''=Q(z)\psi$ with rational $Q$: horizontal trajectories of $Q\,dz^2$
(curves $\operatorname{Im}\int\sqrt Q\,dz=\text{const}$), the Stokes graph issuing from the turning
points, saddle connections, the anti-Stokes graph, branch cuts, and the map of walls for a family
$Q(z;\lambda)$.

## Where the code is

The skill does not duplicate the code. It lives in the `wkb/` folder of the repository
<https://github.com/dim-air/wkb-stokes-graphs> (this skill is `skills/wkb-stokes-graphs/` in it).
Find it in this order: `$WKB_DIR`; `../../wkb` relative to the real path of this file
(`realpath` resolves a symlinked skill); otherwise
`git clone https://github.com/dim-air/wkb-stokes-graphs ~/wkb-stokes-graphs`.
Dependencies: `numpy`, `matplotlib` (no sympy, no scipy).

| file | contents |
|---|---|
| `stokes_wkb.py` | `rational`, `auto_box`, `trace`, `stokes_graph`, `foliation`, `quick_plot`, `negate`, `period`, `branch_points`, `radial_cuts`, `phase_field` |
| `param_plane.py` | walls: `factors`, `track`, `field`, `wall_curves`, `wall_branch_points`, `auto_window` |
| `wkb_expr.py` | `qparse("x**3 + lam*x + 1", lam=...)` → `(num, den)` keeping pole multiplicities |
| `demo_walls.py` | wall map + 3–4 Stokes graphs, writes `.png` and `.pkl` |
| `explore_walls.py` | **interactive** map (matplotlib window): click → Stokes graph at that λ |
| `audit_walls.py` | audit of a map from its `.pkl`: symmetry, dangling ends, stubs |
| `check_reference.py` | regression test (reference numbers); after any change it must print ALL PASS |
| `st_family.py`, `st_walls.py` | multivalued family example (Shapiro–Tater oscillator, sheets by eigenvalue) |

## Quick path

```bash
cd wkb
python3 demo_walls.py "x**3 + lam*x + 1" --out out/cubic.png          # map + graphs
python3 demo_walls.py "x**2 + lam + 1j/x" --samples " -0.7+1.3j"       # your own points for the graphs
python3 demo_walls.py "x**3 + lam*x + 1" --inset " -1.8899+0j"         # zoom inset at a node
python3 audit_walls.py out/cubic.pkl
python3 explore_walls.py out/cubic.pkl     # click / right click (snap to wall) / a / s
python3 explore_walls.py out/cubic.pkl --lam 1+2j --save out/pt.png     # no window
```

```python
import stokes_wkb as sw, param_plane as pp
from wkb_expr import qparse
spec = sw.rational(*qparse("(x**2-1)/x**2"))
fig, ax, s = sw.quick_plot(spec["Q"], spec["zeros"], spec["poles"], spec["zero_orders"],
                           spec["pole_orders"], spec=spec, which="stokes", out="out/a.png")
# s["n_saddles"], s["n_pole_connections"], s["max_drift"]
fam = lambda l: qparse("x**3 + lam*x + 1", lam=l)
curves, rep = pp.wall_curves(fam, pp.auto_window(fam), grid=160)
```

Formulas use the variable `x` and the parameter `lam`. `qparse` works in the ring of rational
functions (plain `np.polymul`), so pole multiplicities survive into `rational`. Implicit
multiplication is not parsed (`2*x`, not `2x`); zero multiplicity $\ge5$ must be given by hand.

## Seven rules without which the graph is wrong

1. **Declare the poles** — use `rational(num, den)`, which finds them. An undeclared pole gives
   drift $10^{-2}$–$10^{-1}$.
2. **`drift` is the correctness criterion**: $\max|\operatorname{Im}w-\text{const}|$ along a
   trajectory. Normal is $\sim10^{-9}$ (RK4 + Simpson, ray start corrected by Newton in the angle);
   $\ge10^{-2}$ means the curves are wrong.
3. **`safety` at poles of order $\ge2$ scales as $1/n$** with the pole order.
   **A simple pole is a branch point** of $\sqrt Q$, not an obstacle: one critical trajectory
   leaves it, rays are not stopped near it, and a ray hitting a simple pole is a zero–pole connection.
4. **`pole_rings`** are needed for ring/spiral domains at double poles; `quick_plot` adds them.
5. **Zero orders** set the number of rays ($m+2$); the multiplicity detector is reliable up to order 4.
6. **The domain is a square**, `R` is the half-width; `auto_box` fits all singularities.
7. **The anti-Stokes graph is the Stokes graph of $-Q$**: `which="anti"` or `"both"`.

Cuts are not needed for the curves (the foliation is invariant under $\sqrt Q\to-\sqrt Q$), only
for sheet-dependent data: phase values, $(i,j)$ labels, dominance, Voros periods.

## Walls in the parameter plane

A wall is a value of $\lambda$ with a saddle connection: the period $P=\int\sqrt Q\,dz$ between
branch points (simple zeros **and simple poles**) is real, $\operatorname{Im}P^2=0$,
$\operatorname{Re}P^2>0$ (anti-walls excluded).

- **Periods along tracked paths.** A polyline between branch points; end segments
  $z=\text{end}+(\text{node}-\text{end})v^2$ (smooth at a zero and at a simple pole), adaptive
  Gauss–Legendre. A wall is followed in **its own** homotopy class (`track`): a step at which a
  singularity would cross the path is rejected.
- **Field**: signed $\sin 2\arg P$ of the wall period of minimal modulus.
- **Completeness.** A sign change of $\operatorname{Im}P^2$ is also searched for **each** period
  separately, and every uncovered seed is checked by the tracer (`seeds_all=True`; report keys
  `hidden_walls`, `rejected_seeds`).
- **$\operatorname{Im}P=0$ is necessary, not sufficient.** The tracer is the arbiter; a ray hits its
  target **exactly** when $\operatorname{Im}w(\text{target})=\operatorname{Im}w(\text{start})$.
- **Landmarks (nodes)**: roots of $\operatorname{disc}_zN$, $\operatorname{Res}_z(N,D)$,
  $\operatorname{disc}_zD$ as polynomials in $\lambda$ (recovered by FFT on a circle). The window is
  the minimal enclosing circle of the landmarks.

**Multivalued families** (parameter enters through an eigenvalue, a root, …): run
`wall_curves(fam_k, win, bps=...)` on each sheet with its own landmarks and take the union.
Example: `st_family.py` / `st_walls.py`, $Q=x^4+tx^2+2(n+1)x+\Lambda_k(t)$ from arXiv:2203.16889.

**Checking a map:** `audit_walls.py` (symmetry of real families $10^{-4}$–$10^{-10}$; dangling ends
classified genuine / gap / covered / MISSING PIECE).

## Stokes-matrix convention

Solutions are written as a **row** $[\psi_+,\psi_-]$; crossing a line multiplies the row by a matrix
**on the right**, crossings are taken counter-clockwise around their turning point, and along a path
the matrices compose left to right in crossing order. The recessive solution jumps:

$$w>0\ (\psi_+\text{ dominant}):\ \begin{pmatrix}1&i\\0&1\end{pmatrix},\qquad
  w<0:\ \begin{pmatrix}1&0\\i&1\end{pmatrix}.$$

The action on the coefficient column $(c_+,c_-)$ uses the **transposed** matrices; do not mix the
two — the closure check will not catch it ($U(i)L(i)U(i)=L(i)U(i)L(i)=iP$). Basis
$\psi_\pm=Q^{-1/4}e^{\pm w/\varepsilon}$, $\varepsilon>0$. Full matrix along a path:
$M=M_n\cdots M_1$, $M_k=G_k^{-1}U_kG_k$, $G_k=\operatorname{diag}(e^{D_k/\varepsilon},e^{-D_k/\varepsilon})$,
$D_k=W(p_k)-u_k$; the off-diagonal entry picks up the Voros symbol $e^{\mp2D_k/\varepsilon}$.

1. The universal $i$ holds only at a **simple** zero (Airy model); for $m\ge2$ the entry is a
   different Stokes multiplier.
2. Fix the branch of $\sqrt Q$ for dominance once and continue it **around a circle** about the
   turning point (not the tracer's per-ray branch).
3. Integrate the first link at a turning point with $z=a+(p-a)v^2$.
4. The path must stay inside the working square, or crossings are silently lost.

## Checking changes

- After any change to `param_plane.py` / `stokes_wkb.py`: `python3 check_reference.py` → ALL PASS.
- Test in a fresh interpreter, not via `importlib.reload`.
- Wall maps take 1–5 min at `grid=160`; run independent maps in parallel.

Measured numbers and worked cases: `reference.md` next to this file; the algorithm log is
`docs/NOTES.md` in the repository.

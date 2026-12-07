---
name: exact-wkb
description: "Exact WKB pictures for eps^2 psi'' = Q psi with rational Q: constant-phase (horizontal) trajectories, Stokes and anti-Stokes graphs, turning points, saddle connections, branch cuts; maps of walls in the plane of a complex parameter of a family Q(z;lambda); gray lines (genus change of the Boutroux curve) for Q(z;a,lambda). Spectral networks, Voros periods, wall-crossing, Stokes matrices. Граф Стокса, антиграф, седловые связки, стенки, серые линии, карта Бутру."
---

# Exact WKB: Stokes graphs, walls, gray lines

Three tasks on one library, for $\varepsilon^2\psi''=Q(z)\psi$ with rational $Q$:

1. **Stokes graphs** — horizontal trajectories of $Q\,dz^2$ ($\operatorname{Im}\int\sqrt Q\,dz=\text{const}$),
   the Stokes graph from the turning points, saddle connections, the anti-Stokes graph, cuts.
2. **Walls** — values of a parameter $\lambda$ of $Q(z;\lambda)$ where a saddle connection appears.
3. **Gray lines** — values of $a$ in $Q(z;a,\lambda)$ where two turning points merge and the
   anti-Stokes graph has a connection from the double zero (boundaries of the Boutroux map).

## Where the code is

Find the folder containing `stokes_wkb.py`, in this order:
- `$WKB_DIR`, if set;
- a local copy the user has connected or mentioned (a folder with `stokes_wkb.py`, `param_plane.py`,
  `wkb_expr.py`, `gray_lines.py`); in a cloud session linked to the user's computer, copy it to the
  cloud workspace and compute there;
- otherwise `git clone https://github.com/dim-air/wkb-stokes-graphs` and use its `wkb/` folder.

Dependencies: `numpy`, `matplotlib` (no sympy, no scipy). Before trusting a copy, run
`python3 check_reference.py --fast` → `ALL PASS`. Measured numbers and worked cases:
`docs/REFERENCE.md` in the repository; algorithm log: `docs/NOTES.md`.

| file | contents |
|---|---|
| `stokes_wkb.py` | `rational`, `auto_box`, `trace`, `stokes_graph`, `foliation`, `quick_plot`, `negate`, `period`, `branch_points`, `radial_cuts`, `phase_field` |
| `param_plane.py` | walls: `factors`, `track`, `field`, `wall_curves`, `wall_branch_points`, `auto_window` |
| `wkb_expr.py` | `qparse("x**3 + lam*x + 1", lam=...)` → `(num, den)` keeping pole multiplicities |
| `gray_lines.py` | gray lines: `family`, `gray_lines`, `plot_gray`, CLI |
| `demo_walls.py` | wall map + 3–4 Stokes graphs, writes `.png` and `.pkl` |
| `explore_walls.py` | interactive map (matplotlib window): click → Stokes graph at that λ |
| `audit_walls.py` | audit of a map from its `.pkl`: symmetry, dangling ends, stubs |
| `check_reference.py` | regression test; after any change to the library it must print ALL PASS |
| `st_family.py`, `st_walls.py` | multivalued family example (Shapiro–Tater oscillator) |

Formulas: variable `x`, parameters `lam` (and `a` for gray lines), constants via `--const name=value`
(complex allowed). Explicit multiplication (`2*x`, not `2x`). `qparse` works in the ring of rational
functions, so pole multiplicities survive; zero multiplicity $\ge5$ must be given by hand.

## 1. Stokes graphs

```python
import stokes_wkb as sw
from wkb_expr import qparse
spec = sw.rational(*qparse("(x**2-1)/x**2"))
fig, ax, s = sw.quick_plot(spec["Q"], spec["zeros"], spec["poles"], spec["zero_orders"],
                           spec["pole_orders"], spec=spec, which="stokes", out="out/a.png")
# which = "stokes" | "anti" | "both";  s["n_saddles"], s["n_pole_connections"], s["max_drift"]
```

**Seven rules without which the graph is wrong**

1. **Declare the poles** — use `rational(num, den)`, which finds them. An undeclared pole gives
   drift $10^{-2}$–$10^{-1}$.
2. **`drift` is the correctness criterion**: $\max|\operatorname{Im}w-\text{const}|$ along a
   trajectory. Normal is $\sim10^{-9}$; $\ge10^{-2}$ means the curves are wrong. Always report it.
3. **`safety` at poles of order $\ge2$ scales as $1/n$.** **A simple pole is a branch point** of
   $\sqrt Q$, not an obstacle: one critical trajectory leaves it, and a ray hitting it is a
   zero–pole connection.
4. **`pole_rings`** are needed for ring/spiral domains at double poles ($Q\sim c/z^2$: real $\sqrt c$
   — rays, imaginary — rings, generic — spirals); `quick_plot` adds them.
5. **Zero orders** set the number of rays ($m+2$); the multiplicity detector is reliable up to order 4.
6. **The domain is a square**, `R` is the half-width; `auto_box` fits all singularities.
7. **The anti-Stokes graph is the Stokes graph of $-Q$**: `which="anti"` or `"both"`.

Cuts are not needed for the curves (the foliation is invariant under $\sqrt Q\to-\sqrt Q$), only for
sheet-dependent data: phases, $(i,j)$ labels, dominance, Voros periods.

## 2. Walls in the parameter plane

```bash
python3 demo_walls.py "x**3 + lam*x + 1" --out out/cubic.png          # map + graphs (1–3 min)
python3 demo_walls.py "x**2 + lam + 1j/x" --samples " -0.7+1.3j"       # chosen points for the graphs
python3 demo_walls.py "x**3 + lam*x + 1" --inset " -1.8899+0j"         # zoom inset at a node
python3 audit_walls.py out/cubic.pkl
python3 explore_walls.py out/cubic.pkl                                 # click / right click / a / s
python3 explore_walls.py out/cubic.pkl --lam 1+2j --save out/pt.png    # no window
```
```python
import param_plane as pp
fam = lambda l: qparse("x**3 + lam*x + 1", lam=l)
curves, rep = pp.wall_curves(fam, pp.auto_window(fam), grid=160)
```

A wall: the period $P=\int\sqrt Q\,dz$ between branch points (simple zeros **and simple poles**) is
real, $\operatorname{Im}P^2=0$, $\operatorname{Re}P^2>0$ (anti-walls excluded).

- **Periods along tracked paths**, each wall followed in **its own** homotopy class (`track`); a
  step at which a singularity would cross the path is rejected.
- **Field**: signed $\sin 2\arg P$ of the wall period of minimal modulus; in addition a sign change of
  $\operatorname{Im}P^2$ is searched for **each** period, and uncovered seeds are checked
  (`seeds_all=True`; report keys `hidden_walls`, `rejected_seeds`).
- **$\operatorname{Im}P=0$ is necessary, not sufficient.** The tracer is the arbiter; a ray hits its
  target exactly when $\operatorname{Im}w(\text{target})=\operatorname{Im}w(\text{start})$.
- **Landmarks (nodes)**: roots of $\operatorname{disc}_zN$, $\operatorname{Res}_z(N,D)$,
  $\operatorname{disc}_zD$ as polynomials in $\lambda$. The window is their minimal enclosing circle.
- **Multivalued families** (parameter enters via an eigenvalue, a root…): one
  `wall_curves(fam_k, win, bps=...)` per sheet with its own landmarks; the map is the union.
  Example: `st_family.py` / `st_walls.py n k` ($Q=x^4+tx^2+2(n+1)x+\Lambda_k(t)$, arXiv:2203.16889).
- **Check a map** with `audit_walls.py` (symmetry of real families $10^{-4}$–$10^{-10}$; dangling
  ends classified genuine / gap / covered / MISSING PIECE). Other symmetries: check by hand.

## 3. Gray lines (Boutroux map)

$Q(z;a,\lambda)=N(z;a,\lambda)/D(z)$ with $\lambda$ entering $N$ **linearly** and $D$ independent of
$a,\lambda$. A gray line is the set of $a$ where, for some $\lambda$, $N$ has a double zero $c$ and
the anti-Stokes graph ($\operatorname{Re}\int\sqrt Q=\text{const}$) has a saddle connection $c\to d$,
i.e. $\operatorname{Re}\int_c^d\sqrt Q\,dz=0$ **in the class of that trajectory**. Under $Q\to-Q$ these
are dual to the walls of section 2.

```bash
python3 gray_lines.py "x**4 + a*x**2 + 2*x + lam" --window -6 6 -6 6 --grid 60 --out out/gl/st
# sextic oscillator of arXiv:2606.30357 in z = x^2 with the Langer correction, a = b/sqrt2
python3 gray_lines.py "(x**4 + 2*(s2*a)*x**3 + ((s2*a)**2 - 2*M - 3)*x**2 - lam*x + n**2)/(4*x**2)" \
    --const s2=1.4142135623730951 M=17.5 n=9 --window -12 12 -12 12 --grid 100 --out out/gl/sx59
```
```python
import gray_lines as gl
curves, rep = gl.gray_lines(gl.family("x**4 + a*x**2 + 2*x + lam"), (-6, 6, -6, 6), grid=80)
ax = gl.plot_gray(curves, rep["window"], landmarks=rep["landmarks"])
```

Output: `.png` and `.pkl` with `dict(curves, rep)`; each curve has `a`, the double zero `c`, the end
`d`, `lam`, `ends` (why each end stopped), `also` (other connections giving the same line).

How it works: double zeros $c$ are roots of the exact polynomial
$G(a,c)=N_0N_1'-N_0'N_1$ (no continuation of $\lambda$ across sheets); landmarks are triple zeros;
seeds come from sign changes of $\operatorname{Re}I-s$ on a grid, where $s$ runs over the shifts
allowed by residues at even-order poles and $\infty$; the tracer confirms each seed; continuation is
predictor–corrector along $i\,\overline{dI/da}$ with re-checks every 5 steps; free ends are restarted.

Rules:
- A line exists only where the tracer sees a connection (with complex residues the straight-path
  value depends on the class).
- Do not drop lines on symmetry axes: the axis segment between zeros is a genuine trajectory.
- `rep["free_ends"]` should be empty, every end at the window edge or a triple point; otherwise
  raise `grid` or `kmax`.
- Write a sextic in $z=x^2$ (in $x$ all discriminant roots are double).
- Timing on 2 cores: quartic grid 60 — under 1 min; sextic grid 100 — 3 min; complex $m$ — ~17 min.
- Limitations: connection end is a zero only; constant denominator; one auxiliary parameter.

## Stokes-matrix convention

Solutions are a **row** $[\psi_+,\psi_-]$; crossing a line multiplies it **on the right**, crossings
counter-clockwise around their turning point, composition left to right in crossing order. The
recessive solution jumps:

$$w>0\ (\psi_+\text{ dominant}):\ \begin{pmatrix}1&i\\0&1\end{pmatrix},\qquad
  w<0:\ \begin{pmatrix}1&0\\i&1\end{pmatrix}.$$

On the coefficient column $(c_+,c_-)$ the matrices are **transposed**; do not mix the two — the
closure check will not catch it ($U(i)L(i)U(i)=L(i)U(i)L(i)=iP$). Basis
$\psi_\pm=Q^{-1/4}e^{\pm w/\varepsilon}$. Along a path $M=M_n\cdots M_1$, $M_k=G_k^{-1}U_kG_k$,
$G_k=\operatorname{diag}(e^{D_k/\varepsilon},e^{-D_k/\varepsilon})$, $D_k=W(p_k)-u_k$: the off-diagonal
entry picks up the Voros symbol $e^{\mp2D_k/\varepsilon}$. Labels alone do not determine the
Riemann–Hilbert problem ($z^3-1$ and $z^3-8$ have the same labels).

1. The universal $i$ holds only at a **simple** zero (Airy); for $m\ge2$ it is a different multiplier.
2. Fix the branch of $\sqrt Q$ for dominance once and continue it **around a circle** about the
   turning point (not the tracer's per-ray branch).
3. Integrate the first link at a turning point with $z=a+(p-a)v^2$.
4. The path must stay inside the working square, or crossings are silently lost.

Stokes matrices along a path are not implemented in the library yet; write them by these rules.

## Working practice

- After any change to the library: `python3 check_reference.py` → ALL PASS; test in a fresh
  interpreter, not via `importlib.reload`.
- Run independent maps in parallel; do not wait with `pgrep -f <name>` in the same command line
  (it finds itself).

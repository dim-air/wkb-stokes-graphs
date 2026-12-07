---
name: boutroux-gray-lines
description: "Draw gray lines (genus-change lines of the Boutroux curve) in the a-plane for a family Q(z;a,lam): double turning point plus anti-Stokes saddle connection. Серые линии, смена рода, карта Бутру."
---

# Gray lines (genus change of the Boutroux curve) in the parameter plane

Family $Q(z;a,\lambda)=N(z;a,\lambda)/D(z)$, where $\lambda$ is an auxiliary (spectral) parameter
entering $N$ **linearly**, and $D$ does not depend on $a,\lambda$.

A **gray line** is the set of $a$ for which, for some $\lambda$, simultaneously:
1. two turning points merge: $N$ has a double zero $c$, the genus drops;
2. the anti-Stokes graph (horizontal trajectories of $-Q\,dz^2$, i.e. $\operatorname{Re}\int\sqrt Q=\text{const}$)
   has a saddle connection from $c$ to another zero $d$: $\operatorname{Re}\int_c^d\sqrt Q\,dz=0$
   **in the class of that trajectory**.

These are the boundaries of the regions of the Boutroux map; under $Q\to-Q$ they are dual to the
walls of the `wkb-stokes-graphs` skill ($\operatorname{Im}P=0$ there, $\operatorname{Re}=0$ here).
For genus-1 families (one $\lambda$) one real condition remains on the complex curve
$\{\operatorname{disc}_zN=0\}$, so the result is curves.

## Where the code is

`wkb/gray_lines.py` in <https://github.com/dim-air/wkb-stokes-graphs> (next to `stokes_wkb.py`,
`param_plane.py` and `wkb_expr.py`, which it imports). Find the folder as described in the
`wkb-stokes-graphs` skill: `$WKB_DIR`, `../../wkb` relative to the real path of this file, or clone
the repository.

## Quick path

```bash
cd wkb
# Shapiro–Tater quartic: parameter a = s, lam = E
python3 gray_lines.py "x**4 + a*x**2 + 2*x + lam" --window -6 6 -6 6 --grid 60 --out out/gl/st
# sextic oscillator of arXiv:2606.30357 in z = x^2 with the Langer correction, a = b/sqrt2
python3 gray_lines.py "(x**4 + 2*(s2*a)*x**3 + ((s2*a)**2 - 2*M - 3)*x**2 - lam*x + n**2)/(4*x**2)" \
    --const s2=1.4142135623730951 M=17.5 n=9 --window -12 12 -12 12 --grid 100 --out out/gl/sx59
# complex m = 5+i (N = 13): M = m + N - 1/2, n = N + 1 - m
python3 gray_lines.py "<same>" --const s2=1.4142135623730951 M=17.5+1j n=9-1j --window -9.5 9.5 -9 9 --grid 100 --out out/gl/sx5p1i
```

Output: `.png` (gray lines solid, circles at triple turning points) and `.pkl` with
`dict(curves, rep)`. Each curve has `curve["a"]` (points in the $a$-plane) and, along it, the double
zero `c`, the connection end `d` and `lam`. `ends` records why each end stopped, `also` lists other
connections giving the same line (e.g. $c\to d$ and $c\to\bar d$ on a symmetry axis). The report
`rep` has `landmarks`, `free_ends`, `rejected`, `cell`.

```python
import gray_lines as gl
fam = gl.family("x**4 + a*x**2 + 2*x + lam")          # or fam = lambda a, lam: (num, den)
curves, rep = gl.gray_lines(fam, (-6, 6, -6, 6), grid=80)
ax = gl.plot_gray(curves, rep["window"], landmarks=rep["landmarks"],
                  extra=[(my_points, dict(marker="*", s=40, c="#c0392b"))])   # your points on top
```

Formulas are parsed by `qparse`: variable `x`, parameters `a` and `lam`, constants via
`--const name=value` (complex allowed). Multiplication is explicit: `2*x`.

## How it works

1. **Discriminant set without branches of $\lambda$.** With $N=N_0+\lambda N_1$, eliminating
   $\lambda$ from $N(c)=N'(c)=0$ gives $G(a,c)=N_0(c)N_1'(c)-N_0'(c)N_1(c)=0$ and
   $\lambda=-N_0(c)/N_1(c)$. $G$ is an exact bivariate polynomial (coefficients in $a$ recovered by
   FFT on a circle), so for any $a$ all double zeros $c$ are the roots of $G(a,\cdot)$ on all sheets
   at once — no continuation of $\lambda(a)$ across sheets.
2. **Landmarks** are triple zeros, where all 2×2 minors of
   $[[N_0,N_1],[N_0',N_1'],[N_0'',N_1'']]$ vanish. Gray lines emanate from them.
3. **Seeds.** On a grid in $a$, for each double zero $c$ and each other zero $d$, periods are computed
   along the straight path and two detours of each nearby singularity. Residues of $\sqrt Q\,dz$ at
   even-order poles (and at $\infty$) give admissible shifts $\operatorname{Re}I\in\{\sum k_ig_i\}$
   (only $0$ for real residues, $\pi\,\operatorname{Im}n\,\mathbb Z$ for complex $m$). A sign change of
   $\operatorname{Re}I-s$ on a grid edge gives a seed.
4. **The tracer is the arbiter.** The seed is put on the line by Newton in its path class; then the
   4 anti-Stokes rays from $c$ are traced and a hit on $d$ is decided exactly (equality of
   $\operatorname{Im}w$, as in `stokes_wkb.trace`). The curve is then followed in the class of
   **that ray**. A rejected seed marks a short piece of its line so neighbours are not retraced.
5. **Continuation** by predictor–corrector along $i\,\overline{dI/da}$ with homotopy checks from
   `param_plane`; every 5 steps the connection is re-checked by the tracer, and the place where it
   is lost is found by bisection. Stops: window edge, landmark, closure, or merging with an existing
   curve with the same $c,d$.
6. **Free ends are restarted** from all connections out of $c$; duplicates of one line found via
   different connections are glued.

## Rules

- **A line exists only where the tracer sees a connection.** $\operatorname{Re}\int=0$ along the
  straight path is not enough: with complex residues the value depends on the path class.
- **Do not drop lines on symmetry axes.** In a symmetric family all zeros may lie on the axis, and the
  axis segment between them is a genuine anti-Stokes trajectory.
- **Check the result:** `rep["free_ends"]` should be empty, every end at the window edge or at a
  triple point. Otherwise increase `grid` or `kmax` (default: 2 shift quanta per generator).
- `den` must not depend on the parameters and $\lambda$ must enter linearly (else `Locus` raises).
  Write a sextic in $z=x^2$ with the Langer correction: in $x$ the discriminant is a square and all
  roots are double.
- Timing on 2 cores: quartic at grid 60 — 30–50 s; sextic $(5,9)$ at grid 100 — 3 min;
  $m=5+i$ — about 17 min (many seeds due to the shifts). Run independent maps in parallel.
- Limitations: a connection end is a zero only (not a simple pole); constant denominator; one
  auxiliary parameter (genus 1).

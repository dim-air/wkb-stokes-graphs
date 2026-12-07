# Reference: measured numbers and worked cases

Measured numbers and worked cases for the `exact-wkb` skill. Everything below is measured on this code, not estimated. Some drift values come from an earlier
version of the tracer; the current one gives $\sim10^{-9}$ (see `wkb/check_reference.py`).

## Tracer

Trajectories follow the arc-length flow $dz/ds=\overline{\sqrt Q}/|\sqrt Q|$, so
$\operatorname{Im}w$ ($w=\int\sqrt Q\,dz$) is an **exact** invariant, and branch continuation picks
the nearest root, so the principal cut of `np.sqrt` plays no role. Every trace returns
`drift` $=\max|\operatorname{Im}w-\text{const}|$.

| $Q$ | center, half-width | connections |
|---|---|---|
| $z$ | $0$, $1.5$ | — |
| $z^3-1$ | $0$, $1.6$ | 1 |
| $z^4-5z^2+4$ | $0$, $3.2$ | 1 |
| $(z^2-1)/z^2$ | $0$, $1.6$ | 2 |
| $(z^2-z+0.2)/(z^2(z-1)^2)$ | $0.5$, $1.5$ | — |

Connections checked independently through periods: $z^3-1$ has exactly one, between the conjugate
pair ($\operatorname{Im}P=0.0000$, the other pairs $\mp1.2619$); $z^4-5z^2+4$ has one, on $[-1,1]$
($0.0000$ vs $\pm1.1615$ for the neighbouring pairs).

## Poles

Undeclared pole: drift $2\cdot10^{-2}$, and $8\cdot10^{-1}$ where the curve passed $3\cdot10^{-3}$
from the pole (less than the step $h=0.006$).

`safety` for a pole of order 5 (older tracer):

| safety | 0.05 | 0.02 | 0.01 | 0.004 |
|---|---|---|---|---|
| drift | $4.6\cdot10^{-2}$ | $7.8\cdot10^{-3}$ | $2.0\cdot10^{-3}$ | $3.3\cdot10^{-4}$ |

The divergence $w\sim\sqrt c\log(z-p)$ at a double pole is discretisation amplified by the
logarithm; a smaller step cures it.

**Local type of a double pole** is set by $\arg\sqrt c$ for $Q\sim c/z^2$ ($w=\sqrt c\log z$):
real — rays, Stokes curves end at the pole; purely imaginary — rings, needs `pole_rings`;
generic — spirals. $(z^2-1)/z^2$ has $\sqrt c=i$ (rings); $z^2+2z+5+4/z+9/z^2$ has $\sqrt c=3$ (rays).

## Multiplicities and branch points

`rational(num, den, tol=1e-4)` is reliable up to order 4. $(z-1)^5$ arrives as five simple zeros:
`np.roots` scatters a root of multiplicity $m$ over $\sim\varepsilon^{1/m}$. With `tol=3e-3`
`orders=[5]` is recovered, but genuinely distinct zeros at $1.000$ and $1.002$ merge — there is no
universally safe value; check by the number of rays in the picture.

Number of branch points (odd-order zeros plus odd-order poles): $z\to1$, $z^3-1\to3$,
$(z^2-1)/z\to3$, $(z^2-1)/z^2\to2$, $z^4-5z^2+4\to4$. An odd number means one cut must go to infinity.

## Square window

`R` is the half-width; the exit criterion is Chebyshev. The center is the center of the minimal
enclosing **circle** (Bădoiu–Clarkson): symmetric configurations get $0$, whereas the center of the
minimal enclosing square is the bounding-box center ($0.25$ for the cube roots of unity).

Foliation seeds where the flow is almost tangent to the boundary ($|\cos|<0.2$ to the inner normal)
are rejected: such curves hug the edge. For $(z^2-1)/z^2$ this removed gray clumps along the edges
(248 → 170 curves without loss of coverage).

## Periods and walls

The substitution $z=m+h\varphi(u)$, $\varphi=u+i(1-u^2)B(u)$ gives $\varphi^2-1=(u^2-1)A$ for **any**
bend $B$, so the root singularities go into the quadrature weight. Convergence: machine zero on
4 nodes for $Q=z^2-1$ ($P^2=-\pi^2/4$), $1.6\cdot10^{-11}$ on 8 nodes for $z^3-1$, versus
$1.7\cdot10^{-3}$ for the uniform trapezoid on 193 nodes ($n^{-3/2}$).

**Worked case $Q=(z^2-\lambda)/z^2$.** One pair of zeros $\pm\sqrt\lambda$, and the straight segment
passes exactly through the double pole. On a detour, $z=\sqrt\lambda u$ gives
$P=\sqrt\lambda\int\sqrt{u^2-1}/u\,du=\mp\pi\sqrt\lambda$ (the two homotopies differ by the residue
$2\pi$), so the wall is **the whole half-axis $\lambda>0$**, and for $\lambda<0$ the period is purely
imaginary (anti-wall). Checked three ways: the formula agrees to $4\cdot10^{-18}$, the drawn curve
lies on the ray to $1.3\cdot10^{-16}$, and the tracer finds 2 connections at $\lambda=0.4,1,4$ and
none at $-1,-0.4,0.4+0.2i,1+0.3i,2i$.

**Scaling check.** For $Q=z^3-\lambda$ the period is $\propto\lambda^{5/6}$, so walls are rays spaced
by $216°\equiv72°$: the measured minima are exactly at $0/72/144/216/288°$ for $|\lambda|=1$ and $2$.

**Geometry at a node.** Near a merger of zeros the period of the vanishing pair is
$P\approx A(\lambda-\lambda_*)$ — linear, not $(\lambda-\lambda_*)^{3/4}$; $P^2$ has no monodromy
around $\lambda_*$, so the wall passes smoothly through the node as two opposite rays. But
$\sin(2\arg P)=0$ gives **four** rays at $90°$ there — two walls and two anti-walls — and a grid
contour at such a saddle confuses branches.

**Degeneration on the real axis.** For a family with real coefficients every period on the real axis
is either real or purely imaginary, so **all** factors vanish at once; the corrector must choose the
reference class among wall classes ($\operatorname{Re}P^2>0$) and try all of them.

## Landmarks in the parameter plane (resultants)

| family | landmarks | theory |
|---|---|---|
| $z^3+\lambda z+1$ | $-1.8899$, $0.9449\pm1.6367i$ | $4\lambda^3+27=0$ |
| $z^4-\lambda z^2+1$ | $\pm2$ | $\lambda=\pm2$ |
| $z^3-\lambda$ | $0$ | $-27\lambda^2$ |
| $(z^2-\lambda)/z^2$ | $0$ | $\operatorname{disc}=4\lambda$, $\operatorname{Res}=\lambda^2$ |
| $(z^2-z+\lambda)/(z^2(z-1)^2)$ | $0$, $0.25$ | $1-4\lambda$, $\lambda^4$ |
| $(z^2-1)/(z^2-\lambda)$ | $0$, $1$ | $\operatorname{disc}_zD=4\lambda$, $\operatorname{Res}=(1-\lambda)^2$ |

Three pitfalls:

1. Recover coefficients with `np.fft.fft(vals)/N`, **not** `ifft` (opposite exponent sign: the
   coefficients land at index $N-m$).
2. Take the discriminant of the **square-free part**: for $(z^2-1)/(z^2-\lambda)^2$ the denominator
   is a perfect square, $\operatorname{disc}_zD\equiv0$, and the pole merger at $\lambda=0$ is invisible.
3. Clustering of multiple roots depends on multiplicity ($\varepsilon^{1/c}$): a sixfold root spreads
   over $4\cdot10^{-3}$, and a flat threshold $10^{-3}$ gives six phantom landmarks.

Exact roots vs grid search (on $z^3+\lambda z+1$): a $60\times60$ grid with zoom is off by
$9.2\cdot10^{-3}$ in $0.05$ s; polynomial roots — $2.4\cdot10^{-15}$ in $0.001$ s.

## Necessary vs sufficient

For $z^3+\lambda z+1$ the pieces $-2.99-1.27i\ldots-2.23-0.51i$ and their conjugates give a criterion
of $10^{-7}$–$10^{-8}$, yet the tracer finds no connection: no Stokes curve comes closer than $0.49$
to another zero at $h=0.004$ or $h=0.001$ (on the true wall nearby, $\lambda=-2.6$, the criterion is
$3\cdot10^{-27}$ and the approach $8.8\cdot10^{-3}$). The neighbourhood of a node ($3\times$ step)
is excluded from the check: the connection has zero length there.

## Stokes matrices

Closure around a simple zero: the product of all three matrices equals $i\cdot P$ with residual
**exactly $0$** — checked on $z$, $z^3-1$, $z^4-5z^2+4$, $(z^2-1)/z^2$. At the double zero $z^2$ the
same $i$ gives $-0.5\cdot I$ with residual $1.0$: universality of $i$ ends with the Airy model.

**First link at a turning point.** The midpoint rule has error $1.15\cdot10^{-4}$ there that does
**not** decrease with the step (it is set by the seeding radius). The substitution $z=a+(p-a)v^2$
makes the integrand smooth for any zero order ($\sqrt Q\,dz\sim v^m v\,dv$): error $5\cdot10^{-7}$,
decreasing as $h^2$ again.

**Accuracy of the full matrix.** Relative error $2|\delta D|/\varepsilon$ with $|\delta D|\sim h^2$;
on Airy ($D=-\tfrac23z_0^{3/2}$ exactly):

| $h$ | $\lvert\delta D\rvert$ | error at $\varepsilon=0.4$ | at $\varepsilon=0.05$ |
|---|---|---|---|
| $0.004$ | $6.7\cdot10^{-6}$ | $3.4\cdot10^{-5}$ | $2.7\cdot10^{-4}$ |
| $0.001$ | $3.9\cdot10^{-7}$ | $1.9\cdot10^{-6}$ | $1.6\cdot10^{-5}$ |

Free structural checks: $\det M=1$ ($10^{-15}$) and $M_{11}=0$ for Airy.

**Labels are not an invariant.** $z^3-1$ and $z^3-8$ have the same labels (6×L(i), 3×U(i)), but
periods $0.7286\pm1.2620i$ vs $4.1216\pm7.1387i$ (ratio $8^{5/6}$); the Voros symbols at
$\varepsilon=0.1$ differ by nine orders of magnitude.

## Not implemented

- The pole at infinity is handled only implicitly, by clipping at the square.
- Cuts are radial (`radial_cuts`); paired cuts along $[a,b]$ with single-valued $\sqrt Q$ are not
  there yet — needed before putting sheet labels $(i,j)$ on walls.
- Walls of the vertical family ($\operatorname{Re}P=0$) are filtered out as anti-walls; one switch
  in `wall_curves`.
- Detour classes are taken with winding 1 only.
- Stokes matrices along a path (`stokes_matrices.py`) are not in this release.
- The matrix basis is the leading WKB term, not the Borel sum; Voros symbols use the leading term
  $\tfrac1\varepsilon\int\sqrt Q\,dz$ only.

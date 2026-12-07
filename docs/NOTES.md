# Implementation notes

Algorithm log of the library in `wkb/`. Usage is in the top-level README and in
`skills/wkb-stokes-graphs/SKILL.md`; the reference numbers of
`skills/wkb-stokes-graphs/reference.md` are reproduced by `wkb/check_reference.py`.

| file | contents |
|---|---|
| `stokes_wkb.py` | `rational`, `auto_box`, `trace` (drift), `stokes_graph`, `foliation`, `quick_plot`, `negate`, `period`, `branch_points`, `radial_cuts`, `phase_field` |
| `param_plane.py` | walls: `periods`, `field`, `wall_curves`, `wall_branch_points`, `auto_window` |
| `wkb_expr.py` | `qparse`: Q as a formula → (num, den), keeping pole multiplicities |
| `check_reference.py` | regression test (~30 s, `--fast` skips the wall maps) |

Differences from the previous version
- drift is orders of magnitude smaller (1e-9 instead of 1e-5): RK4 + Simpson per step, the ray start is corrected
  by Newton in the angle until Im w = 0 exactly, the step shrinks near poles.
- The wall field is the signed sin(2 arg P) of the wall factor (Re P^2 > 0) of minimal modulus,
  rather than the product over all of them: this shows walls on the real axis of real families (where
  several factors vanish at once), and anti-walls are excluded by construction.
- The window is the exact minimal enclosing circle (enumeration of 2- and 3-point circles for n ≤ 40).
- Arbiter tracer: a piece of wall is kept if a connection is found at the majority of check points.

Walls (param_plane.wall_curves), construction order
1. zero contour of the signed field on the grid, vertices are moved onto the wall by Newton; a shift greater than
   0.75 of a cell = a jump to a neighbouring wall, the curve is cut there; near nodes (closer than a cell)
   contour vertices are dropped — the grid cuts corners there;
2. check with the tracer along the whole curve (the tracing step adapts to the distance between
   turning points), the curve is cut where there is no connection;
3. continuation from the ends (predictor–corrector on the same period, step halving on failure,
   number of quadrature nodes by the distance to the nearest singularity) — carries branches to the nodes;
4. removal of duplicates: end segments lying parallel on another curve with the same P^2.
Map z^3+λz+1: at the node −1.89 the vertical (a pair of merging roots) passes through the node,
the real wall ends there, and the wall of the pair (r1,r2) goes around the node on the left at a distance of
0.007 (crossing the axis at −1.8966) and after going around becomes the wall of the pair (r1,r3) — checked
with the tracer with steps down to 3e-4. Demo: `python3 demo_walls.py "x**3 + lam*x + 1" --inset " -1.8899+0j"`.

Simple poles (1.11.2026): a simple pole is a branch point of √Q. The tracer no longer
stops a ray within the safety radius of a simple pole (this used to cut off genuine connections
passing nearby: for z^2+2z+λ+1/z the real wall falsely ended at −1.05); a ray hitting a
simple pole (within 2h) counts as a "zero — pole" connection, and their periods also take part in the wall search.

Interactive map: `python3 explore_walls.py out/<map>.pkl` (or a family formula — then
the walls are computed first). Click — the Stokes graph exactly at that λ, right click — at the nearest
wall point, `a` — add the anti-graph, `s` — save the window to PNG. Run locally (needs a matplotlib
window); without a window: `--lam 1+2j --save out.png`.

Map audit: `python3 audit_walls.py out/<map>.pkl` (the pkl is written by demo_walls.py) — symmetry
for real families, dangling ends (genuine end / covered by another curve / underdrawn),
stubs.

Periods along tracked paths (1.11.2026, evening). A period is the integral of √Q along a polyline between
branch points (simple zeros AND simple poles); on the end segments z = end + (node−end)v²
(smooth both at a zero and at a simple pole), adaptive Gauss–Legendre. Initial classes: the straight path
and detours around each nearby singularity on the left/right. A wall is tracked in ITS OWN class (track): the ends
of the polyline follow the branch points, the polyline moves away from approaching singularities, a step
at which a singularity would cross the path (non-zero winding of the loop "old path − new path")
is rejected. This replaced the earlier set of fixed bends that made walls break off.
Tracer (as in M. Bertola's Crittraj_with_poles): one critical trajectory leaves each simple pole.

Map construction, fixes from the same day
- the contour is cut at "hairpins" (turning back), at jumps and when the wall TANGENT
  (conj dP²/dλ) turns by more than ~25°: this catches a jump to another wall at an intersection (P² itself
  is useless — at the intersection of mirror walls on the real axis they are equal);
- curves are cut at corners (> 35°) away from nodes, so that a curve that turned onto a foreign wall at an
  intersection does not hide its free end;
- continuation merges only with a PARALLEL curve of the same wall (by distance to the polyline)
  and does not run along its own curve; a final continuation pass and joining of ends after all
  clean-ups;
- the tracer decides "the ray reached a zero/simple pole" EXACTLY: Im w(target) = Im w(start),
  w(target) = w(z) − ∫_target^z √Q (a miss at distance d gives ~d^{3/2} at a zero and ~d^{1/2} at a simple
  pole); the old criterion "closer than 2h" gave false "zero — pole" walls.

Check on five families (audit with audit_walls.py): z^3+λz+1,
z^4−λz^2+1, z^3+(1+i)z+λ, (z^2−λ)(z−1)/z^2, z^2+2z+λ+1/z — symmetry of the real families
1e-4…1e-8, no dangling ends (other than genuine ones and "hairpins" at triple points).
Time: 1–3.5 min per map at grid=160.

Completeness check (1.11.2026, night). At each grid node the signed field shows only the period
closest to real, and a wall running right next to another one could get lost. Therefore
`_runs_from_grid` stores ALL periods at the nodes, `_factor_seeds` looks for a sign change of Im P² for each
period separately (periods at neighbouring nodes are matched by continuity of P²), and `_recover_hidden`
checks with the tracer every seed not covered by the drawn curves and completes the wall
if there is a connection (`wall_curves(..., seeds_all=True)`, the default; the report lists hidden_walls,
rejected_seeds). On all eight maps hidden_walls = 0: everything discarded is a zero of a period without
a connection. Example z²+λ+i/z near λ ≈ −0.9: there, in a strip of width 0.05, three periods vanish — (z0,z1) and
(z1,z2) are walls (both drawn and almost merging in the picture), (z0,z2) in the middle is not a wall.
The "hook" was removed there too: free ends lose vertices without a connection and vertices that turn back.

Multivalued families and "excursions" (1.11.2026, evening). `wall_curves(..., bps=...)` accepts
custom landmarks (for families where the parameter enters through an eigenvalue, a root, etc. —
automatic resultants do not work there). New step `_prune_detours`: at sharp turns of the
curve, vertices and their neighbours are checked with the tracer, vertices without a connection are cut out (the contour could
wander onto the zero line of a neighbouring period that is not a wall and come back), pieces lying entirely
on other curves are dropped. Example: the Shapiro–Tater oscillator (arXiv 2203.16889)
in the t-plane — `st_family.py` (sheets by eigenvalues M_n(t), continuation from t = 0,
cuts are rays from the zeros of D_n outwards), `st_walls.py n k`.

Not yet restored: `stokes_matrices.py` (Stokes matrices on the lines and along a path,
`wkb_matrices`, `wkb_path_matrix`).

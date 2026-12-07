# wkb-stokes-graphs

Stokes graphs, saddle connections and wall maps of quadratic differentials $Q(z)\,dz^2$ for exact
WKB analysis of $\varepsilon^2\psi''=Q(z)\psi$ — a small Python library (numpy + matplotlib) and a
[Claude skill](https://docs.claude.com/en/docs/agents-and-tools/agent-skills/overview) that uses it.

![Stokes graphs](examples/gallery.png)

**What it draws**

- horizontal (constant-phase) trajectories $\operatorname{Im}\int\sqrt Q\,dz=\text{const}$ of a rational
  $Q$, the Stokes graph from the turning points, the anti-Stokes graph ($-Q$), saddle connections
  (red), zero–pole connections, branch cuts;
- **walls** in the plane of a complex parameter $\lambda$ of a family $Q(z;\lambda)$: values where a
  saddle connection appears ($\operatorname{Im}P=0$, $\operatorname{Re}P^2>0$ for a period
  $P=\int\sqrt Q\,dz$ between branch points), with the Stokes graphs at chosen points;
- **gray lines**: parameter values where the Boutroux curve degenerates (two turning points merge and
  the anti-Stokes graph has a saddle connection from the double zero).

![Walls of z^3 + λz + 1](examples/walls_cubic.png)

**Why the pictures can be trusted.** Trajectories are integrated as the arc-length flow
$dz/ds=\overline{\sqrt Q}/|\sqrt Q|$, for which $\operatorname{Im}w$ is an exact invariant; every
curve reports its `drift` $=\max|\operatorname{Im}w-\text{const}|$ (typically $10^{-9}$). A wall is
kept only where the tracer actually finds the saddle connection: vanishing of
$\operatorname{Im}P$ is treated as necessary, not sufficient. Periods are followed in their own
homotopy class as the parameter moves.

## Interactive gray-line map in the browser

**[dim-air.github.io/wkb-stokes-graphs](https://dim-air.github.io/wkb-stokes-graphs/)**: click a
point of the parameter plane, λ is found from the Boutroux condition and the anti-Stokes / Stokes
graph is drawn next to the map (cubic, quartic and sextic families; the library runs in the browser
through Pyodide). It is a demo of the `exact-wkb` skill below, and the skill can be downloaded
from the page as a zip. How it is built and redeployed: [`web/README.md`](web/README.md).

## Install

```bash
git clone https://github.com/dim-air/wkb-stokes-graphs
cd wkb-stokes-graphs
python3 -m pip install -r requirements.txt     # numpy, matplotlib
python3 wkb/check_reference.py --fast          # regression test, prints ALL PASS
```

## Use

```bash
cd wkb
python3 demo_walls.py "x**3 + lam*x + 1" --out out/cubic.png     # wall map + Stokes graphs (≈1.5 min)
python3 explore_walls.py out/cubic.pkl                           # interactive: click → Stokes graph at λ
python3 audit_walls.py out/cubic.pkl                             # symmetry, dangling ends
python3 gray_lines.py "x**4 + a*x**2 + 2*x + lam" --window -6 6 -6 6 --grid 60 --out out/gl/st
python3 explore_gray.py "x**4 + a*x**2 + 2*x + lam"                # interactive: click a → Boutroux λ → graph
```

```python
import stokes_wkb as sw, param_plane as pp
from wkb_expr import qparse

spec = sw.rational(*qparse("(x**2-1)/x**2"))          # zeros, poles and their orders
fig, ax, s = sw.quick_plot(spec["Q"], spec["zeros"], spec["poles"], spec["zero_orders"],
                           spec["pole_orders"], spec=spec, which="both", out="out/a.png")
print(s["n_saddles"], s["max_drift"])

fam = lambda l: qparse("x**3 + lam*x + 1", lam=l)
curves, rep = pp.wall_curves(fam, pp.auto_window(fam), grid=160)
```

Formulas use the variable `x`, the parameter `lam` (and `a` for gray lines); multiplication is
explicit (`2*x`). `python3 examples/gallery.py` redraws the picture at the top.

| module | contents |
|---|---|
| `wkb/stokes_wkb.py` | tracer, Stokes graphs, foliation, `quick_plot`, periods, cuts |
| `wkb/param_plane.py` | periods along tracked paths, wall curves, landmarks (resultants) |
| `wkb/wkb_expr.py` | `qparse`: formula → `(num, den)` keeping pole multiplicities |
| `wkb/gray_lines.py` | gray lines: where the Boutroux curve degenerates (genus drops) |
| `wkb/boutroux.py`, `wkb/explore_gray.py` | Boutroux condition solver; clickable gray-line map (click a → λ → anti-Stokes graph) |
| `wkb/demo_walls.py`, `explore_walls.py`, `audit_walls.py` | command-line tools |
| `wkb/st_family.py`, `st_walls.py` | a multivalued family: the Shapiro–Tater oscillator |

## Claude skill

`skills/exact-wkb` teaches Claude how to use the library (Stokes graphs, walls, gray lines):
the rules that make a graph correct, how walls are built and checked, and the Stokes-matrix
convention. Install it in Claude Code by linking the folder into your skills directory:

```bash
ln -s "$PWD/skills/exact-wkb" ~/.claude/skills/exact-wkb
```

In the Claude apps, download the zip from the [map page](https://dim-air.github.io/wkb-stokes-graphs/exact-wkb.zip)
(or zip the folder yourself) and upload it under *Customize → Skills → + → Create skill → Upload a skill*;
the skill then clones this repository for the code when it needs it.

![Gray lines of the quartic oscillator and the anti-Stokes graph at a clicked point](examples/boutroux_click.png)

## Notes and limitations

Implementation notes and the history of fixes are in [`docs/NOTES.md`](docs/NOTES.md); measured
accuracy and worked cases in [`docs/REFERENCE.md`](docs/REFERENCE.md).
Not included yet: Stokes matrices along a path, paired branch cuts, the vertical (Re P = 0) family
of walls, Borel-resummed bases.

The gray-line tool was written for the sextic oscillator studied in
[arXiv:2606.30357](https://arxiv.org/abs/2606.30357) (with Davide Guzzetti).

## License

MIT — see [LICENSE](LICENSE).

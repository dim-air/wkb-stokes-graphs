"""Render the Stokes-graph gallery used in the README.

    python3 examples/gallery.py            # writes examples/gallery.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "wkb"))
import stokes_wkb as sw                      # noqa: E402
from wkb_expr import qparse                  # noqa: E402

CASES = [
    ("x**3 - 1", "stokes", r"$Q=z^3-1$: Stokes graph"),
    ("x**4 - 5*x**2 + 4", "both", r"$Q=z^4-5z^2+4$: Stokes + anti-Stokes"),
    ("(x**2-1)/x**2", "stokes", r"$Q=(z^2-1)/z^2$: double pole"),
    ("x**2 + 2*x - 0.5 + 1/x", "stokes", r"$Q=z^2+2z-\frac{1}{2}+1/z$: simple pole"),
]

fig, axes = plt.subplots(2, 2, figsize=(11, 11))
for (expr, which, title), ax in zip(CASES, axes.ravel()):
    spec = sw.rational(*qparse(expr))
    _, _, s = sw.quick_plot(spec["Q"], spec["zeros"], spec["poles"], spec["zero_orders"],
                            spec["pole_orders"], spec=spec, which=which, ax=ax)
    ax.set_title(title, fontsize=12)
    print(f"{expr:28s} saddles={s.get('n_saddles')}  max_drift={s['max_drift']:.1e}")
fig.tight_layout()
out = os.path.join(HERE, "gallery.png")
fig.savefig(out, dpi=130)
print("wrote", out)

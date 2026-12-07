"""Wall map of a one-parameter family Q(z; lam) with illustrating Stokes graphs.

    python3 demo_walls.py "x**3 + lam*x + 1" --grid 160 --out out/walls_cubic.png

Left: walls in the lam-plane (black), branch points (red).  Right: Stokes graphs at a few lam:
points on different wall branches (a saddle connection appears, drawn in red) and one point off
the walls for comparison.
"""
import argparse, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import stokes_wkb as sw
import param_plane as pp
from wkb_expr import qparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expr")
    ap.add_argument("--grid", type=int, default=160)
    ap.add_argument("--out", default="out/walls.png")
    ap.add_argument("--off", type=complex, default=None, help="lam off the walls for comparison")
    ap.add_argument("--inset", type=complex, default=None, help="center of a zoom inset (e.g. a branch point)")
    ap.add_argument("--inset-hw", type=float, default=0.03, help="half-width of the zoom inset")
    ap.add_argument("--inset-pos", type=float, nargs=4, default=[0.24, 0.72, 0.26, 0.26],
                    help="inset position in axes fractions: x y w h")
    ap.add_argument("--samples", type=complex, nargs="*", default=None,
                    help="approximate lam on walls for the Stokes-graph insets (snapped to the nearest wall point)")
    a = ap.parse_args()
    fam = lambda l: qparse(a.expr, lam=l)
    t0 = time.time()
    win = pp.auto_window(fam)
    curves, rep = pp.wall_curves(fam, win, grid=a.grid)
    bps = pp.wall_branch_points(fam, labels=True)
    print(rep, f"{time.time()-t0:.0f}s")
    import pickle, os
    pickle.dump({"expr": a.expr, "curves": curves, "report": rep, "window": win},
                open(os.path.splitext(a.out)[0] + ".pkl", "wb"))

    # sample points on walls: given ones snapped to the nearest wall point, otherwise the middles of
    # the three longest curves in the upper half-plane
    allpts = np.concatenate(curves)[:, 0] + 1j * np.concatenate(curves)[:, 1]
    if a.samples:
        picks = [complex(allpts[np.argmin(np.abs(allpts - s0))]) for s0 in a.samples][:3]
    else:
        cand = sorted(curves, key=lambda c: -np.sum(np.hypot(*np.diff(c, axis=0).T)))
        picks = []
        for c in cand:
            z = complex(*c[len(c) // 2])
            if z.imag >= -1e-9 and all(abs(z - p) > 0.25 * (win[1] - win[0]) for p in picks):
                picks.append(z)
            if len(picks) == 3:
                break
    off = a.off if a.off is not None else complex(0.5 * (win[0] + win[1]) + 0.15 * (win[1] - win[0]),
                                                   0.05 * (win[3] - win[2]))
    samples = [(p, "on a wall") for p in picks] + [(off, "off the walls")]

    fig = plt.figure(figsize=(15, 8.2))
    axm = fig.add_axes([0.04, 0.08, 0.46, 0.84])
    for c in curves:
        axm.plot(c[:, 0], c[:, 1], color="#111111", lw=1.3)
    for b, lab in bps:
        axm.scatter([b.real], [b.imag], s=40, c="#c0392b", zorder=5)
        axm.annotate(f"{b.real:.4g}{b.imag:+.4g}i", (b.real, b.imag), textcoords="offset points",
                     xytext=(6, 6), fontsize=8, color="#c0392b")
    for k, (z, lab) in enumerate(samples):
        axm.scatter([z.real], [z.imag], s=60, marker="s", facecolors="none",
                    edgecolors="#1f5fbf" if lab == "on a wall" else "#888888", lw=1.4, zorder=6)
        axm.annotate("ABCD"[k], (z.real, z.imag), textcoords="offset points", xytext=(7, -12),
                     fontsize=11, color="#1f5fbf" if lab == "on a wall" else "#666666", weight="bold")
    axm.set_xlim(win[0], win[1]); axm.set_ylim(win[2], win[3]); axm.set_aspect("equal")
    if a.inset is not None:
        c0, hw = a.inset, a.inset_hw
        axi = axm.inset_axes(a.inset_pos)
        for c in curves:
            axi.plot(c[:, 0], c[:, 1], color="#111111", lw=1.1)
        for b, _l in bps:
            axi.scatter([b.real], [b.imag], s=22, c="#c0392b", zorder=5)
        axi.set_xlim(c0.real - hw, c0.real + hw); axi.set_ylim(c0.imag - hw, c0.imag + hw)
        axi.set_aspect("equal"); axi.tick_params(labelsize=6)
        axi.text(0.03, 0.97, f"zoom ×{(win[1]-win[0])/(2*hw):.0f}", transform=axi.transAxes, fontsize=7,
                 va="top", bbox=dict(fc="white", ec="none", alpha=0.8))
        axm.indicate_inset_zoom(axi, edgecolor="0.4")
    axm.set_xlabel(r"Re $\lambda$"); axm.set_ylabel(r"Im $\lambda$")
    axm.set_title(f"Walls of  Q = {a.expr.replace('**', '^').replace('*', '').replace('lam', 'λ').replace('x', 'z')}"
                  "   (red: branch points)", loc="left", fontsize=11)
    for k, (z, lab) in enumerate(samples):
        ax = fig.add_axes([0.53 + 0.235 * (k % 2), 0.53 - 0.45 * (k // 2), 0.21, 0.39])
        spec = sw.rational(*fam(z))
        _, _, s = sw.quick_plot(spec["Q"], spec["zeros"], spec["poles"], spec["zero_orders"], spec["pole_orders"],
                                spec=spec, ax=ax, n_seeds=60)
        npc = s.get("n_pole_connections") or 0
        conn = f"{s['n_saddles']} saddle" + (f" + {npc} to a simple pole" if npc else "")
        ax.set_title(f"{'ABCD'[k]}: λ = {z.real:.3f}{z.imag:+.3f}i  ({lab}, {conn})",
                     fontsize=8.5, loc="left")
        ax.set_xlabel(""); ax.set_ylabel(""); ax.tick_params(labelsize=7)
    fig.savefig(a.out, dpi=170, bbox_inches="tight")
    print("saved", a.out)


if __name__ == "__main__":
    main()

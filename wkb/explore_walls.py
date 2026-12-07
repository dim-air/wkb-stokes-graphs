"""Interactive wall map: click a point lam in the wall plane, its Stokes graph is drawn next to it.

    python3 explore_walls.py out/bcg/st_E0.pkl          # a map computed by demo_walls.py
    python3 explore_walls.py "x**3 + lam*x + 1"         # no pkl: the walls are computed first (minutes)

Mouse / keys in the window
    left click        Stokes graph at the clicked lam (exactly there)
    right click       the same, but lam is first snapped to the nearest wall point
    a                 toggle: Stokes graph only / Stokes + anti-Stokes (vertical) graph
    s                 save the current window as PNG next to the pkl (…_lam=<value>.png)
    zoom/pan tools of the toolbar work as usual (clicks are ignored while one is active)

The map is NOT recomputed on clicks; one Stokes graph takes ~1-2 s.
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import stokes_wkb as sw
import param_plane as pp
from wkb_expr import qparse


def load(arg, grid):
    if arg.endswith(".pkl") and os.path.exists(arg):
        D = pickle.load(open(arg, "rb"))
        return D["expr"], D["curves"], D["window"], os.path.splitext(arg)[0]
    expr = arg
    fam = lambda l: qparse(expr, lam=l)
    win = pp.auto_window(fam)
    print("computing walls (this takes a few minutes) ...", flush=True)
    curves, rep = pp.wall_curves(fam, win, grid=grid)
    base = os.path.join("out", "explore_" + "".join(ch if ch.isalnum() else "_" for ch in expr)[:40])
    os.makedirs("out", exist_ok=True)
    pickle.dump({"expr": expr, "curves": curves, "report": rep, "window": win}, open(base + ".pkl", "wb"))
    print("saved", base + ".pkl")
    return expr, curves, win, base


def pretty(expr):
    return expr.replace("**", "^").replace("*", "").replace("lam", "λ").replace("x", "z")


class Explorer:
    def __init__(self, expr, curves, win, base, n_seeds=60):
        self.expr, self.curves, self.win, self.base = expr, curves, win, base
        self.fam = lambda l: qparse(expr, lam=l)
        self.n_seeds = n_seeds
        self.which = "stokes"
        self.lam, self.snapped = None, False
        pts = np.concatenate(curves) if curves else np.zeros((0, 2))
        self.wallpts = pts[:, 0] + 1j * pts[:, 1]
        self.fig = plt.figure(figsize=(14, 7))
        self.axm = self.fig.add_axes([0.05, 0.08, 0.43, 0.84])
        self.axs = self.fig.add_axes([0.54, 0.08, 0.43, 0.84])
        for c in curves:
            self.axm.plot(c[:, 0], c[:, 1], color="#111111", lw=1.2)
        try:
            for b, lab in pp.wall_branch_points(self.fam, labels=True):
                self.axm.scatter([b.real], [b.imag], s=36, c="#c0392b", zorder=5)
        except Exception as e:                      # landmarks are decoration only
            print("branch points not computed:", e)
        self.axm.set_xlim(win[0], win[1]); self.axm.set_ylim(win[2], win[3]); self.axm.set_aspect("equal")
        self.axm.set_xlabel("Re λ"); self.axm.set_ylabel("Im λ")
        self.axm.set_title(f"Walls of Q = {pretty(expr)}   (click: Stokes graph; right click: on the nearest wall)",
                           fontsize=10, loc="left")
        self.marker, = self.axm.plot([], [], "s", ms=9, mfc="none", mec="#1f5fbf", mew=1.8, zorder=6)
        self.axs.text(0.5, 0.5, "click a point of the λ-plane", ha="center", va="center",
                      transform=self.axs.transAxes, color="0.5")
        self.axs.set_xticks([]); self.axs.set_yticks([])
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def toolbar_busy(self):
        tb = getattr(self.fig.canvas, "toolbar", None)
        return bool(tb is not None and getattr(tb, "mode", ""))

    def on_click(self, ev):
        if ev.inaxes is not self.axm or ev.xdata is None or self.toolbar_busy():
            return
        lam = complex(ev.xdata, ev.ydata)
        snapped = False
        if ev.button == 3 and len(self.wallpts):
            lam = complex(self.wallpts[np.argmin(np.abs(self.wallpts - lam))]); snapped = True
        self.show(lam, snapped)

    def on_key(self, ev):
        if ev.key == "a" and self.lam is not None:
            self.which = "both" if self.which == "stokes" else "stokes"
            self.show(self.lam, self.snapped)
        elif ev.key == "s" and self.lam is not None:
            out = f"{self.base}_lam={self.lam.real:+.4f}{self.lam.imag:+.4f}i.png"
            self.fig.savefig(out, dpi=150, bbox_inches="tight")
            print("saved", out)

    def show(self, lam, snapped=False):
        self.lam, self.snapped = lam, snapped
        self.marker.set_data([lam.real], [lam.imag])
        self.axs.clear()
        self.axs.text(0.5, 0.5, "computing ...", ha="center", va="center", transform=self.axs.transAxes)
        self.fig.canvas.draw_idle(); self.fig.canvas.flush_events()
        t0 = time.time()
        self.axs.clear()
        try:
            spec = sw.rational(*self.fam(lam))
            _, _, s = sw.quick_plot(spec["Q"], spec["zeros"], spec["poles"], spec["zero_orders"],
                                    spec["pole_orders"], spec=spec, ax=self.axs, n_seeds=self.n_seeds,
                                    which=self.which)
            npc = s.get("n_pole_connections") or 0
            conn = f"{s['n_saddles']} saddle connection(s)" + (f" + {npc} to a simple pole" if npc else "")
            d = np.min(np.abs(self.wallpts - lam)) if len(self.wallpts) else np.inf
            where = "snapped to a wall" if snapped else f"distance to the nearest wall {d:.3g}"
            self.axs.set_title(f"λ = {lam.real:.4f}{lam.imag:+.4f}i:  {conn}\n({where}; "
                               f"{'Stokes + anti-Stokes' if self.which == 'both' else 'Stokes graph'}, "
                               f"{time.time() - t0:.1f} s)", fontsize=9.5, loc="left")
            print(f"lam = {lam:.6f}: {conn}, max drift {s.get('max_drift', float('nan')):.1e}")
        except Exception as e:
            self.axs.text(0.5, 0.5, f"failed at λ = {lam:.4f}:\n{e}", ha="center", va="center",
                          transform=self.axs.transAxes, color="#c0392b")
            print("failed:", e)
        self.fig.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="pkl written by demo_walls.py, or a family expression in x and lam")
    ap.add_argument("--grid", type=int, default=160, help="grid for computing the walls (no pkl)")
    ap.add_argument("--seeds", type=int, default=60, help="number of foliation seeds in the Stokes graph")
    ap.add_argument("--lam", type=complex, default=None, help="show this lam at start (and with --save, exit)")
    ap.add_argument("--save", default=None, help="non-interactive: save the window with --lam to this PNG")
    a = ap.parse_args()
    if a.save:
        matplotlib.use("Agg")
    expr, curves, win, base = load(a.source, a.grid)
    ex = Explorer(expr, curves, win, base, n_seeds=a.seeds)
    if a.lam is not None:
        ex.show(a.lam)
    if a.save:
        ex.fig.savefig(a.save, dpi=130, bbox_inches="tight")
        print("saved", a.save)
        return
    if matplotlib.get_backend().lower() == "agg":
        sys.exit("no interactive matplotlib backend (run it on the Mac, not over ssh)")
    plt.show()


if __name__ == "__main__":
    main()

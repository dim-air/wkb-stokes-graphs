"""Interactive gray-line map: type a potential, the gray lines are computed; click a point a, lam is
found from the Boutroux condition (Re of every period of sqrt Q dz is zero), and the anti-Stokes /
Stokes graph of Q(z; a, lam) is drawn in a window next to the clicked point
(--layout side: map left, graph right).

    python3 explore_gray.py                                          # empty window, type Q below the map
    python3 explore_gray.py out/gl/quartic.pkl                       # a map written by gray_lines.py
    python3 explore_gray.py "x**4 + a*x**2 + 2*x + lam"              # computes the map first (window auto)
    python3 explore_gray.py "x**4 + a*x**2 + 2*x + lam" --window -6 6 -6 6 --grid 60
    python3 explore_gray.py out/gl/quartic.pkl --a 1+1j --save out/pt.png            # no window

Fields under the map (Enter in the Q field, or the Compute button, recomputes the gray lines)
    Q          formula in x, a, lam; lam must enter the numerator linearly, the denominator must not
               depend on a, lam (e.g. "x**4 + a*x**2 + 2*x + lam", "(x**4 + a*x**3 - lam*x + n**2)/(4*x**2)")
    a-window   "xmin xmax ymin ymax"; empty = auto (around the triple points); "view" = current zoom
    consts     "n=9 M=17.5 s2=1.4142135623730951" (complex allowed: m=5+0.5j)
    grid       seed grid of gray_lines (60 quick, 100 finer)
Maps are cached in out/gl/explore_<formula>.pkl (same formula, constants, window and grid -> no recompute).

Mouse / keys in the map
    left click     Boutroux lam at the clicked a
    right click    snap a to the nearest gray-line point and use its stored lam (double zero)
    m              multi-start search at the current a: all Boutroux solutions found; n cycles them
    n              next solution (after m)
    g              graph: anti-Stokes -> Stokes -> both -> anti-Stokes
    x / Esc        close the graph window (layout inset)
    s              save the window as PNG next to the map's pkl
Zoom/pan tools of the toolbar work as usual (clicks are ignored while one is active).
"""
import argparse
import os
import pickle
import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.lines
from matplotlib.widgets import TextBox, Button

import stokes_wkb as sw
import gray_lines as gl
import boutroux as bt

NAMES = {"anti": "anti-Stokes graph", "stokes": "Stokes graph", "both": "Stokes + anti-Stokes"}
CYCLE = {"anti": "stokes", "stokes": "both", "both": "anti"}
DEFAULT_Q = "x**4 + a*x**2 + 2*x + lam"

for _k, _v in (("keymap.save", "s"), ("keymap.grid", "g")):          # our keys, not matplotlib's
    try:
        plt.rcParams[_k] = [x for x in plt.rcParams[_k] if x != _v]
    except KeyError:
        pass


def parse_consts(text):
    out = {}
    for tok in text.replace(",", " ").split():
        k, v = tok.split("=")
        out[k.strip()] = complex(v.strip().replace("i", "j")) if v.strip() else 0j
    return out


def fmt_consts(consts):
    def f(v):
        v = complex(v)
        r = repr(v.real)                                  # exact round trip
        r = r[:-2] if r.endswith(".0") else r
        if v.imag == 0:
            return r
        i = repr(v.imag)
        return f"{r}{'' if i.startswith('-') else '+'}{i}j"
    return " ".join(f"{k}={f(v)}" for k, v in consts.items())


def auto_window(fam):
    lms = gl.Locus(fam).landmarks(None)
    if not lms:
        return (-6.0, 6.0, -6.0, 6.0)
    lm = np.array(lms)
    c = 0.5 * (lm.real.min() + lm.real.max()) + 0.5j * (lm.imag.min() + lm.imag.max())
    R = max(3.0, 2.5 * float(np.max(np.abs(lm - c))))
    return tuple(round(v, 2) for v in (c.real - R, c.real + R, c.imag - R, c.imag + R))   # short to type


def slug(expr, consts):
    import hashlib
    s = expr + ("_" + fmt_consts(consts) if consts else "")
    h = hashlib.md5(s.encode()).hexdigest()[:8]           # formula + constants, also when truncated
    return "".join(ch if ch.isalnum() else "_" for ch in s)[:50].strip("_") + "_" + h


def compute_map(expr, consts, window=None, grid=60, cache=True):
    """gray lines for (expr, consts); window None = auto.  Returns (curves, rep, base)."""
    fam = gl.family(expr, **consts)
    fam(0.3 + 0.1j, 0.2 - 0.3j)                                   # parse check before the long part
    win = tuple(float(x) for x in window) if window is not None else auto_window(fam)
    base = os.path.join("out", "gl", "explore_" + slug(expr, consts))
    if cache and os.path.exists(base + ".pkl"):
        D = pickle.load(open(base + ".pkl", "rb"))
        same_c = set(D.get("consts", {})) == set(consts) and all(
            abs(complex(D["consts"][k]) - complex(consts[k])) < 1e-14 for k in consts)
        if (D.get("expr") == expr and same_c and D["rep"].get("grid") == grid
                and np.allclose(D["rep"]["window"], win, rtol=0, atol=1e-4 * (1 + max(map(abs, win))))):
            print("cached", base + ".pkl")
            return D["curves"], D["rep"], base
    print(f"computing gray lines of {expr} {fmt_consts(consts)} in {np.round(win, 3).tolist()}, grid {grid} ...",
          flush=True)
    t0 = time.time()
    curves, rep = gl.gray_lines(fam, win, grid=grid, progress=True)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    pickle.dump(dict(curves=curves, rep=rep, expr=expr, consts=consts), open(base + ".pkl", "wb"))
    print(f"{rep['n_curves']} curves, {len(rep['free_ends'])} free ends, {time.time() - t0:.0f} s -> {base}.pkl")
    return curves, rep, base


class GrayExplorer:
    def __init__(self, n_seeds=60, which="anti", grid=60, layout="inset"):
        self.n_seeds, self.which, self.layout = n_seeds, which, layout
        self.expr, self.consts, self.curves, self.rep, self.base, self.fam = None, {}, [], None, None, None
        self.a, self.sols, self.k, self.snapped, self.prev_lam = None, [], 0, False, None
        self.gA = self.gL = np.zeros(0, complex); self.gC = np.zeros(0, int)
        self.axs, self.link = None, None

        if layout == "side":                       # map left, graph right
            self.fig = plt.figure(figsize=(14, 8))
            self.axm = self.fig.add_axes([0.05, 0.20, 0.43, 0.72])
            self.axs = self.fig.add_axes([0.54, 0.20, 0.43, 0.72])
            rows = dict(q=[0.07, 0.085, 0.41, 0.04], w=[0.10, 0.03, 0.14, 0.04], c=[0.29, 0.03, 0.22, 0.04],
                        g=[0.57, 0.03, 0.05, 0.04], go=[0.64, 0.03, 0.08, 0.04], st=(0.54, 0.095))
        else:                                      # one big map, the graph pops up next to the click
            self.fig = plt.figure(figsize=(10, 9.6))
            self.axm = self.fig.add_axes([0.08, 0.17, 0.86, 0.75])
            rows = dict(q=[0.09, 0.075, 0.85, 0.035], w=[0.14, 0.025, 0.20, 0.035], c=[0.43, 0.025, 0.25, 0.035],
                        g=[0.73, 0.025, 0.06, 0.035], go=[0.82, 0.025, 0.12, 0.035], st=(0.08, 0.125))
        self.marker = None
        box = lambda rect: self.fig.add_axes(rect)
        self.tb_q = TextBox(box(rows["q"]), "Q = ", initial=DEFAULT_Q)
        self.tb_w = TextBox(box(rows["w"]), "a-window ", initial="")
        self.tb_c = TextBox(box(rows["c"]), "consts ", initial="")
        self.tb_g = TextBox(box(rows["g"]), "grid ", initial=str(grid))
        self.bt_go = Button(box(rows["go"]), "Compute")
        self.status = self.fig.text(*rows["st"], "", fontsize=9, color="0.3", va="center")
        self.boxes = (self.tb_q, self.tb_w, self.tb_c, self.tb_g)
        self.tb_q.on_submit(lambda _t: self.recompute())
        self.bt_go.on_clicked(lambda _e: self.recompute())
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.empty_map("type Q below and press Enter / Compute")
        self.placeholder("click a point of the a-plane")

    # ------------------------------------------------------------------ map
    def flush(self):
        """really repaint now (draw_idle alone waits until the long computation is over)"""
        try:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            if matplotlib.get_backend().lower() != "agg":
                plt.pause(0.001)
        except Exception:
            pass

    def say(self, msg, color="0.3"):
        self.status.set_text(msg); self.status.set_color(color)
        self.flush()

    def empty_map(self, msg):
        self.axm.clear()
        self.axm.text(0.5, 0.5, msg, ha="center", va="center", transform=self.axm.transAxes, color="0.5")
        self.axm.set_xticks([]); self.axm.set_yticks([])
        self.marker = None

    # ------------------------------------------------------------------ the graph window
    def close_inset(self):
        if self.layout == "side":
            return
        for art in (self.axs, self.link, getattr(self, "frame", None)):
            if art is not None:
                art.remove()
        self.axs, self.link, self.frame = None, None, None

    def open_inset(self, a):
        """graph axes next to the clicked point (inset layout): opposite side of the map centre,
        clamped to the figure, linked to the point by a thin line"""
        if self.layout == "side":
            return
        self.close_inset()
        fx, fy = self.fig.transFigure.inverted().transform(self.axm.transData.transform((a.real, a.imag)))
        W, H = self.fig.get_size_inches()
        w = 0.42; h = w * W / H                    # square in inches
        gap = 0.025
        x0 = fx + gap if fx < 0.5 else fx - gap - w
        y0 = fy + gap if fy < 0.55 else fy - gap - h
        b = self.axm.get_position()                # keep it inside the map, off the axis labels
        x0 = min(max(x0, b.x0 + 0.005), b.x1 - w - 0.005); y0 = min(max(y0, b.y0 + 0.005), b.y1 - h - 0.005)
        # white card with a blue edge; the graph axes sit inside it with room for their tick labels
        self.frame = matplotlib.patches.Rectangle((x0, y0), w, h, transform=self.fig.transFigure,
                                                  fc="white", ec="#1f5fbf", lw=1.3, zorder=19)
        self.fig.add_artist(self.frame)
        mx, my = 0.040, 0.032 * W / H
        self.axs = self.fig.add_axes([x0 + mx, y0 + my, w - mx - 0.008, h - my - 0.008], zorder=20)
        self.axs.set_facecolor("white")
        cx = min(max(fx, x0), x0 + w); cy = min(max(fy, y0), y0 + h)       # nearest point of the card
        self.link = matplotlib.lines.Line2D([fx, cx], [fy, cy], transform=self.fig.transFigure,
                                            color="#1f5fbf", lw=0.9, zorder=19)
        self.fig.add_artist(self.link)

    def placeholder(self, msg, color="0.5"):
        if self.axs is None:                       # inset layout, nothing open: message in the status line
            if msg:
                self.say(msg, "0.3" if color == "0.5" else color)
            return
        self.axs.clear()
        self.axs.text(0.5, 0.5, msg, ha="center", va="center", transform=self.axs.transAxes, color=color)
        self.axs.set_xticks([]); self.axs.set_yticks([])
        self.flush()

    def set_field(self, tb, text):
        """set a TextBox without firing its submit (set_val would recompute)"""
        if tb.text != text:
            self._quiet = True
            try:
                tb.set_val(text)
            finally:
                self._quiet = False

    def set_map(self, expr, consts, curves, rep, base, fields=True):
        self.close_inset()
        self.expr, self.consts, self.curves, self.rep, self.base = expr, consts, curves, rep, base
        self.fam = gl.family(expr, **consts)
        A = [np.asarray(c["a"]) for c in curves]
        L = [np.asarray(c["lam"]) for c in curves]
        self.gA = np.concatenate(A) if A else np.zeros(0, complex)
        self.gL = np.concatenate(L) if L else np.zeros(0, complex)
        self.gC = np.concatenate([np.repeat(i, len(x)) for i, x in enumerate(A)]) if A else np.zeros(0, int)
        self.a, self.sols, self.k, self.prev_lam = None, [], 0, None
        self.axm.clear()
        gl.plot_gray(curves, rep["window"], ax=self.axm, landmarks=rep.get("landmarks", ()))
        self.axm.set_xlabel("Re a"); self.axm.set_ylabel("Im a")
        import textwrap
        cs = ("   " + " ".join(f"{k}={complex(v).real:g}" if complex(v).imag == 0 else f"{k}={complex(v):g}"
                               for k, v in consts.items())) if consts else ""
        head = "\n".join(textwrap.wrap(f"Q = {expr}{cs}", 85))
        self.axm.set_title(f"{head}\n{len(curves)} gray lines;  click: Boutroux λ;  "
                           "right click: on the gray line;  keys m n g s x", fontsize=9, loc="left")
        self.marker, = self.axm.plot([], [], "s", ms=9, mfc="none", mec="#1f5fbf", mew=1.8, zorder=6)
        if fields:                                          # fields show what is on the map
            self.set_field(self.tb_q, expr)
            self.set_field(self.tb_c, fmt_consts(consts))
            self.set_field(self.tb_g, str(rep.get("grid", "")))
            self.set_field(self.tb_w, " ".join(f"{float(v):.6g}" for v in rep["window"]))
        self.placeholder("click a point of the a-plane")
        fe = len(rep.get("free_ends", []))
        self.say(f"{len(curves)} gray lines" + (f", {fe} free ends (raise grid)" if fe else ""),
                 "#c0392b" if fe else "0.3")

    def recompute(self):
        if getattr(self, "_busy", False) or getattr(self, "_quiet", False):
            return
        self._busy = True
        try:
            expr = self.tb_q.text.strip()
            consts = parse_consts(self.tb_c.text)
            grid = int(self.tb_g.text.strip() or 60)
            wtxt = self.tb_w.text.strip().lower()
            if wtxt == "view" and self.rep is not None:
                x0, x1 = self.axm.get_xlim(); y0, y1 = self.axm.get_ylim()
                win = (x0, x1, y0, y1)
            elif wtxt and wtxt != "view":
                win = tuple(float(v) for v in wtxt.replace(",", " ").split())
                if len(win) != 4:
                    raise ValueError("a-window needs 4 numbers: xmin xmax ymin ymax")
            else:
                win = None
            self.close_inset()
            self.empty_map("computing gray lines ...\n(progress in the terminal; a quartic ~15-60 s, a sextic ~3-5 min)")
            self.placeholder("")
            self.say("computing gray lines ...", "#1f5fbf")
            curves, rep, base = compute_map(expr, consts, win, grid)
            self.set_map(expr, consts, curves, rep, base)
        except Exception as e:
            print("failed:", repr(e))
            self.say(f"failed: {e}", "#c0392b")
            if self.rep is not None:                       # keep the previous map and the typed fields
                self.set_map(self.expr, self.consts, self.curves, self.rep, self.base, fields=False)
                self.say(f"failed: {e}  (the map shown is the previous one)", "#c0392b")
            else:
                self.empty_map("type Q below and press Enter / Compute")
        finally:
            self._busy = False
            self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------ solving
    def warm_seeds(self, a):
        seeds = []
        if self.prev_lam is not None:
            seeds.append(self.prev_lam)
        if len(self.gA):                                   # nearest point of each of the 3 nearest lines
            d = np.abs(self.gA - a)
            for i in np.unique(self.gC[np.argsort(d)[:200]])[:3]:
                j = np.argmin(np.where(self.gC == i, d, np.inf))
                seeds.append(complex(self.gL[j]))
        return seeds

    def grid_seeds(self, a):
        lam_scale = np.max(np.abs(self.gL)) if len(self.gL) else 4.0
        n = max(5, int(round(np.sqrt(self.n_seeds))))
        return bt.default_seeds(R=max(2.0, 1.2 * lam_scale, abs(a) ** 2), n=n)

    def solve(self, a, multi=False):
        sols = [] if multi else bt.solve(self.fam, a, self.warm_seeds(a))[:1]
        if not sols:
            sols = bt.solve(self.fam, a, self.warm_seeds(a) + self.grid_seeds(a))
        if self.prev_lam is not None:
            sols.sort(key=lambda s: abs(s["lam"] - self.prev_lam))
        return sols

    # ------------------------------------------------------------------ events
    def typing(self):
        return any(getattr(b, "capturekeystrokes", False) for b in self.boxes)

    def toolbar_busy(self):
        tb = getattr(self.fig.canvas, "toolbar", None)
        return bool(tb is not None and getattr(tb, "mode", ""))

    def on_click(self, ev):
        if (ev.inaxes is not self.axm or ev.xdata is None or self.toolbar_busy() or self.fam is None
                or getattr(self, "_busy", False)):
            return
        a = complex(ev.xdata, ev.ydata)
        if ev.button == 3 and len(self.gA):
            j = int(np.argmin(np.abs(self.gA - a)))
            self.open_inset(complex(self.gA[j]))
            self.set_point(complex(self.gA[j]), [dict(lam=complex(self.gL[j]), rel=0.0)], snapped=True)
        else:
            self.compute(a)

    def on_key(self, ev):
        if self.a is None or self.typing():
            return
        if ev.key in ("x", "escape"):
            self.close_inset(); self.fig.canvas.draw_idle()
        elif ev.key in ("m", "n", "g") and self.axs is None:      # graph closed: reopen at the last point
            self.open_inset(self.a)
            self.compute(self.a, multi=ev.key == "m") if ev.key == "m" else self.draw()
        elif ev.key == "m":
            self.compute(self.a, multi=True)
        elif ev.key == "n" and len(self.sols) > 1:
            self.k = (self.k + 1) % len(self.sols)
            self.draw()
        elif ev.key == "g":
            self.which = CYCLE[self.which]
            self.draw()
        elif ev.key == "s":
            lam = self.sols[self.k]["lam"] if self.sols else 0
            out = f"{self.base}_a={self.a.real:+.4f}{self.a.imag:+.4f}i_lam={lam.real:+.4f}{lam.imag:+.4f}i.png"
            self.fig.savefig(out, dpi=150, bbox_inches="tight")
            print("saved", out)
            self.say("saved " + out)

    def compute(self, a, multi=False):
        self.open_inset(a)
        if self.marker is not None:
            self.marker.set_data([a.real], [a.imag])
        self.placeholder("solving the Boutroux condition ..." + (" (multi-start)" if multi else ""), "k")
        sols = self.solve(a, multi)
        self.set_point(a, sols, snapped=False)

    def set_point(self, a, sols, snapped):
        self.a, self.sols, self.k, self.snapped = a, sols, 0, snapped
        if self.marker is not None:
            self.marker.set_data([a.real], [a.imag])
        if sols:
            self.prev_lam = sols[0]["lam"]
        self.draw()

    def draw(self):
        a = self.a
        if not self.sols:
            self.placeholder(f"no Boutroux λ found at a = {a:.4f}\n(press m for a wider multi-start search)", "k")
            print(f"a = {a:.6f}: no Boutroux lam found")
            return
        s = self.sols[self.k]
        lam = s["lam"]
        self.placeholder("drawing ...", "k")
        t0 = time.time()
        self.axs.clear()
        try:
            spec = sw.rational(*self.fam(a, lam))
            _, _, st = sw.quick_plot(spec["Q"], spec["zeros"], spec["poles"], spec["zero_orders"],
                                     spec["pole_orders"], spec=spec, ax=self.axs, n_seeds=self.n_seeds,
                                     which=self.which)
            how = "snapped to a gray line (stored λ)" if self.snapped else \
                f"Boutroux, max|Re P| / |P| = {s['rel']:.0e}"
            nsol = f"solution {self.k + 1}/{len(self.sols)}; " if len(self.sols) > 1 else ""
            dbl = [(z, k) for z, k in zip(spec["zeros"], spec["zero_orders"]) if k >= 2]
            dname = {2: "double", 3: "triple"}
            dtxt = f"; {dname.get(dbl[0][1], 'multiple')} zero at {dbl[0][0]:.3f}" if dbl else ""
            fs = 9 if self.layout == "side" else 7.5
            if self.layout != "side":
                self.axs.tick_params(labelsize=7)
                self.axs.set_xlabel(""); self.axs.set_ylabel("")
            head = (f"a = {a.real:.4f}{a.imag:+.4f}i,  λ = {lam.real:.5f}{lam.imag:+.5f}i\n"
                               f"{nsol}{how}{dtxt}\n{NAMES[self.which]}: {st['n_saddles']} saddle connection(s), "
                    f"drift {st.get('max_drift', float('nan')):.0e}, {time.time() - t0:.1f} s")
            if self.layout == "side":
                self.axs.set_title(head, fontsize=fs, loc="left")
            else:                                  # header inside the graph window
                self.axs.text(0.01, 0.99, head, transform=self.axs.transAxes, fontsize=fs, va="top",
                              ha="left", zorder=30,
                              bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="none", alpha=0.85))
            print(f"a = {a:.6f}  lam = {lam:.8f}  rel {s['rel']:.1e}  {NAMES[self.which]}: "
                  f"{st['n_saddles']} saddles, drift {st.get('max_drift', float('nan')):.1e}"
                  + (f"  [{len(self.sols)} solutions]" if len(self.sols) > 1 else ""))
        except Exception as e:
            self.placeholder(f"failed at a = {a:.4f}, λ = {lam:.4f}:\n{e}", "#c0392b")
            print("failed:", e)
        self.fig.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default=None,
                    help="pkl written by gray_lines.py, or a family expression in x, a, lam (optional)")
    ap.add_argument("--window", nargs=4, type=float, help="a-window (default: auto)")
    ap.add_argument("--grid", type=int, default=60, help="seed grid for computing gray lines")
    ap.add_argument("--const", nargs="*", default=[], help="name=value (complex ok)")
    ap.add_argument("--seeds", type=int, default=60, help="foliation seeds in the graph")
    ap.add_argument("--which", default="anti", choices=["anti", "stokes", "both"])
    ap.add_argument("--layout", default="inset", choices=["inset", "side"],
                    help="inset: graph pops up next to the click (default); side: map left, graph right")
    ap.add_argument("--a", type=complex, default=None, help="show this a at start (with --save: and exit)")
    ap.add_argument("--multi", action="store_true", help="with --a: multi-start search")
    ap.add_argument("--save", default=None, help="non-interactive: save the window with --a to this PNG")
    args = ap.parse_args()
    if args.save:
        matplotlib.use("Agg")
    ex = GrayExplorer(n_seeds=args.seeds, which=args.which, grid=args.grid, layout=args.layout)
    src = args.source
    if src and src.endswith(".pkl") and os.path.exists(src):
        D = pickle.load(open(src, "rb"))
        ex.set_map(D["expr"], D.get("consts", {}), D["curves"], D["rep"], os.path.splitext(src)[0])
    elif src:
        consts = {k: complex(v) for k, v in (s.split("=") for s in args.const)}
        ex.set_map(src, consts, *compute_map(src, consts, args.window, args.grid))
    elif not args.save:                                   # no map given: start the default one at once
        timer = ex.fig.canvas.new_timer(interval=300)
        timer.single_shot = True
        timer.add_callback(ex.recompute)
        timer.start()
        ex._timer = timer
    if args.a is not None:
        if ex.fam is None:
            raise SystemExit("--a needs a map (pkl or formula)")
        ex.compute(args.a, multi=args.multi)
    if args.save:
        if args.a is None:
            raise SystemExit("--save needs --a")
        ex.fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()

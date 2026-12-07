"""Regression test: the reconstructed tracer must reproduce the measured numbers of reference.md.
Run:  python3 check_reference.py        (~3 min; add --fast to skip the wall maps)"""
import itertools, sys, time
import numpy as np
import stokes_wkb as sw
import param_plane as pp
from wkb_expr import qparse

ok = True
def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + ("   " + info if info else ""))

# --- tracer: window, saddle connections, drift (reference table)
for q, saf, c_ref, R_ref, n_ref in [("x", None, 0, 1.5, 0), ("x**3 - 1", None, 0, 1.6, 1),
                                    ("x**4 - 5*x**2 + 4", None, 0, 3.2, 1), ("(x**2-1)/x**2", 0.05, 0, 1.6, 2),
                                    ("(x**2 - x + 0.2)/(x**2*(x-1)**2)", None, 0.5, 1.5, 0)]:
    spec = sw.rational(*qparse(q))
    c, R = sw.auto_box(spec["zeros"] + spec["poles"])
    cs = sw.stokes_graph(spec["Q"], spec["zeros"], spec["poles"], spec["zero_orders"], spec["pole_orders"],
                         h=0.005, R=R, center=c, safety=saf, num=spec["num"], den=spec["den"])
    ns = sum(t["stop"] == "zero" for t in cs) // 2
    dr = max(t["drift"] for t in cs)
    check(f"graph {q}", abs(c - c_ref) < 1e-6 and abs(R - R_ref) < 1e-6 and ns == n_ref and dr < 1e-5,
          f"center {c:.3g}, R {R:.3g}, saddles {ns}, drift {dr:.1e}")

# --- periods
P = sw.period([1, 0, -1], [1], -1, 1)
check("period z^2-1: P^2 = -pi^2/4", abs(P * P + np.pi ** 2 / 4) < 1e-12, f"{P*P:.15f}")
spec = sw.rational([1, 0, 0, -1]); z = spec["zeros"]
ims = sorted(abs(sw.period(spec["num"], spec["den"], z[i], z[j]).imag) for i, j in itertools.combinations(range(3), 2))
check("periods z^3-1: Im P = 0, 1.2619, 1.2619", ims[0] < 1e-12 and abs(ims[1] - 1.2619) < 1e-4 and abs(ims[2] - 1.2619) < 1e-4,
      str(np.round(ims, 4)))
spec = sw.rational([1, 0, -5, 0, 4]); z = spec["zeros"]
ims = [abs(sw.period(spec["num"], spec["den"], z[i], z[i + 1]).imag) for i in range(3)]
check("periods z^4-5z^2+4: Im P = 1.1615, 0, 1.1615", abs(ims[0] - 1.1615) < 1e-4 and ims[1] < 1e-12 and abs(ims[2] - 1.1615) < 1e-4,
      str(np.round(ims, 4)))

# --- landmarks of wall graphs
for e, ref in [("x**3 + lam*x + 1", [-1.88988, 0.94494 + 1.63668j, 0.94494 - 1.63668j]), ("x**4 - lam*x**2 + 1", [2, -2]),
               ("x**3 - lam", [0]), ("(x**2 - lam)/x**2", [0]), ("(x**2 - x + lam)/(x**2*(x-1)**2)", [0, 0.25]),
               ("(x**2-1)/(x**2-lam)", [0, 1])]:
    bp = pp.wall_branch_points(lambda l, e=e: qparse(e, lam=l))
    good = len(bp) == len(ref) and all(min(abs(b - r) for b in bp) < 1e-4 for r in ref)
    check(f"landmarks {e}", good, str([complex(np.round(b, 5)) for b in bp]))

if "--fast" not in sys.argv:
    win = pp.auto_window(lambda l: qparse("x**3 - lam", lam=l))
    cur, rep = pp.wall_curves(lambda l: qparse("x**3 - lam", lam=l), win, grid=50)
    pts = np.concatenate(cur); pts = pts[np.hypot(*pts.T) > 1e-9]          # the node itself has no angle
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) % 360
    dev = np.max(np.abs(((ang + 36) % 72) - 36))
    dirs = sorted(set(int(round(a / 72)) % 5 for a in ang))
    check("walls z^3-lam: rays at multiples of 72 deg", dirs == [0, 1, 2, 3, 4] and dev < 1e-6,
          f"directions {[72*d for d in dirs]}, deviation {dev:.1e} deg")
    cur, rep = pp.wall_curves(lambda l: qparse("(x**2 - lam)/x**2", lam=l), (-1, 1, -1, 1), grid=50)
    pts = np.concatenate(cur)
    check("walls (z^2-lam)/z^2: the half-axis lam >= 0", np.max(np.abs(pts[:, 1])) < 1e-10 and pts[:, 0].min() > -1e-12,
          f"max |Im| {np.max(np.abs(pts[:,1])):.1e}")
    fam = lambda l: qparse("x**3 + lam*x + 1", lam=l)
    check("z^3+lam z+1: saddle at lam=-2.6 (real wall)", pp._has_saddle(fam, -2.6))
    check("z^3+lam z+1: NO saddle at -2.6+-0.9i (Im P ~ 0 but not sufficient)",
          not pp._has_saddle(fam, -2.6 + 0.9j) and not pp._has_saddle(fam, -2.6 - 0.9j))
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)

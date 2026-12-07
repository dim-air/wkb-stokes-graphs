"""Thin layer between the web page (Pyodide, in a Web Worker) and the WKB library.

No numerics here: lam comes from boutroux.solve with the seeds of explore_gray.py
(warm_seeds / grid_seeds / solve), the curves from stokes_wkb.foliation / stokes_graph with the
parameters of stokes_wkb.quick_plot (the same calls, without matplotlib).

    set_map(map_json)                          -> load a family (expr, consts, gray lines for seeds)
    boutroux(a_re, a_im, prev_re, prev_im)     -> JSON {ok, lam, rel, n_sol, ms}
    graph(a_re, a_im, lam_re, lam_im, which)   -> JSON with polylines, zeros, poles, box, n_saddles, max_drift
"""
import json
import time

import numpy as np

import stokes_wkb as sw
import boutroux as bt
from wkb_expr import qparse

N_SEEDS = 60          # explore_gray.py --seeds default (foliation seeds and size of the lam seed grid)
H = 0.005             # quick_plot defaults
FOL_H = 2 * H

_S = dict(expr=None, consts={}, fam=None, gA=np.zeros(0, complex), gL=np.zeros(0, complex), gC=np.zeros(0, int))


def _c(v):
    return complex(v[0], v[1]) if isinstance(v, (list, tuple)) else complex(v)


def set_map(map_json):
    D = json.loads(map_json)
    expr, consts = D["expr"], {k: _c(v) for k, v in D["consts"].items()}
    A, L = [], []
    for cv in D["curves"]:
        A.append(np.array(cv["a"][0]) + 1j * np.array(cv["a"][1]))
        L.append(np.array(cv["lam"][0]) + 1j * np.array(cv["lam"][1]))
    _S.update(expr=expr, consts=consts, fam=lambda a, lam: qparse(expr, var="x", a=a, lam=lam, **consts),
              gA=np.concatenate(A) if A else np.zeros(0, complex),
              gL=np.concatenate(L) if L else np.zeros(0, complex),
              gC=np.concatenate([np.repeat(i, len(x)) for i, x in enumerate(A)]) if A else np.zeros(0, int))
    return len(A)


# ---------------------------------------------------------------- seeds: as in explore_gray.GrayExplorer
def warm_seeds(a, prev_lam):
    seeds = []
    if prev_lam is not None:
        seeds.append(prev_lam)
    gA, gL, gC = _S["gA"], _S["gL"], _S["gC"]
    if len(gA):                                        # nearest point of each of the 3 nearest lines
        d = np.abs(gA - a)
        for i in np.unique(gC[np.argsort(d)[:200]])[:3]:
            j = np.argmin(np.where(gC == i, d, np.inf))
            seeds.append(complex(gL[j]))
    return seeds


def grid_seeds(a):
    gL = _S["gL"]
    lam_scale = np.max(np.abs(gL)) if len(gL) else 4.0
    n = max(5, int(round(np.sqrt(N_SEEDS))))
    return bt.default_seeds(R=max(2.0, 1.2 * lam_scale, abs(a) ** 2), n=n)


def boutroux(a_re, a_im, prev_re=None, prev_im=None):
    """Boutroux lam at a; seeds as in explore_gray.solve (multi=False): lam of the previous click and
    the nearest points of the 3 nearest gray lines, then the grid if that fails"""
    t0 = time.time()
    a = complex(a_re, a_im)
    prev_lam = None if prev_re is None else complex(prev_re, prev_im)
    fam = _S["fam"]
    sols = bt.solve(fam, a, warm_seeds(a, prev_lam))[:1]
    if not sols:
        sols = bt.solve(fam, a, warm_seeds(a, prev_lam) + grid_seeds(a))
    if prev_lam is not None:
        sols.sort(key=lambda s: abs(s["lam"] - prev_lam))
    ms = 1000 * (time.time() - t0)
    if not sols:
        return json.dumps(dict(ok=False, ms=ms))
    s = sols[0]
    return json.dumps(dict(ok=True, lam=[s["lam"].real, s["lam"].imag], rel=s["rel"], n_sol=len(sols), ms=ms))


def residual(a_re, a_im, lam_re, lam_im):
    """max|Re P| / (1 + max|P|) at (a, lam), as boutroux.newton reports it (for the snapped points)"""
    a, lam = complex(a_re, a_im), complex(lam_re, lam_im)
    num, den = _S["fam"](a, lam)
    Z = bt._simple_zeros(num, den)
    if len(Z) < 2:
        return 0.0
    P = bt._periods(num, den, Z, [(i, j) for i in range(len(Z)) for j in range(i + 1, len(Z))])
    return float(np.max(np.abs(P.real)) / (1 + np.max(np.abs(P))))


# ---------------------------------------------------------------- graph: the computations of quick_plot
def _poly(p, nd=5, step=0.0):
    """[Re...], [Im...]; points closer than `step` to the last kept one are dropped (display only)"""
    p = np.asarray(p, dtype=complex)
    if step > 0 and len(p) > 2:
        keep, last = [0], p[0]
        for i in range(1, len(p) - 1):
            if abs(p[i] - last) >= step:
                keep.append(i); last = p[i]
        keep.append(len(p) - 1)
        p = p[keep]
    return [np.round(p.real, nd).tolist(), np.round(p.imag, nd).tolist()]


def graph(a_re, a_im, lam_re, lam_im, which="anti"):
    t0 = time.time()
    a, lam = complex(a_re, a_im), complex(lam_re, lam_im)
    spec = sw.rational(*_S["fam"](a, lam))
    Q, num, den = spec["Q"], spec["num"], spec["den"]
    zeros, poles = list(spec["zeros"]), list(spec["poles"])
    zero_orders, pole_orders = list(spec["zero_orders"]), list(spec["pole_orders"])
    center, R = sw.auto_box(zeros + poles)
    safety = sw.default_safety(pole_orders)
    out = dict(which=which, center=[center.real, center.imag], R=R, foliation=[], layers=[])
    px = R / 800                                  # ~ a pixel of the drawing: polyline thinning
    drifts = []
    variants = []
    if which in ("stokes", "both"):
        variants.append(("stokes", Q, np.asarray(num)))
    if which in ("anti", "both"):
        variants.append(("anti", lambda z: -Q(z), -np.asarray(num)))
    for kind, QQ, nn in variants:
        if which != "both" or kind == "stokes":
            fol = sw.foliation(QQ, zeros, poles, pole_orders, R=R, center=center, h=FOL_H, n_seeds=N_SEEDS,
                               safety=safety)
            out["foliation"] = [_poly(tr["pts"], 4, 2 * px) for tr in fol]
        cs = sw.stokes_graph(QQ, zeros, poles, zero_orders, pole_orders, h=H, R=R, center=center,
                             safety=safety, num=nn, den=den) if zeros else []
        lines = []
        for tr in cs:
            lines.append(dict(p=_poly(tr["pts"], 5, px), saddle=tr["stop"] in ("zero", "spole")))
            drifts.append(tr["drift"])
        from_zero = [tr for tr in cs if not isinstance(tr.get("start"), tuple)]
        out["layers"].append(dict(kind=kind, curves=lines,
                                  n_saddles=sum(tr["stop"] == "zero" for tr in from_zero) // 2,
                                  n_pole_connections=sum(tr["stop"] == "spole" for tr in from_zero)))
    first = out["layers"][0]                      # quick_plot: n_saddles of the Stokes graph if drawn
    out["n_saddles"] = first["n_saddles"]
    out["n_pole_connections"] = first["n_pole_connections"]
    out["max_drift"] = max(drifts) if drifts else 0.0
    out["zeros"] = _poly(zeros, 10)
    out["zero_orders"] = zero_orders
    out["poles"] = _poly(poles, 10)
    dbl = [z for z, k in zip(zeros, zero_orders) if k >= 2]
    out["double_zero"] = [dbl[0].real, dbl[0].imag] if dbl else None
    out["ms"] = 1000 * (time.time() - t0)
    return json.dumps(out)

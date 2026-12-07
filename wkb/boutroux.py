"""Boutroux condition for a family Q(z; a, lam) = N(z; a, lam) / D(z):
for given a, find lam such that every period of sqrt(Q) dz has zero real part,
    Re int_{e_i}^{e_j} sqrt(Q) dz = 0   for all pairs of simple zeros e_i, e_j
(2 * int_{e_i}^{e_j} is a closed cycle; with real residues the path class does not matter).
This is the convention of gray_lines.py: anti-Stokes graph Re int sqrt Q = const.

    solve(fam, a, seeds)  ->  list of dicts(lam, zeros, resid, rel)   (distinct solutions)

Gauss-Newton in lam (2 real unknowns, one equation per pair of simple zeros, least squares);
P(lam) is holomorphic up to sign, so dP/dlam is one complex finite difference.
The zeros are tracked between iterations by nearest matching, signs of P by continuity.
"""
import numpy as np

import stokes_wkb as sw


def _simple_zeros(num, den):
    spec = sw.rational(num, den)
    return np.array([z for z, k in zip(spec["zeros"], spec["zero_orders"]) if k == 1], dtype=complex)


def _match(old, new):
    """reorder `new` to follow `old` (greedy nearest); None if counts differ"""
    if len(old) != len(new):
        return None
    new, out = list(new), []
    for z in old:
        k = int(np.argmin([abs(z - w) for w in new]))
        out.append(new.pop(k))
    return np.array(out)


def _periods(num, den, Z, pairs, ref=None):
    P = np.array([sw.period(num, den, Z[i], Z[j]) for i, j in pairs], dtype=complex)
    if ref is not None:                      # sign by continuity
        flip = np.abs(P + ref) < np.abs(P - ref)
        P[flip] *= -1
    return P


def newton(fam, a, lam0, iters=40, tol=1e-11, h=1e-6):
    lam = complex(lam0)
    num, den = fam(a, lam)
    Z = _simple_zeros(num, den)
    if len(Z) < 2:
        return None
    pairs = [(i, j) for i in range(len(Z)) for j in range(i + 1, len(Z))]
    P = _periods(num, den, Z, pairs)
    for _ in range(iters):
        scale = 1 + np.max(np.abs(P))
        F = P.real
        if np.max(np.abs(F)) < tol * scale:
            break
        n1, d1 = fam(a, lam + h)
        Z1 = _match(Z, _simple_zeros(n1, d1))
        if Z1 is None:
            return None
        D = (_periods(n1, d1, Z1, pairs, ref=P) - P) / h       # dP/dlam
        J = np.column_stack([D.real, -D.imag])                  # d Re P / d(Re lam, Im lam)
        dx, *_ = np.linalg.lstsq(J, -F, rcond=None)
        step = complex(dx[0], dx[1])
        cap = 0.3 * (1 + abs(lam))
        if abs(step) > cap:
            step *= cap / abs(step)
        ok = False
        for _ls in range(12):                                   # damped step
            lt = lam + step
            nt, dt = fam(a, lt)
            Zt = _match(Z, _simple_zeros(nt, dt))
            if Zt is not None:
                Pt = _periods(nt, dt, Zt, pairs, ref=P)
                if np.linalg.norm(Pt.real) < np.linalg.norm(F) * (1 - 1e-4) or abs(step) < 1e-13:
                    ok = True
                    break
            step *= 0.5
        if not ok:
            break
        lam, Z, P = lt, Zt, Pt
    scale = 1 + np.max(np.abs(P))
    return dict(lam=lam, zeros=Z, resid=float(np.max(np.abs(P.real))), rel=float(np.max(np.abs(P.real)) / scale),
                periods=P)


def solve(fam, a, seeds, tol_rel=1e-8, merge=1e-6):
    sols = []
    for s in seeds:
        try:
            r = newton(fam, a, s)
        except Exception:
            r = None
        if r is None or not np.isfinite(r["lam"]) or r["rel"] > tol_rel:
            continue
        if any(abs(r["lam"] - q["lam"]) < merge * (1 + abs(q["lam"])) for q in sols):
            continue
        sols.append(r)
    return sols


def default_seeds(center=0j, R=4.0, n=7, extra=()):
    xs = np.linspace(-R, R, n)
    grid = [center + complex(x, y) for x in xs for y in xs]
    return list(extra) + grid

"""Gray lines (genus-change lines of the Boutroux curve) in the plane of a parameter a.

Family
    Q(z; a, lam) = num(z; a, lam) / den(z),     lam enters num LINEARLY (accessory / spectral
                                                 parameter), den does not depend on a, lam.
    fam = lambda a, lam: (num, den)              # highest power first, as in wkb_expr.qparse
    fam = family("x**4 + a*x**2 + 2*x + lam")    # the same from a formula (x, a, lam, constants)

Gray line = the set of a for which, for some lam,
    (i)  num has a DOUBLE zero c (two turning points coincide: the genus drops), and
    (ii) the anti-Stokes graph (horizontal trajectories of -Q dz^2, Re int sqrt Q = const) has a
         saddle connection from c to another zero d,
i.e. Re int_c^d sqrt(Q) dz = 0 along the class of that trajectory (the period that survives the
degeneration is 2 int_c^d; the vanishing cycle around the merged pair is zero).  For genus-1
families (one accessory parameter lam) this is one real condition on the complex curve
{disc_z num = 0}, hence real curves in the a-plane.  These are the boundaries of the regions of the
Boutroux map (Boutroux-Bertola-Grava-type boundaries); dual to the walls (Stokes, Im P = 0) of
param_plane.wall_curves under Q -> -Q.

Why not param_plane.wall_curves directly: the walls there are periods between BRANCH POINTS of a
smooth family Q(z; lam); here the condition lives on the discriminant locus, with lam(a) multivalued
and one end of the period at a double zero (not a branch point).

Algorithm
  1. Discriminant locus.  num = N0(z;a) + lam N1(z;a); eliminating lam from num(c) = num'(c) = 0:
         G(a, c) = N0(c) N1'(c) - N0'(c) N1(c) = 0,      lam = -N0(c)/N1(c).
     G is an exact bivariate polynomial (coefficients of num in z recovered as polynomials in a by
     FFT on a circle, then polynomial products), so for every a the double points are the roots
     c of G(a, .) -- all sheets at once, no continuation of lam needed.
  2. Seeds on a grid in a: for every double point c and every other zero d, periods int_c^d
     along the straight path and the two detours around every nearby singularity; the real parts
     of the residue loops around even-order poles (incl. infinity) give the admissible shifts
     (nonzero only for complex residues, e.g. complex m).  Sign changes of Re I - s along grid
     edges (candidates matched by continuity of c, d and I) are seeds.
  3. Every seed: Newton onto Re I = s IN THE TRACKED PATH CLASS, then the tracer (rays from the
     double zero c of -Q) decides: a ray must end exactly at d.  The class of that ray replaces
     the seed class (then the target is exactly 0: along a trajectory Re w is constant).
  4. Continuation (predictor-corrector, tangent i*conj(dI/da)) in the class of the ray; the path is
     followed with param_plane's homotopy check (a singularity crossing it stops the step), the
     connection is re-checked by the tracer every few steps and the path refreshed from the ray; the
     place where the connection is lost is located by bisection.  Stops at the window edge, at
     landmarks (triple zeros), on closing, or on merging into an already found curve of the same
     double point and end.
  5. Free ends (not at the edge / landmark / merge) are restarted: all connections from c at that
     point are traced and continued if not yet covered.

    curves, rep = gray_lines(fam, window=(x0, x1, y0, y1), grid=120)
    curves: list of dict(a, c, d, lam, ends) ; rep: counts, free ends
    plot_gray(curves, window, ax=ax, landmarks=rep["landmarks"])

CLI:  python3 gray_lines.py "x**4 + a*x**2 + 2*x + lam" --window -6 6 -6 6 --grid 120 --out out/gl/st
"""
import argparse
import cmath
import math
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stokes_wkb as sw            # noqa: E402
import param_plane as pp           # noqa: E402
from wkb_expr import qparse        # noqa: E402


# ============================================================================ the family

def family(expr, **consts):
    """formula in x, a, lam (+ named constants) -> fam(a, lam) = (num, den)"""
    return lambda a, lam: qparse(expr, var="x", a=a, lam=lam, **consts)


def _pad(c, d):
    c = np.asarray(c, complex)
    return np.concatenate([np.zeros(max(0, d + 1 - len(c)), complex), c])[-(d + 1):]


def _conv2(A, B):
    out = np.zeros((A.shape[0] + B.shape[0] - 1, A.shape[1] + B.shape[1] - 1), complex)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if A[i, j] != 0:
                out[i:i + B.shape[0], j:j + B.shape[1]] += A[i, j] * B
    return out


def _dz(A):
    """d/dz of a low-first bivariate array A[i (power of a), j (power of z)]"""
    if A.shape[1] == 1:
        return np.zeros_like(A)
    return A[:, 1:] * np.arange(1, A.shape[1])[None, :]


class Locus:
    """num = N0 + lam N1 as exact bivariate polynomials; double points of num for given a."""

    def __init__(self, fam):
        self.fam = fam
        a0 = 0.37 + 0.21j
        n0, d0 = fam(a0, 0.0)
        self.den = np.trim_zeros(np.asarray(d0, complex), "f")
        for a in (1.3 - 0.4j, -0.8 + 1.1j):
            if not np.allclose(_pad(fam(a, 0.7)[1], len(self.den) - 1), self.den):
                raise ValueError("den must not depend on a, lam")
        dz = max(len(np.trim_zeros(np.asarray(fam(a, l)[0], complex), "f")) - 1
                 for a in (a0, 1.7 - 0.9j, -2.1 + 0.3j) for l in (0.0, 1.0, -1.3 + 0.8j))
        self.dz = dz
        N = lambda a, l: _pad(fam(a, l)[0], dz)
        # linearity in lam
        for a in (a0, -1.1 + 0.6j):
            if not np.allclose(N(a, 2.0) - N(a, 0.0), 2 * (N(a, 1.0) - N(a, 0.0)), atol=1e-9):
                raise ValueError("num must be linear in lam")
        polys0, polys1 = [], []
        for k in range(dz + 1):                      # k: index highest first
            for store, f in ((polys0, lambda a: N(a, 0.0)[k]),
                             (polys1, lambda a: N(a, 1.0)[k] - N(a, 0.0)[k])):
                p = None
                if all(abs(f(z)) < 1e-14 for z in (0.3 + 0.2j, -1.1 + 0.7j, 2.0 - 1.3j)):
                    store.append(np.array([0j])); continue
                for rad in (1.0, 4.0, 0.25):
                    p = pp._recover_poly(f, radius=rad)
                    if p is not None:
                        break
                if p is None:
                    raise ValueError("coefficients of num must be polynomial in a")
                store.append(p[::-1])                # low first in a
        da = max(len(p) for p in polys0 + polys1) - 1
        self.da = da
        # low-first arrays [i: a^i, j: z^j]
        self.N0 = np.zeros((da + 1, dz + 1), complex); self.N1 = np.zeros((da + 1, dz + 1), complex)
        for k in range(dz + 1):
            j = dz - k
            self.N0[:len(polys0[k]), j] = polys0[k]; self.N1[:len(polys1[k]), j] = polys1[k]
        self.N0[abs(self.N0) < 1e-12 * max(1, abs(self.N0).max())] = 0
        self.N1[abs(self.N1) < 1e-12 * max(1, abs(self.N1).max())] = 0
        G = _conv2(self.N0, _dz(self.N1)) - _conv2(_dz(self.N0), self.N1)
        # triple zero: all 2x2 minors of [[N0, N1], [N0', N1'], [N0'', N1'']] vanish
        G2 = _conv2(self.N0, _dz(_dz(self.N1))) - _conv2(_dz(_dz(self.N0)), self.N1)
        tr = lambda A: A[:, :max(1, np.nonzero(np.any(abs(A) > 0, axis=0))[0].max() + 1)] if np.any(abs(A) > 0) else A[:, :1]
        self.G, self.G2 = tr(G), tr(G2)
        self.poles = [p for p, k in zip(*_poles(self.den)) if True]
        self.pole_orders = _poles(self.den)[1]

    # --- evaluation at fixed a
    def num_at(self, a, lam):
        apow = a ** np.arange(self.da + 1)
        c = apow @ self.N0 + lam * (apow @ self.N1)          # low first in z
        return c[::-1]

    def _cpoly(self, A, a):
        apow = a ** np.arange(A.shape[0])
        return (apow @ A)[::-1]                              # highest first in c

    def double_points(self, a, tol=1e-6):
        """[(c, lam, num_exact, ds)] : double zero c, lam, num with an exact (z-c)^2 factor,
        the other zeros ds (with multiplicity, possibly coinciding)."""
        g = self._cpoly(self.G, a)
        g = np.trim_zeros(g, "f")
        if len(g) < 2:
            return []
        gmax = abs(g).max()
        while len(g) > 1 and abs(g[0]) < 1e-13 * gmax:
            g = g[1:]
        out = []
        for c in np.roots(g):
            for _ in range(3):                               # polish
                gv, gd = np.polyval(g, c), np.polyval(np.polyder(g), c)
                if gd == 0:
                    break
                c = c - gv / gd
            apow = a ** np.arange(self.da + 1)
            n0 = (apow @ self.N0)[::-1]; n1 = (apow @ self.N1)[::-1]
            v1 = np.polyval(n1, c)
            if abs(v1) < 1e-12 * (1 + abs(n1).max()):
                continue
            lam = -np.polyval(n0, c) / v1
            num = n0 + lam * n1
            sc = np.sum(abs(num) * max(1, abs(c)) ** np.arange(len(num))[::-1])
            if abs(np.polyval(num, c)) > tol * sc or abs(np.polyval(np.polyder(num), c)) > tol * sc * max(1, len(num)):
                continue
            q, r = np.polydiv(num, np.poly([c, c]))
            q = np.trim_zeros(q, "f")
            ds = list(np.roots(q)) if len(q) > 1 else []
            num_ex = np.polymul(np.poly([c, c]), q)
            # one double point per cluster
            if any(abs(c - o[0]) < 1e-7 * max(1, abs(c)) for o in out):
                continue
            out.append((complex(c), complex(lam), num_ex, [complex(d) for d in ds]))
        return out

    def landmarks(self, window=None):
        """a where num has a TRIPLE zero: common roots in c of G and G2 (resultant over c as a
        polynomial in a, by FFT), verified."""
        def R(a):
            g = np.trim_zeros(self._cpoly(self.G, a), "f"); g2 = np.trim_zeros(self._cpoly(self.G2, a), "f")
            if len(g) < 2 or len(g2) < 2:
                return 0j
            return pp._sylvester_res(g, g2)
        out = []
        p = None
        for rad in (1.0, 4.0, 0.25, 10.0):
            p = pp._recover_poly(R, radius=rad, K=256)
            if p is not None:
                break
        if p is None or len(p) < 2:
            return []
        for r, _m in sw._cluster(np.roots(p), 1e-5):
            ok = False
            for c, lam, num, ds in self.double_points(r, tol=1e-4):
                if ds and min(abs(np.array(ds) - c)) < 1e-3 * max(1, abs(c)):
                    ok = True
            if ok and (window is None or (window[0] - 1 <= r.real <= window[1] + 1 and window[2] - 1 <= r.imag <= window[3] + 1)):
                out.append(complex(r))
        return out


def _poles(den):
    den = np.trim_zeros(np.asarray(den, complex), "f")
    if len(den) < 2:
        return [], []
    cl = sw._cluster(np.roots(den), 1e-6)
    return [complex(p) for p, _ in cl], [k for _, k in cl]


# ============================================================================ periods, residue shifts

def _sq_branch(num, den, Z):
    s = np.sqrt(np.polyval(num, Z) / np.polyval(den, Z))
    agree = np.real(s[1:] * np.conj(s[:-1])) >= 0
    sign = np.concatenate([[1.0], np.cumprod(np.where(agree, 1.0, -1.0))])
    return s * sign


def residue_shifts(num, den, sing, kmax=2):
    """Real parts of the loop integrals of sqrt(Q) around poles of even order (and infinity),
    the generators of the admissible values of Re I in different classes; returns the set of
    shifts sum k_i g_i, |k_i| <= kmax (just [0.] for real residues)."""
    gens = []
    poles, orders = _poles(den)
    allpts = list(sing)
    for p, k in zip(poles, orders):
        if k % 2:
            continue
        others = [abs(p - o) for o in allpts if abs(p - o) > 1e-9]
        rho = 0.4 * min(others) if others else 1.0
        val = _loop(num, den, p, rho, 512)
        if val is not None:
            gens.append(val.real)
    # infinity: big circle around everything
    R = 2 * max([abs(o) for o in allpts] + [1.0]) + 1
    val = _loop(num, den, 0j, R, 4096)
    if val is not None:
        gens.append(val.real)
    gens = [g for g in gens if abs(g) > 1e-7]
    shifts = [0.0]
    for g in gens:
        cand = [s + k * g for s in shifts for k in range(-kmax, kmax + 1)]
        shifts = []
        for v in sorted(cand, key=abs):                 # merge equal shifts (commensurate generators)
            if all(abs(v - u) > 1e-6 * (1 + abs(v)) for u in shifts):
                shifts.append(v)
    return shifts


def _loop(num, den, p, rho, n):
    """loop integral of sqrt(Q) on |z-p| = rho (periodic trapezoid: spectral accuracy); None if
    the branch does not close (odd number of branch points inside)"""
    t = 2 * np.pi * np.arange(n + 1) / n
    Z = p + rho * np.exp(1j * t)
    s = _sq_branch(num, den, Z)
    if abs(s[-1] - s[0]) > 1e-6 * abs(s[0]):
        return None
    return np.sum(s[:-1] * 1j * (Z[:-1] - p)) * (2 * np.pi / n)


def _period(num, den, path):
    return pp._period_path(np.asarray(num, complex), np.asarray(den, complex), list(path))


def _classes(c, d, obst):
    """straight path c->d and the two detours around every singularity close to it"""
    paths = [[c, d]]
    L = abs(d - c)
    if L == 0:
        return []
    nrm = 1j * (d - c) / L
    for o in obst:
        dist, q, _k = pp._path_dist([c, d], o)
        if dist > 0.6 * L:
            continue
        others = [x for x in obst if x != o] + [c, d]
        r = 0.5 * min(abs(o - x) for x in others)
        for side in (1, -1):
            paths.append([c, o + side * r * nrm, d])
    out = []
    for path in paths:
        if not pp._path_ok(path, obst):
            path = pp._push_away(path, obst)
            if path is None:
                continue
        out.append(path)
    return out


# ============================================================================ state tracking

class State:
    __slots__ = ("a", "c", "d", "lam", "num", "path", "obst", "I", "zeros")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _sep(z, pts):
    o = [abs(z - p) for p in pts if abs(z - p) > 1e-12]
    return min(o) if o else np.inf


def _path_clear(path, obst, frac=0.003):
    """the polyline keeps a modest distance from every obstacle (the quadrature is adaptive; the
    strict clearance of param_plane._path_ok made the continuation stop where a long path passes a
    pole at a fixed distance)"""
    L = sum(abs(path[k + 1] - path[k]) for k in range(len(path) - 1))
    for o in obst:
        need = min(frac * L, 0.3 * min(abs(o - path[0]), abs(o - path[-1])))
        if pp._path_dist(path, o)[0] < need:
            return False
    return True


def track(L, st, a_new):
    """follow the double point, the end zero and the path class from st.a to a_new"""
    dps = L.double_points(a_new)
    if not dps:
        return None
    cs = [x[0] for x in dps]
    k = int(np.argmin([abs(c - st.c) for c in cs]))
    c, lam, num, ds = dps[k]
    # unambiguous: the nearest double point is clearly nearer than the others
    others = [abs(x - st.c) for i, x in enumerate(cs) if i != k]
    if others and abs(c - st.c) > 0.5 * min(others):
        return None
    if not ds:
        return None
    j = int(np.argmin([abs(x - st.d) for x in ds]))
    d = ds[j]
    od = [abs(x - st.d) for i, x in enumerate(ds) if i != j]
    if od and abs(d - st.d) > 0.5 * min(od + [abs(c - st.d)]):
        return None
    if abs(d - c) < 1e-9:
        return None
    obst = [x for i, x in enumerate(ds) if i != j] + L.poles
    new = [c] + list(st.path[1:-1]) + [d]
    if not _path_clear(new, obst):
        new = pp._push_away(new, obst)
        if new is None:
            return None
    if len(obst) != len(st.obst):
        return None
    pairs = [min(obst, key=lambda x: abs(x - o)) for o in st.obst]
    if not pp._same_class(list(st.path), new, list(st.obst), pairs):
        return None
    I = _period(num, L.den, new)
    if abs(I + st.I) < abs(I - st.I):
        I = -I
    return State(a=a_new, c=c, d=d, lam=lam, num=num, path=tuple(new), obst=tuple(pairs), I=I,
                 zeros=[c] + list(ds))


def _deriv(L, st, h):
    s1 = track(L, st, st.a + h)
    if s1 is None:
        s1 = track(L, st, st.a - h)
        if s1 is None:
            return None
        return (st.I - s1.I) / h
    return (s1.I - st.I) / h


def newton(L, st, target=0.0, iters=10, cap=None, tol=1e-10):
    """move st.a onto Re I = target (same class); returns (state, residual)"""
    for _ in range(iters):
        f = st.I.real - target
        scale = 1 + abs(st.I)
        if abs(f) < tol * scale:
            return st, abs(f) / scale
        h = 1e-6 * (1 + abs(st.a))
        dI = _deriv(L, st, h)
        if dI is None or dI == 0:
            return st, np.inf
        da = -f * np.conj(dI) / abs(dI) ** 2
        if cap is not None and abs(da) > cap:
            da *= cap / abs(da)
        s2 = track(L, st, st.a + da)
        tries = 0
        while s2 is None and tries < 4:
            da *= 0.5; tries += 1
            s2 = track(L, st, st.a + da)
        if s2 is None:
            return st, np.inf
        st = s2
    f = st.I.real - target
    return st, abs(f) / (1 + abs(st.I))


# ============================================================================ tracer

def connections(L, st, h=None):
    """anti-Stokes rays from the double zero c: list of (end zero, ray points) for rays ending
    at a zero.  Exact hit test of stokes_wkb.trace (Im w equality)."""
    zeros = [st.c] + [z for z in st.zeros[1:]]
    orders = [2] + [1] * (len(zeros) - 1)
    # merge coinciding simple zeros (should not happen on a gray line)
    num = -np.asarray(st.num, complex)
    den = L.den
    Q = sw.make_Q(num, den)
    pts = zeros + L.poles
    dmin = min([abs(p - q) for i, p in enumerate(pts) for q in pts[:i]] + [1.0])
    center, R = sw.auto_box(pts)
    R = max(R, 2.0 * max(abs(np.array(pts) - center)))
    if h is None:
        h = min(R / 400, 0.03 * dmin)
    safety = sw.default_safety(L.pole_orders)
    out = []
    r0 = min(2.0 * h, 0.2 * dmin)
    for z1, s1, w1, n in sw._start_rays(Q, st.c, 2, r0, num, den):
        tr = sw.trace(Q, z1, s1, h=h, R=R, center=center, zeros=zeros, poles=L.poles,
                      pole_orders=L.pole_orders, safety=safety, start_zero=0, w0=w1, zero_orders=orders)
        if tr["stop"] == "zero" and tr["end_zero"] not in (None, 0):
            out.append((zeros[tr["end_zero"]], np.concatenate([[st.c], tr["pts"]])))
    return out


def _has_conn(L, st):
    for h in (None, "fine"):
        hh = None
        if h == "fine":
            pts = st.zeros + L.poles
            dmin = min([abs(p - q) for i, p in enumerate(pts) for q in pts[:i]] + [1.0])
            center, R = sw.auto_box(pts)
            hh = min(R / 1200, 0.01 * dmin)
        for d, ray in connections(L, st, hh):
            if abs(d - st.d) < 1e-9 * max(1, abs(d)):
                return ray
    return None


def _ray_path(ray, obst, nmax=10):
    """polyline through the ray (from c to d) with few nodes, keeping clear of the obstacles and
    HOMOTOPIC to the ray (a chord between two ray points may cut across a pole the ray bends around:
    that changes Re I by the residue loop)"""
    ray = np.asarray(ray)
    arc = np.concatenate([[0], np.cumsum(abs(np.diff(ray)))])

    def homotopic(path):
        loop = list(ray) + pp._densify(list(path)[::-1], 16)
        return all(pp._winding(loop, o) == 0 and np.min(abs(np.asarray(loop) - o)) > 1e-9 for o in obst)

    for strict in (True, False):
        for n in (4, 6, 10, 16, 24, 40, 64):
            idx = np.searchsorted(arc, np.linspace(0, arc[-1], n + 1)).clip(0, len(ray) - 1)
            path = [ray[0]] + [ray[i] for i in idx[1:-1]] + [ray[-1]]
            path = [p for k, p in enumerate(path) if k == 0 or abs(p - path[k - 1]) > 1e-12]
            ok = pp._path_ok(path, obst) if strict else _path_clear(path, obst)
            if ok and homotopic(path):
                return path
    return None


def adopt_ray(L, st, ray):
    """replace the path class of st by that of the ray (ends at st.d)"""
    obst = [z for z in st.zeros if abs(z - st.c) > 1e-12 and abs(z - st.d) > 1e-12] + L.poles
    path = _ray_path(ray, obst)
    if path is None:
        return None
    path[0], path[-1] = st.c, st.d
    I = _period(st.num, L.den, path)
    if abs(I.real) > 1e-4 * (1 + abs(I)):
        return None                       # not the class of the ray (should not happen after the homotopy test)
    return State(a=st.a, c=st.c, d=st.d, lam=st.lam, num=st.num, path=tuple(path), obst=tuple(obst),
                 I=I, zeros=st.zeros)


# ============================================================================ continuation

def _near(pt, arr):
    return np.min(abs(np.asarray(arr) - pt)) if len(arr) else np.inf


def follow(L, st, direction, cell, window, landmarks, registry, max_steps=4000, check_every=5):
    """predictor-corrector along Re I = 0 from st (already on the line, path = ray class).
    Returns (list of states, end reason)."""
    x0, x1, y0, y1 = window
    pad = 2 * cell
    seq = [st]
    t_prev = direction
    last_ok = 0
    reason = "max_steps"
    for k in range(max_steps):
        cur = seq[-1]
        dl = _near(cur.a, landmarks)
        if dl < 0.05 * cell:
            reason = "landmark"; break
        step = min(0.5 * cell, 0.35 * dl)
        h = 1e-6 * (1 + abs(cur.a))
        dI = _deriv(L, cur, h)
        if dI is None or dI == 0:
            reason = "derivative"; break
        t = 1j * np.conj(dI) / abs(dI)
        if (t * np.conj(t_prev)).real < 0:
            t = -t
        ok = False
        step0 = step
        for refresh in (False, True):
            if refresh:
                # the tracked polyline may have come too close to a singularity (homotopy check fails
                # for every step): take a fresh path from the ray at the current point and retry
                ray = _has_conn(L, cur)
                fresh = adopt_ray(L, cur, ray) if ray is not None else None
                if fresh is None or abs(fresh.I.real) > 1e-6 * (1 + abs(fresh.I)):
                    break
                cur = fresh; seq[-1] = fresh; step = step0
            for _try in range(8):
                pred = track(L, cur, cur.a + step * t)
                if pred is not None:
                    nxt, res = newton(L, pred, 0.0, iters=8, cap=0.5 * step)
                    if res < 1e-9 and abs(nxt.a - pred.a) < 0.5 * step and abs(nxt.a - cur.a) > 0.3 * step:
                        ok = True; break
                step *= 0.5
            if ok:
                break
        if not ok:
            if dl < 3 * cell:
                reason = "landmark"; break
            reason = "corrector failed"; break
        t_prev = (nxt.a - cur.a) / abs(nxt.a - cur.a)
        seq.append(nxt)
        a = nxt.a
        if not (x0 - pad <= a.real <= x1 + pad and y0 - pad <= a.imag <= y1 + pad):
            reason = "edge"; break
        # closed loop
        if len(seq) > 12 and abs(a - seq[0].a) < 0.6 * step and abs(nxt.c - seq[0].c) < 1e-3 * (1 + abs(nxt.c)):
            seq.append(seq[0]); reason = "closed"; break
        # merge into a known curve of the same double point and end
        hit = _registry_hit(registry, nxt, 0.6 * step + 0.05 * cell)
        if hit is not None:
            reason = "merged"; break
        if len(seq) - 1 - last_ok >= check_every and _near(a, landmarks) > 3 * cell:
            ray = _has_conn(L, nxt)
            if ray is None:
                # bisection on the stored points between last_ok and now
                lo, hi = last_ok, len(seq) - 1
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if _has_conn(L, seq[mid]) is not None:
                        lo = mid
                    else:
                        hi = mid
                del seq[lo + 1:]
                reason = "connection lost"; break
            fresh = adopt_ray(L, nxt, ray)
            if fresh is not None and abs(fresh.I.real) < 1e-6 * (1 + abs(fresh.I)):
                seq[-1] = fresh
            last_ok = len(seq) - 1
    return seq, reason


def _march(L, st, target, cell, nsteps=6):
    """points of the candidate line Re I = target (same class) on both sides of st, no tracer"""
    pts = [st]
    h = 1e-6 * (1 + abs(st.a))
    dI = _deriv(L, st, h)
    if dI is None or dI == 0:
        return pts
    t0 = 1j * np.conj(dI) / abs(dI)
    for sgn in (1, -1):
        cur, t = st, sgn * t0
        for _ in range(nsteps):
            pred = track(L, cur, cur.a + 0.5 * cell * t)
            if pred is None:
                break
            nxt, res = newton(L, pred, target, iters=5, cap=0.25 * cell)
            if res > 1e-8 or abs(nxt.a - cur.a) < 0.2 * cell:
                break
            t = (nxt.a - cur.a) / abs(nxt.a - cur.a)
            pts.append(nxt); cur = nxt
    return pts


def _registry_hit(registry, st, tol):
    for cv in registry:
        A = cv["a"]
        i = int(np.argmin(abs(A - st.a)))
        if abs(A[i] - st.a) < tol and abs(cv["c"][i] - st.c) < 0.05 * (1 + abs(st.c)) \
                and abs(cv["d"][i] - st.d) < 0.05 * (1 + abs(st.d)):
            return cv, i
    return None


def _covered(registry, a, c, d, tol):
    for cv in registry:
        A = cv["a"]
        dist = abs(A - a)
        i = int(np.argmin(dist))
        if dist[i] < tol and abs(cv["c"][i] - c) < 0.1 * (1 + abs(c)) and abs(cv["d"][i] - d) < 0.1 * (1 + abs(d)):
            return True
    return False


# ============================================================================ seeds on the grid

def _node_candidates(L, a, kmax):
    out = []
    for c, lam, num, ds in L.double_points(a):
        sing = [c] + ds + L.poles
        shifts = residue_shifts(num, L.den, sing, kmax=kmax)
        for j, d in enumerate(ds):
            if abs(d - c) < 1e-9:
                continue
            obst = [x for i, x in enumerate(ds) if i != j] + L.poles
            for path in _classes(c, d, obst):
                try:
                    I = _period(num, L.den, path)
                except Exception:
                    continue
                st = State(a=a, c=c, d=d, lam=lam, num=num, path=tuple(path), obst=tuple(obst), I=I,
                           zeros=[c] + list(ds))
                out.append((st, shifts))
    return out


def _match(c1, cands2):
    """best continuation of candidate state c1 among the candidates at the neighbour node"""
    st1 = c1[0]
    best, bd = None, np.inf
    for st2, sh2 in cands2:
        if abs(st2.c - st1.c) > 0.5 * _sep(st1.c, [s.c for s, _ in cands2] + [st1.c]) + 1e-12 and abs(st2.c - st1.c) > 1e-9:
            pass
        dc = abs(st2.c - st1.c); dd = abs(st2.d - st1.d)
        I2 = st2.I if abs(st2.I - st1.I) <= abs(st2.I + st1.I) else -st2.I
        dI = abs(I2 - st1.I)
        score = dc + dd + dI
        if score < bd:
            bd, best = score, (st2, I2)
    return best


def seeds(L, window, grid, kmax=2, progress=False):
    x0, x1, y0, y1 = window
    xs, ys = np.linspace(x0, x1, grid), np.linspace(y0, y1, grid)
    cell = max(x1 - x0, y1 - y0) / (grid - 1)
    C = [[None] * grid for _ in range(grid)]
    t0 = time.time()
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            C[iy][ix] = _node_candidates(L, complex(x, y), kmax)
        if progress and iy % 20 == 0:
            print(f"  grid row {iy}/{grid}  ({time.time() - t0:.0f}s)", flush=True)
    out = []
    for iy in range(grid):
        for ix in range(grid):
            for jy, jx in ((iy, ix + 1), (iy + 1, ix)):
                if jy >= grid or jx >= grid:
                    continue
                c2 = C[jy][jx]
                if not c2:
                    continue
                for cand in C[iy][ix]:
                    st1, sh = cand
                    m = _match(cand, c2)
                    if m is None:
                        continue
                    st2, I2 = m
                    # continuity: the double point, the end and the period move little
                    if abs(st2.c - st1.c) > 0.3 * _sep(st1.c, st1.zeros) or abs(st2.d - st1.d) > 0.3 * _sep(st1.d, st1.zeros):
                        continue
                    if abs(I2 - st1.I) > 0.25 * (abs(st1.I) + abs(I2)) + 1e-3:
                        continue
                    for s in sh:
                        f1, f2 = st1.I.real - s, I2.real - s
                        if f1 == 0 or f1 * f2 < 0:
                            t = f1 / (f1 - f2) if f1 != f2 else 0.0
                            out.append((st1, st1.a + t * (st2.a - st1.a), s))
    return out, cell


# ============================================================================ main

def gray_lines(fam, window, grid=120, kmax=2, landmarks=None, progress=False, restart_ends=True):
    """gray lines in the a-window.  Returns (curves, report); curve = dict(a, c, d, lam, ends)."""
    L = fam if isinstance(fam, Locus) else Locus(fam)
    x0, x1, y0, y1 = window
    lms = L.landmarks(window) if landmarks is None else list(landmarks)
    sd, cell = seeds(L, window, grid, kmax=kmax, progress=progress)
    if progress:
        print(f"  {len(sd)} seeds, {len(lms)} landmarks", flush=True)
    registry = []
    rej_a, rej_c, rej_d, rej_s = [], [], [], []
    n_rej = 0
    t0 = time.time()

    def from_state(st0, ray):
        st = adopt_ray(L, st0, ray)
        if st is None:
            return False
        st, res = newton(L, st, 0.0, iters=6, cap=0.2 * cell)
        if res > 1e-8:
            return False
        if _covered(registry, st.a, st.c, st.d, 0.7 * cell):
            return False
        h = 1e-6 * (1 + abs(st.a))
        dI = _deriv(L, st, h)
        if dI is None or dI == 0:
            return False
        t = 1j * np.conj(dI) / abs(dI)
        fwd, r1 = follow(L, st, t, cell, window, lms, registry)
        bwd, r2 = follow(L, st, -t, cell, window, lms, registry)
        seq = bwd[::-1] + fwd[1:]
        A = np.array([s.a for s in seq])
        ends = [r2, r1]
        # end at a landmark: append it
        for side, r in ((0, r2), (1, r1)):
            e = A[0] if side == 0 else A[-1]
            if lms and _near(e, lms) < 3 * cell and r in ("landmark",):
                lm = min(lms, key=lambda z: abs(z - e))
                A = np.concatenate([[lm], A]) if side == 0 else np.concatenate([A, [lm]])
                seq = ([_landmark_state(L, lm, seq[0])] + seq) if side == 0 else (seq + [_landmark_state(L, lm, seq[-1])])
        if len(A) < 2:
            return False
        registry.append(dict(a=A, c=np.array([s.c for s in seq]), d=np.array([s.d for s in seq]),
                             lam=np.array([s.lam for s in seq]), ends=ends))
        return True

    for k, (st1, a0, s) in enumerate(sd):
        if progress and k % 200 == 0:
            print(f"  seed {k}/{len(sd)}: {len(registry)} curves, {n_rej} rejected ({time.time() - t0:.0f}s)", flush=True)
        if _covered(registry, a0, st1.c, st1.d, 1.0 * cell):
            continue
        if rej_a:
            RA = np.asarray(rej_a); near = np.nonzero(abs(RA - a0) < cell)[0]
            if any(abs(rej_c[i] - st1.c) < 0.1 * (1 + abs(st1.c)) and abs(rej_d[i] - st1.d) < 0.1 * (1 + abs(st1.d))
                   and abs(rej_s[i] - s) < 1e-6 * (1 + abs(s)) for i in near):
                continue
        st = track(L, st1, a0)
        if st is None:
            continue
        st, res = newton(L, st, s, cap=0.5 * cell)
        if res > 1e-8 or abs(st.a - a0) > 1.5 * cell:
            continue
        if _covered(registry, st.a, st.c, st.d, 0.7 * cell):
            continue
        ray = _has_conn(L, st)
        if ray is None:
            # mark a short stretch of this candidate line (same class and shift) as rejected, so that
            # its neighbouring seeds are not traced again (kept short: further along, the same line
            # may be realized by a trajectory of another class)
            n_rej += 1
            for p in _march(L, st, s, cell, nsteps=6):
                rej_a.append(p.a); rej_c.append(p.c); rej_d.append(p.d); rej_s.append(s)
            continue
        from_state(st, ray)

    # free ends: restart from every connection of the double point there
    free = []
    if restart_ends:
        for _pass in range(2):
            new = 0
            for cv in list(registry):
                for side in (0, 1):
                    i = 0 if side == 0 else -1
                    e = cv["a"][i]
                    if _at_edge(e, window, cell) or (lms and _near(e, lms) < 0.1 * cell):
                        continue
                    for c, lam, num, ds in L.double_points(e):
                        if abs(c - cv["c"][i]) > 0.05 * (1 + abs(c)):
                            continue
                        for d in ds:
                            obst = [x for x in ds if x != d] + L.poles
                            st = State(a=e, c=c, d=d, lam=lam, num=num, path=(c, d), obst=tuple(obst),
                                       I=_period(num, L.den, [c, d]), zeros=[c] + list(ds))
                            for dd, ray in connections(L, st):
                                if abs(dd - d) < 1e-9 * max(1, abs(d)):
                                    if from_state(st, ray):
                                        new += 1
            if not new:
                break
    curves = _dedup_geometric(registry, cell)
    # report free ends
    for cv in curves:
        for i in (0, -1):
            e = cv["a"][i]
            if _at_edge(e, window, cell) or (lms and _near(e, lms) < 0.1 * cell):
                continue
            others = [o for o in curves if o is not cv]
            dmin = min([np.min(abs(o["a"] - e)) for o in others] + [np.inf])
            free.append((complex(e), cv["ends"][0 if i == 0 else 1], float(dmin / cell)))
    rep = dict(n_curves=len(curves), n_seeds=len(sd), rejected=n_rej, cell=cell, landmarks=lms,
               free_ends=free, grid=grid, window=window)
    return curves, rep


def _landmark_state(L, lm, nb):
    """state at a triple point lm that ends a curve: the triple-zero solution there (c = d, lam
    nearest to the neighbouring point's), so that the stored lam belongs to the stored a and the
    turning points merge; nb (the neighbour) if none is found."""
    cands = [(c, lam, num) for c, lam, num, ds in L.double_points(lm, tol=1e-4)
             if ds and min(abs(np.array(ds) - c)) < 1e-3 * max(1, abs(c))]
    if not cands:
        return nb
    c, lam, num = min(cands, key=lambda t: abs(t[1] - nb.lam))
    return State(a=complex(lm), c=c, d=c, lam=lam, num=num, path=(c, c), obst=nb.obst, I=0j, zeros=[c, c])


def _dedup_geometric(curves, cell, tol=0.3, frac=0.9):
    """one copy of a line found through several connections (e.g. c->d and c->e on a symmetry
    axis): a curve whose points lie (frac of them) within tol*cell of a longer curve is dropped,
    its connection is recorded in the kept one (key 'also')."""
    order = sorted(range(len(curves)), key=lambda i: -len(curves[i]["a"]))
    kept = []
    for i in order:
        cv = curves[i]
        A = cv["a"]
        dup = None
        for k in kept:
            B = k["a"]
            if len(B) < 2:
                continue
            SA, SB = B[:-1], B[1:]
            dist = np.array([pp._seg_nearest(SA, SB, z)[0] for z in A])
            if np.mean(dist < tol * cell) >= frac:
                dup = k; break
        if dup is None:
            cv.setdefault("also", []); kept.append(cv)
        else:
            dup.setdefault("also", []).append((complex(cv["c"][len(A) // 2]), complex(cv["d"][len(A) // 2])))
    return kept


def _at_edge(e, window, cell):
    x0, x1, y0, y1 = window
    return min(e.real - x0, x1 - e.real, e.imag - y0, y1 - e.imag) < 1.5 * cell


# ============================================================================ plot

def plot_gray(curves, window, ax=None, landmarks=(), extra=None, color="0.35", lw=1.7, title=None):
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 7.5))
    for cv in curves:
        A = cv["a"]
        ax.plot(A.real, A.imag, color=color, lw=lw, solid_capstyle="round", zorder=5)
    if len(landmarks):
        lm = np.array(landmarks)
        ax.scatter(lm.real, lm.imag, s=30, marker="o", facecolors="white", edgecolors="k", zorder=7,
                   label="triple turning point")
    if extra is not None:
        for pts, kw in extra:
            pts = np.asarray(pts)
            ax.scatter(pts.real, pts.imag, zorder=8, **kw)
    ax.set_xlim(window[0], window[1]); ax.set_ylim(window[2], window[3]); ax.set_aspect("equal")
    ax.set_xlabel("Re a"); ax.set_ylabel("Im a")
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    return ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expr")
    ap.add_argument("--window", nargs=4, type=float, required=True)
    ap.add_argument("--grid", type=int, default=120)
    ap.add_argument("--kmax", type=int, default=2)
    ap.add_argument("--const", nargs="*", default=[], help="name=value (complex ok)")
    ap.add_argument("--out", default="out/gl/gray")
    a = ap.parse_args()
    consts = {k: complex(v) for k, v in (s.split("=") for s in a.const)}
    fam = family(a.expr, **consts)
    t0 = time.time()
    curves, rep = gray_lines(fam, tuple(a.window), grid=a.grid, kmax=a.kmax, progress=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pickle.dump(dict(curves=curves, rep=rep, expr=a.expr, consts=consts), open(a.out + ".pkl", "wb"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = plot_gray(curves, rep["window"], landmarks=rep["landmarks"],
                   title=f"gray lines: Q = {a.expr}  {consts if consts else ''}")
    plt.savefig(a.out + ".png", dpi=150, bbox_inches="tight")
    print(f"{rep['n_curves']} curves, {len(rep['free_ends'])} free ends, {rep['rejected']} rejected seeds, "
          f"{time.time() - t0:.0f}s -> {a.out}.png")
    for e in rep["free_ends"]:
        print("  free end", e)


if __name__ == "__main__":
    main()

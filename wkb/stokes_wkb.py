"""Horizontal trajectories and Stokes graphs of a rational quadratic differential Q(z) dz^2.

Problem: eps^2 psi'' = Q(z) psi.  A horizontal trajectory is a curve Im w = const,
w = int sqrt(Q) dz.  The Stokes graph consists of the trajectories with Im w = 0 issuing from the
turning points (zeros of Q); the anti-Stokes graph is the Stokes graph of -Q.

Tracing: arc-length flow  dz/ds = conj(sqrt Q)/|sqrt Q|,  for which dw = |sqrt Q| ds is real, so
Im w is an EXACT invariant of the flow.  RK4 with branch continuation (at every stage the root
closest to the previous one is taken, so the principal cut of np.sqrt plays no role).  Along each
curve w is integrated (Simpson on each step) and  drift = max |Im w - Im w(start)|  is returned:
it is the correctness criterion of the picture, not a diagnostic.

Main entry points
    rational(num, den)                 zeros/poles with orders, Q callable
    auto_box(points)                   square window (center = minimal enclosing circle)
    trace(Q, z0, s0, ...)              one trajectory
    stokes_graph(Q, zeros, ...)        all Stokes rays (list of dicts, 'stop' in zero/pole/box/...)
    foliation(Q, ...)                  background trajectories (boundary seeds + pole rings)
    quick_plot(Q, zeros, ...)          picture + summary (max_drift, n_saddles, ...)
    negate(...)                        Q -> -Q  (anti-Stokes graph)
    period(num, den, a, b, B=0)        int_a^b sqrt(Q) dz, Gauss-Chebyshev of the 2nd kind
    branch_points, radial_cuts, phase_field
"""
import cmath
import itertools
import math

import numpy as np

# ============================================================================ Q and its singularities

def _horner(c, z):
    v = 0j
    for a in c:
        v = v * z + a
    return v


def make_Q(num, den=(1.0,)):
    """Scalar callable Q(z) = num(z)/den(z) (pure-python Horner: fast for scalars)."""
    n = [complex(a) for a in num]
    d = [complex(a) for a in den]
    if len(d) == 1:
        d0 = d[0]
        return lambda z: _horner(n, z) / d0
    return lambda z: _horner(n, z) / _horner(d, z)


def _cluster(roots, tol):
    """Group approximate roots into (center, multiplicity).  Root of multiplicity m is scattered
    by ~eps^(1/m) by np.roots; points closer than tol*max(1,|z|) are merged (single linkage)."""
    roots = list(np.atleast_1d(roots))
    n = len(roots)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if abs(roots[i] - roots[j]) < tol * max(1.0, abs(roots[i])):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(roots[i])
    out = []
    for g in groups.values():
        c = complex(np.mean(g))
        if abs(c.imag) < 1e-12 * max(1, abs(c)):
            c = complex(c.real, 0.0)
        if abs(c.real) < 1e-12 * max(1, abs(c)):
            c = complex(0.0, c.imag)
        out.append((c, len(g)))
    out.sort(key=lambda t: (round(t[0].real, 9), round(t[0].imag, 9)))
    return out


def rational(num, den=(1.0,), tol=1e-4):
    """Zeros and poles of Q = num/den with their orders (finite plane).
    Returns dict: Q, num, den, zeros, zero_orders, poles, pole_orders.
    Common zero/pole factors are cancelled in the orders.  Reliable up to order 4 at tol=1e-4;
    a zero of order >= 5 may come as several simple zeros -- then pass the orders by hand."""
    num = np.trim_zeros(np.asarray(num, dtype=complex), "f")
    den = np.trim_zeros(np.asarray(den, dtype=complex), "f")
    if len(num) == 0:
        raise ValueError("Q is identically zero")
    zs = _cluster(np.roots(num), tol) if len(num) > 1 else []
    ps = _cluster(np.roots(den), tol) if len(den) > 1 else []
    Z, P = dict(zs), dict(ps)
    for z in list(Z):                              # cancel common factors
        for p in list(P):
            if abs(z - p) < tol * max(1, abs(z)):
                k = min(Z[z], P[p])
                Z[z] -= k; P[p] -= k
    zeros = [z for z in Z if Z[z] > 0]
    poles = [p for p in P if P[p] > 0]
    return {"Q": make_Q(num, den), "num": num, "den": den,
            "zeros": zeros, "zero_orders": [Z[z] for z in zeros],
            "poles": poles, "pole_orders": [P[p] for p in poles]}


def negate(obj):
    """-Q: works on a spec dict (from `rational`), a (num, den) pair or a callable."""
    if isinstance(obj, dict):
        out = dict(obj)
        out["num"] = -np.asarray(obj["num"])
        out["Q"] = make_Q(out["num"], obj["den"])
        return out
    if isinstance(obj, tuple):
        return [-complex(a) for a in obj[0]], list(obj[1])
    return lambda z: -obj(z)


def local_coeff(num, den, a, k):
    """c in Q(z) ~ c (z-a)^k near a zero a of order k (deflate num k times)."""
    q = np.asarray(num, dtype=complex)
    for _ in range(k):
        q, _r = np.polydiv(q, np.array([1.0, -a]))
    return _horner(list(q), a) / _horner(list(np.asarray(den, dtype=complex)), a)


def _circle2(a, b):
    return 0.5 * (a + b), 0.5 * abs(a - b)


def _circle3(a, b, c):
    d = 2 * (a.real * (b.imag - c.imag) + b.real * (c.imag - a.imag) + c.real * (a.imag - b.imag))
    if abs(d) < 1e-14:
        return None
    A, B_, C = abs(a) ** 2, abs(b) ** 2, abs(c) ** 2
    ux = (A * (b.imag - c.imag) + B_ * (c.imag - a.imag) + C * (a.imag - b.imag)) / d
    uy = (A * (c.real - b.real) + B_ * (a.real - c.real) + C * (b.real - a.real)) / d
    o = complex(ux, uy)
    return o, abs(a - o)


def min_enclosing_circle(points):
    """Exact minimal enclosing circle (brute force over 2- and 3-point circles, n <= 40);
    Badoiu-Clarkson iteration for larger sets."""
    pts = list(dict.fromkeys(complex(p) for p in points))
    if len(pts) == 1:
        return pts[0], 0.0
    if len(pts) <= 40:
        best = None
        eps = 1e-12
        cands = [_circle2(a, b) for a, b in itertools.combinations(pts, 2)]
        cands += [c for c in (_circle3(a, b, cc) for a, b, cc in itertools.combinations(pts, 3)) if c]
        for o, r in cands:
            if (best is None or r < best[1]) and all(abs(p - o) <= r * (1 + 1e-9) + eps for p in pts):
                best = (o, r)
        return best
    c = pts[0]
    for k in range(1, 5000):
        q = max(pts, key=lambda p: abs(p - c))
        c += (q - c) / (k + 1)
    return c, max(abs(p - c) for p in pts)


def auto_box(points, factor=1.6, minimum=1.5):
    """Square window: center of the minimal enclosing CIRCLE (not of the bounding box: for the cube
    roots of unity that would give 0.25 and skew the frame), half-width R = max(factor*radius, minimum)."""
    pts = [complex(p) for p in points]
    if not pts:
        return 0j, minimum
    c, rad = min_enclosing_circle(pts)
    scale = max(1.0, rad)
    c = complex(0.0 if abs(c.real) < 1e-9 * scale else c.real, 0.0 if abs(c.imag) < 1e-9 * scale else c.imag)
    return c, max(factor * rad, minimum)


def branch_points(spec):
    """Zeros of odd order and poles of odd order (sqrt Q changes sign around them)."""
    out = [z for z, k in zip(spec["zeros"], spec["zero_orders"]) if k % 2]
    out += [p for p, k in zip(spec["poles"], spec["pole_orders"]) if k % 2]
    return out


def radial_cuts(spec, R, center=0j):
    """Radial cuts: from every branch point away from the center, long enough to leave the box."""
    cuts = []
    L = 2 * (R + max([abs(b - center) for b in branch_points(spec)] + [0]))
    for b in branch_points(spec):
        d = b - center
        u = d / abs(d) if abs(d) > 1e-12 else 1.0
        cuts.append((b, b + L * u))
    return cuts

# ============================================================================ tracer

def _cheb(z, c):
    return max(abs((z - c).real), abs((z - c).imag))


def _sq(Q, z, ref):
    """sqrt(Q(z)) on the branch closest to `ref`."""
    s = cmath.sqrt(Q(z))
    return -s if abs(s + ref) < abs(s - ref) else s


def trace(Q, z0, s0, h=0.005, R=3.0, center=0j, zeros=(), poles=(), pole_orders=(), safety=0.05,
          start_zero=None, w0=0j, max_len=None, closed_check=False, start_pole=None, zero_orders=None):
    """Trace the horizontal trajectory through z0 in the direction conj(s0)/|s0| (s0 = sqrt Q(z0)
    on the chosen branch).  Returns dict(pts, w, stop, drift, end_zero).
    stop in {'zero', 'pole', 'box', 'closed', 'maxlen', 'critical'}."""
    if max_len is None:
        max_len = 40.0 * R
    zeros = list(zeros)
    poles = list(poles)
    z, s, w = complex(z0), complex(s0), complex(w0)
    pts, ws = [z], [w]
    im0 = w.imag
    drift = 0.0
    length = 0.0
    stop, end_zero = "maxlen", None
    passed = set()

    def f(zz, ref):
        ss = _sq(Q, zz, ref)
        a = abs(ss)
        if a == 0:
            raise ZeroDivisionError
        return ss.conjugate() / a, ss

    while length < max_len:
        # adaptive step near poles (accuracy) and near zeros (do not jump over them)
        hh = h
        for p in poles:
            hh = min(hh, 0.25 * abs(z - p))
        try:
            k1, s1 = f(z, s)
            k2, s2 = f(z + 0.5 * hh * k1, s1)
            k3, s3 = f(z + 0.5 * hh * k2, s2)
            k4, s4 = f(z + hh * k3, s3)
        except ZeroDivisionError:
            stop = "critical"; break
        zn = z + hh / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        sm = _sq(Q, 0.5 * (z + zn), s)
        sn = _sq(Q, zn, sm)
        w += (zn - z) / 6.0 * (s + 4 * sm + sn)             # Simpson along the step
        length += abs(zn - z)
        z, s = zn, sn
        pts.append(z); ws.append(w)
        drift = max(drift, abs(w.imag - im0))
        # stopping criteria
        if _cheb(z, center) > R:
            stop = "box"; break
        # Reaching a turning point / simple pole is decided EXACTLY, not by distance: the trajectory
        # ends at the target t iff Im w(t) = Im w(start), where w(t) = w(z) - int_t^z sqrt(Q) (path
        # independent nearby).  A ray passing at distance d misses by ~d^{3/2} (simple zero) or ~d^{1/2}
        # (simple pole), so the test separates true connections from near misses that a 2h-radius
        # test would accept (false walls near simple poles).
        tol_hit = 1e-4 * max(1.0, abs(w)) + 20 * drift
        hit = None
        for j, a in enumerate(zeros):
            if j == start_zero and length < 10 * h:
                continue
            if abs(z - a) < 2.0 * h and ("z", j) not in passed:
                kz = zero_orders[j] if zero_orders else 1
                wt = w - _w_from_zero(Q, a, z, s, kz)
                if abs(wt.imag - im0) <= tol_hit:
                    hit = j; break
                passed.add(("z", j))
            elif ("z", j) in passed and abs(z - a) > 3.0 * h:
                passed.discard(("z", j))
        if hit is not None:
            pts.append(zeros[hit]); stop, end_zero = "zero", hit; break
        near_pole, spole = False, None
        for jp, (p, k) in enumerate(zip(poles, pole_orders or [2] * len(poles))):
            if k == 1 and not (jp == start_pole and length < 10 * h):
                # a SIMPLE pole is a branch point of sqrt(Q) (Q ~ c/(z-p), w ~ 2 sqrt(c (z-p))): exactly
                # one horizontal trajectory with a given Im w ends there; passing it is harmless.
                if abs(z - p) < 2.0 * h and ("p", jp) not in passed:
                    wt = w - _w_from_zero(Q, p, z, s, -1)
                    if abs(wt.imag - im0) <= tol_hit:
                        spole = jp; break
                    passed.add(("p", jp))
                elif ("p", jp) in passed and abs(z - p) > 3.0 * h:
                    passed.discard(("p", jp))
            elif k != 1 and abs(z - p) < safety:
                near_pole = True; break
        if spole is not None:
            pts.append(poles[spole]); stop, end_zero = "spole", spole; break
        if near_pole:
            stop = "pole"; break
        if closed_check and length > 20 * h and abs(z - z0) < 1.5 * h:
            pts.append(z0); stop = "closed"; break
    return {"pts": np.array(pts), "w": np.array(ws), "stop": stop, "drift": drift, "end_zero": end_zero,
            "length": length}


def _w_from_zero(Q, a, z1, s1, k, nodes=24):
    """int_a^{z1} sqrt(Q) dz with the branch fixed by s1 = sqrt Q(z1); substitution
    z = a + (z1-a) v^2 makes the integrand smooth for a zero of any order k."""
    x, wt = np.polynomial.legendre.leggauss(nodes)
    v = 0.5 * (x + 1); wt = 0.5 * wt
    order = np.argsort(-v)                      # continue the branch from v=1 down to v=0
    total, ref = 0j, s1
    for i in order:
        zz = a + (z1 - a) * v[i] ** 2
        ss = _sq(Q, zz, ref)
        ref = ss
        total += wt[i] * ss * 2 * (z1 - a) * v[i]
    return total


def _local_coeff_numeric(Q, a, k, r):
    """c in Q ~ c (z-a)^k, averaged over 8 directions at radius r (only fixes the ray directions;
    the exact start is then found by Newton)."""
    vals = []
    for j in range(8):
        e = r * cmath.exp(2j * math.pi * j / 8)
        vals.append(Q(a + e) / e ** k)
    return complex(np.mean(vals))


def _start_rays(Q, a, k, r0, num=None, den=None):
    """Starting points of the k+2 Stokes rays at a zero a of order k, corrected so that
    Im w = 0 exactly at the start (Newton in the angle)."""
    c = local_coeff(num, den, a, k) if num is not None else _local_coeff_numeric(Q, a, k, 0.1 * r0)
    sc = cmath.sqrt(c)
    out = []
    for n in range(k + 2):
        th = (2.0 / (k + 2)) * (n * math.pi - cmath.phase(sc))
        for _ in range(8):
            z1 = a + r0 * cmath.exp(1j * th)
            s1 = cmath.sqrt(Q(z1))
            if (s1 * cmath.exp(1j * th)).real < 0:   # outward branch: dw = s dz > 0 along the ray
                s1 = -s1
            w = _w_from_zero(Q, a, z1, s1, k)
            # d(Im w)/d(theta) = Im( i r0 e^{i th} sqrt Q ) = Re(r0 e^{i th} s1)
            dth = (r0 * cmath.exp(1j * th) * s1).real
            if dth == 0:
                break
            step = w.imag / dth
            th -= step
            if abs(step) < 1e-14:
                break
        z1 = a + r0 * cmath.exp(1j * th)
        s1 = cmath.sqrt(Q(z1))
        if (s1 * cmath.exp(1j * th)).real < 0:
            s1 = -s1
        out.append((z1, s1, _w_from_zero(Q, a, z1, s1, k), n))
    return out


def default_safety(pole_orders):
    return 0.1 / max(pole_orders) if pole_orders else 0.05


def stokes_graph(Q, zeros, poles=(), orders=None, pole_orders=None, h=0.005, R=None, center=None,
                 safety=None, num=None, den=None):
    """All Stokes rays from all turning points.  Each item: dict(pts, w, stop, drift, start, ray,
    end_zero).  A saddle connection is traced from both of its ends:
        n_saddles = sum(stop == 'zero') // 2.
    `num`, `den` (optional): exact local coefficient at each zero; otherwise it is estimated from Q
    (it only fixes the ray directions, the start is then corrected to Im w = 0 exactly)."""
    zeros = list(zeros)
    poles = list(poles)
    orders = list(orders) if orders is not None else [1] * len(zeros)
    pole_orders = list(pole_orders) if pole_orders is not None else [2] * len(poles)
    if center is None or R is None:
        c, r = auto_box(zeros + poles)
        center = c if center is None else center
        R = r if R is None else R
    if safety is None:
        safety = default_safety(pole_orders)
    sing = zeros + poles
    curves = []
    for i, (a, k) in enumerate(zip(zeros, orders)):
        dmin = min([abs(a - b) for b in sing if b != a] + [1.0])
        r0 = min(2.0 * h, 0.2 * dmin)
        for z1, s1, w1, n in _start_rays(Q, a, k, r0, num, den):
            tr = trace(Q, z1, s1, h=h, R=R, center=center, zeros=zeros, poles=poles,
                       pole_orders=pole_orders, safety=safety, start_zero=i, w0=w1, zero_orders=orders)
            tr["pts"] = np.concatenate([[a], tr["pts"]])
            tr["drift"] = max(tr["drift"], abs(w1.imag))
            tr.update(start=i, ray=n)
            curves.append(tr)
    # a SIMPLE pole emits exactly one critical trajectory (as in M. Bertola's Crittraj_with_poles):
    # Q ~ c/(z-p), w = 2 sqrt(c (z-p)) is real along theta = -arg c.  _start_rays with order k = -1
    # gives exactly this one ray (k+2 = 1), corrected to Im w = 0 by Newton.
    for jp, (p, k) in enumerate(zip(poles, pole_orders)):
        if k != 1:
            continue
        dmin = min([abs(p - b) for b in sing if b != p] + [1.0])
        r0 = min(2.0 * h, 0.2 * dmin)
        for z1, s1, w1, n in _start_rays(Q, p, -1, r0):
            tr = trace(Q, z1, s1, h=h, R=R, center=center, zeros=zeros, poles=poles,
                       pole_orders=pole_orders, safety=safety, start_pole=jp, w0=w1, zero_orders=orders)
            tr["pts"] = np.concatenate([[p], tr["pts"]])
            tr["drift"] = max(tr["drift"], abs(w1.imag))
            tr.update(start=("pole", jp), ray=n)
            curves.append(tr)
    return curves


def foliation(Q, zeros=(), poles=(), pole_orders=None, R=3.0, center=0j, h=0.01, n_seeds=90,
              safety=None, pole_rings=True, max_len=None):
    """Background horizontal trajectories: seeds on the box boundary (tangential seeds with
    |cos| < 0.2 to the inward normal are rejected), plus rings of seeds around poles of order >= 2
    (closed trajectories never reach the boundary)."""
    zeros, poles = list(zeros), list(poles)
    pole_orders = list(pole_orders) if pole_orders is not None else [2] * len(poles)
    if safety is None:
        safety = default_safety(pole_orders)
    out = []
    per = 8 * R
    for k in range(n_seeds):
        u = (k + 0.5) / n_seeds * per
        side, t = int(u // (2 * R)), (u % (2 * R)) - R
        zb, nrm = [(complex(t, -R), 1j), (complex(R, t), -1), (complex(-t, R), -1j), (complex(-R, -t), 1)][side]
        z0 = center + 0.999 * zb
        s0 = cmath.sqrt(Q(z0))
        if s0 == 0:
            continue
        d = s0.conjugate() / abs(s0)
        cosv = (d * nrm.conjugate()).real
        if abs(cosv) < 0.2:
            continue
        if cosv < 0:
            s0 = -s0
        tr = trace(Q, z0, s0, h=h, R=R, center=center, zeros=zeros, poles=poles,
                   pole_orders=pole_orders, safety=safety, max_len=max_len)
        out.append(tr)
    if pole_rings:
        sing = zeros + poles
        for p, k in zip(poles, pole_orders):
            if k < 2:
                continue
            dmin = min([abs(p - b) for b in sing if b != p] + [R])
            for r in np.linspace(2.5 * safety, 0.6 * dmin, 5):
                z0 = p + r * 1j ** 0.5
                s0 = cmath.sqrt(Q(z0))
                for sgn in (1, -1):
                    tr = trace(Q, z0, sgn * s0, h=h, R=R, center=center, zeros=zeros, poles=poles,
                               pole_orders=pole_orders, safety=safety, closed_check=True,
                               max_len=min(max_len or 1e9, 2 * math.pi * r * 6 + 20 * R))
                    out.append(tr)
                    if tr["stop"] == "closed":
                        break
    return out

# ============================================================================ periods

def period(num, den, a, b, B=0.0, n=16, tol=1e-10, max_n=1024):
    """P = int_a^b sqrt(Q) dz between SIMPLE zeros a, b, along z = m + h*phi(u),
    phi(u) = u + i(1-u^2)B (B bends the path; B=0: straight segment).
    Q = (z-a)(z-b)R(z) = h^2 (u^2-1) A(u) R(z), A = (1-i(1+u)B)(1+i(1-u)B), so the root
    singularities go into the weight sqrt(1-u^2): Gauss-Chebyshev quadrature of the 2nd kind,
    exponentially convergent.  The sign of P is not defined (branch); P^2 is."""
    num = np.asarray(num, dtype=complex)
    den = np.asarray(den, dtype=complex)
    q1, _ = np.polydiv(num, np.array([1.0, -a]))
    q2, _ = np.polydiv(q1, np.array([1.0, -b]))
    rn, rd = [complex(c) for c in q2], [complex(c) for c in den]
    m, hh = 0.5 * (a + b), 0.5 * (b - a)

    def quad(nn):
        k = np.arange(1, nn + 1)
        u = np.cos(k * np.pi / (nn + 1))[::-1]          # increasing, -1 < u < 1
        wts = (np.pi / (nn + 1)) * np.sin(k * np.pi / (nn + 1))[::-1] ** 2
        tot, ref = 0j, None
        for ui, wi in zip(u, wts):
            z = m + hh * (ui + 1j * (1 - ui * ui) * B)
            A = (1 - 1j * (1 + ui) * B) * (1 + 1j * (1 - ui) * B)
            val = A * _horner(rn, z) / _horner(rd, z)
            s = cmath.sqrt(val)
            if ref is not None and abs(s + ref) < abs(s - ref):
                s = -s
            ref = s
            tot += wi * s * (1 - 2j * ui * B)
        return 1j * hh * hh * tot
    p1 = quad(n)
    while n < max_n:
        n *= 2
        p2 = quad(n)
        if abs(p2 - p1) <= tol * (1 + abs(p2)):
            return p2
        p1 = p2
    return p1

# ============================================================================ phase field (branch-dependent data)

def phase_field(Q, z0, R, center=0j, n=200, h=None):
    """Im w on a grid, w = int_{z0} sqrt Q dz along radial rays from z0 (radial cuts implied).
    Only for sheet-dependent data; the curves themselves do not need it."""
    xs = np.linspace(center.real - R, center.real + R, n)
    ys = np.linspace(center.imag - R, center.imag + R, n)
    X, Y = np.meshgrid(xs, ys)
    Zg = X + 1j * Y
    W = np.full(Zg.shape, np.nan, dtype=complex)
    rmax = abs(center - z0) + 1.5 * R
    h = h or rmax / 400
    nang = 720
    for ia in range(nang):
        ang = 2 * math.pi * ia / nang
        u = cmath.exp(1j * ang)
        ref = cmath.sqrt(Q(z0 + 1e-9 * u)) or 1
        w, r = 0j, 0.0
        rr, ww = [0.0], [0j]
        while r < rmax:
            za, zb = z0 + r * u, z0 + (r + h) * u
            sa = _sq(Q, za + 1e-12 * u, ref); sm = _sq(Q, 0.5 * (za + zb), sa); sb = _sq(Q, zb, sm)
            w += h * u / 6 * (sa + 4 * sm + sb); ref = sb; r += h
            rr.append(r); ww.append(w)
        rr, ww = np.array(rr), np.array(ww)
        sel = np.abs(np.angle((Zg - z0) / u)) < math.pi / nang
        if sel.any():
            W[sel] = np.interp(np.abs(Zg[sel] - z0), rr, ww.real) + 1j * np.interp(np.abs(Zg[sel] - z0), rr, ww.imag)
    return X, Y, W

# ============================================================================ plotting

def quick_plot(Q, zeros, poles=(), zero_orders=None, pole_orders=None, R=None, center=None, h=0.005,
               n_seeds=90, safety=None, ax=None, out=None, title=None, which="stokes", num=None, den=None,
               spec=None, foliation_h=None):
    """Stokes graph (+ foliation) of Q.  which = 'stokes' | 'anti' | 'both'.
    Returns (fig, ax, summary) with summary['max_drift'], ['n_saddles'], ['curves'], ...
    num/den (or spec from `rational`) are optional (exact local coefficients at the zeros)."""
    import matplotlib
    import matplotlib.pyplot as plt
    if spec is not None:
        num, den = spec["num"], spec["den"]
    zeros, poles = list(zeros), list(poles)
    zero_orders = list(zero_orders) if zero_orders is not None else [1] * len(zeros)
    pole_orders = list(pole_orders) if pole_orders is not None else [2] * len(poles)
    c0, R0 = auto_box(zeros + poles)
    center = c0 if center is None else center
    R = R0 if R is None else R
    safety = default_safety(pole_orders) if safety is None else safety
    fh = foliation_h or 2 * h
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
    else:
        fig = ax.figure
    summary = {"R": R, "center": center, "zeros": zeros, "poles": poles, "zero_orders": zero_orders,
               "pole_orders": pole_orders, "safety": safety, "h": h}
    drifts = []
    variants = []
    if which in ("stokes", "both"):
        variants.append(("stokes", Q, None if num is None else np.asarray(num), "#111111", "-"))
    if which in ("anti", "both"):
        variants.append(("anti", lambda z: -Q(z), None if num is None else -np.asarray(num), "#1f5fbf",
                         "--" if which == "both" else "-"))
    for kind, QQ, nn, col, ls in variants:
        if which != "both" or kind == "stokes":
            fol = foliation(QQ, zeros, poles, pole_orders, R=R, center=center, h=fh, n_seeds=n_seeds,
                            safety=safety)
            for tr in fol:
                p = tr["pts"]
                ax.plot(p.real, p.imag, color="0.78", lw=0.45, zorder=1)
            summary["n_foliation"] = len(fol)
        if zeros:
            cs = stokes_graph(QQ, zeros, poles, zero_orders, pole_orders, h=h, R=R, center=center,
                              safety=safety, num=nn, den=den)
        else:
            cs = []
        for tr in cs:
            p = tr["pts"]
            sad = tr["stop"] in ("zero", "spole")
            ax.plot(p.real, p.imag, color=("#c0392b" if sad and kind == "stokes" else col),
                    lw=1.6 if sad else 1.15, ls=ls, zorder=3)
            drifts.append(tr["drift"])
        summary["curves_" + kind] = cs
        from_zero = [tr for tr in cs if not isinstance(tr.get("start"), tuple)]
        summary["n_saddles_" + kind] = sum(tr["stop"] == "zero" for tr in from_zero) // 2
        summary["n_pole_connections_" + kind] = sum(tr["stop"] == "spole" for tr in from_zero)
    summary["curves"] = summary.get("curves_stokes", summary.get("curves_anti"))
    summary["n_saddles"] = summary.get("n_saddles_stokes", summary.get("n_saddles_anti"))
    summary["n_pole_connections"] = summary.get("n_pole_connections_stokes", summary.get("n_pole_connections_anti"))
    summary["max_drift"] = max(drifts) if drifts else 0.0
    if zeros:
        ax.scatter([z.real for z in zeros], [z.imag for z in zeros], s=34, c="#e67e22", zorder=5,
                   edgecolors="k", linewidths=0.5, label="turning points")
        multi = [(z, k) for z, k in zip(zeros, zero_orders) if k >= 2]     # merged turning points
        if multi:
            ax.scatter([z.real for z, _ in multi], [z.imag for z, _ in multi], s=190, facecolors="none",
                       edgecolors="#c0392b", linewidths=1.6, zorder=6, label="merged turning points")
            for z, k in multi:
                ax.annotate({2: "double zero", 3: "triple zero"}.get(k, f"zero of order {k}"), (z.real, z.imag),
                            xytext=(8, 7), textcoords="offset points", color="#c0392b", fontsize=8, zorder=7)
    if poles:
        ax.scatter([p.real for p in poles], [p.imag for p in poles], s=46, marker="x", c="k", zorder=5,
                   label="poles")
    ax.set_xlim(center.real - R, center.real + R)
    ax.set_ylim(center.imag - R, center.imag + R)
    ax.set_aspect("equal")
    ax.set_xlabel("Re z"); ax.set_ylabel("Im z")
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    if out:
        import os
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig, ax, summary

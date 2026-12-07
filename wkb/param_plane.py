"""Walls in the plane of a parameter for a family Q(z; lam) = num(z; lam)/den(z; lam).

A wall is a value of lam where a saddle trajectory appears: the period
    P = int_{z_i}^{z_j} sqrt(Q) dz
between a pair of turning points (along some path class) becomes REAL.

    fam = lambda lam: (num, den)                  # e.g. wkb_family("x**3 + lam*x + 1")
    win = auto_window(fam)                        # square containing all branch points
    curves, report = wall_curves(fam, win)        # list of (k,2) arrays [Re lam, Im lam]
    wall_branch_points(fam, labels=True)          # exact landmarks (resultants)

Method (see reference.md of the skill)
  * Periods between branch points (simple zeros AND simple poles) along polylines; end segments
    with z = end + (inner - end) v^2, adaptive Gauss-Legendre.
  * Path classes: straight segment + detours on both sides of every nearby singularity; a wall is
    FOLLOWED in its own class (track): the polyline moves with the branch points, is pushed away
    from approaching singularities, and a move in which a singularity crosses it is refused.
  * Field: sin(2 arg P) = Im(P^2)/|P^2| of the wall factor (Re P^2 > 0) of smallest modulus.
    It depends on the SET of periods only (free of the monodromy of the numbering of the zeros),
    excludes anti-walls, and changes sign on walls also where several factors vanish at once
    (real axis of real families).  Its zero contour also contains jumps where the minimizer
    switches; every contour vertex is therefore re-examined: a wall factor must vanish, the vertex
    is moved onto Im P^2 = 0 by Newton, and vertices with residual > accept are cut.
  * Im P = 0 is necessary but NOT sufficient: the arbiter is the tracer (verify > 0 points per
    curve must show a saddle connection), pieces without connections are removed.
"""
import cmath
import itertools
import math

import numpy as np

import stokes_wkb as sw

# ============================================================================ periods along tracked paths
#
# A period is an integral of sqrt(Q) between two BRANCH POINTS (simple zeros, simple poles) along a
# path; its value depends on the homotopy class of the path in the plane punctured at the other
# singularities.  A path is a polyline [a, m1, ..., b].  Initial classes: the straight segment and,
# for every singularity near it, the two detours passing it on either side.  When a wall is followed
# in lam, the SAME class is followed: the ends of the polyline move with the branch points, interior
# nodes stay, the polyline is pushed away from singularities that come close, and a move that makes
# a singularity cross the path (winding number of old-path / new-path loop != 0) is refused.


def _sqrtQ_on(num, den, z):
    return np.sqrt(np.polyval(num, z) / np.polyval(den, z))


_GL = {}


def _gl01(n):
    """Gauss-Legendre nodes/weights on [0, 1] (cached)."""
    if n not in _GL:
        x, w = np.polynomial.legendre.leggauss(n)
        _GL[n] = (0.5 * (x + 1), 0.5 * w)
    return _GL[n]


def _path_nodes(nodes, n):
    """Quadrature points/weights along a polyline from branch point nodes[0] to branch point
    nodes[-1].  End segments use z = end + (inner - end) v^2 (smooth integrand at a simple zero
    and at a simple pole), interior segments Gauss-Legendre.  Points are in PATH ORDER (needed
    for the continuation of the branch of sqrt)."""
    if len(nodes) == 2:
        nodes = [nodes[0], 0.5 * (nodes[0] + nodes[1]), nodes[1]]
    v, wv = _gl01(n)                                    # on [0, 1], increasing
    Z, W = [], []
    a, m1 = nodes[0], nodes[1]                          # first segment, v: 0 -> 1
    Z.append(a + (m1 - a) * v * v); W.append(wv * 2 * (m1 - a) * v)
    for p, q in zip(nodes[1:-2], nodes[2:-1]):          # interior segments
        Z.append(p + (q - p) * v); W.append(wv * (q - p))
    mk, b = nodes[-2], nodes[-1]                        # last segment, from mk to b: v: 1 -> 0
    vv, ww = v[::-1], wv[::-1]
    Z.append(b + (mk - b) * vv * vv); W.append(-ww * 2 * (mk - b) * vv)
    return np.concatenate(Z), np.concatenate(W)


def _period_path(num, den, nodes, n=24, tol=1e-10, n_max=768):
    """int sqrt(Q) dz along the polyline, branch continued along the path (relative sign flips).
    Adaptive: the number of nodes per segment is doubled until two results agree."""
    num = np.asarray(num, dtype=complex)
    den = np.asarray(den, dtype=complex)

    def once(nn):
        Z, W = _path_nodes(nodes, nn)
        s = _sqrtQ_on(num, den, Z)
        agree = np.real(s[1:] * np.conj(s[:-1])) >= 0
        sign = np.concatenate([[1.0], np.cumprod(np.where(agree, 1.0, -1.0))])
        return np.sum(W * sign * s)
    p1 = once(n)
    while n < n_max:
        n *= 2
        p2 = once(n)
        if abs(p2 - p1) <= tol * (1 + abs(p2)):
            return p2
        p1 = p2
    return p1


def _seg_dist(z, a, b):
    d = b - a
    if d == 0:
        return abs(z - a), a
    t = min(1.0, max(0.0, ((z - a) * np.conj(d)).real / abs(d) ** 2))
    q = a + t * d
    return abs(z - q), q


def _path_dist(path, o):
    best = (np.inf, None, -1)
    for k in range(len(path) - 1):
        d, q = _seg_dist(o, path[k], path[k + 1])
        if d < best[0]:
            best = (d, q, k)
    return best


def _clearance(path, obstacles, ends):
    """required distance from the path to an obstacle: a fraction of its distance to the ends and of
    the path length (an obstacle near an end is not between the ends)."""
    L = sum(abs(path[k + 1] - path[k]) for k in range(len(path) - 1))
    return {o: min(0.08 * L, 0.45 * min(abs(o - e) for e in ends)) for o in obstacles}


def _path_ok(path, obstacles):
    ends = (path[0], path[-1])
    cl = _clearance(path, obstacles, ends)
    return all(_path_dist(path, o)[0] >= cl[o] for o in obstacles)


def _push_away(path, obstacles, iters=6):
    """insert/move nodes so that the path keeps the clearance, staying on the same side."""
    path = list(path)
    for _ in range(iters):
        ends = (path[0], path[-1])
        cl = _clearance(path, obstacles, ends)
        bad = [(o, *_path_dist(path, o)) for o in obstacles if _path_dist(path, o)[0] < cl[o]]
        if not bad:
            return path
        o, d, q, k = min(bad, key=lambda t: t[1] / max(cl[t[0]], 1e-300))
        u = (q - o) / abs(q - o) if abs(q - o) > 0 else 1j * (path[k + 1] - path[k]) / abs(path[k + 1] - path[k])
        path.insert(k + 1, o + u * 1.6 * cl[o])
    return path if _path_ok(path, obstacles) else None


def _winding(loop, o):
    z = np.asarray(loop, dtype=complex) - o
    ang = np.angle(np.roll(z, -1) / z)
    return int(round(np.sum(ang) / (2 * np.pi)))


def _densify(path, k=8):
    out = []
    for a, b in zip(path[:-1], path[1:]):
        out += list(a + (b - a) * np.linspace(0, 1, k, endpoint=False))
    return out + [path[-1]]


def _same_class(old, new, obs_old, obs_new):
    """old and new paths (ends moved) are homotopic relative to the moving obstacles: the closed loop
    old -> b_old->b_new -> reversed(new) -> a_new->a_old winds zero times around every obstacle,
    evaluated at both the old and the new obstacle positions (small steps)."""
    loop = _densify(list(old)) + _densify([old[-1], new[-1]]) + _densify(list(new)[::-1]) + _densify([new[0], old[0]])
    for o1, o2 in zip(obs_old, obs_new):
        for o in (o1, o2):
            if min(abs(np.asarray(loop) - o)) < 1e-12 or _winding(loop, o) != 0:
                return False
    return True


def _branch_points(spec):
    zs = [z for z, k in zip(spec["zeros"], spec["zero_orders"]) if k == 1]
    ps = [p for p, k in zip(spec["poles"], spec["pole_orders"]) if k == 1]
    return [("z", i, z) for i, z in enumerate(zs)] + [("p", i, p) for i, p in enumerate(ps)]


def _singularities(spec):
    return list(spec["zeros"]) + list(spec["poles"])


def periods(spec, bends=None):
    """All (i, j, path, P) for pairs of branch points and distinct path classes (dedup by P^2).
    i, j = ('z', k) or ('p', k).  Pairs of two simple poles are skipped (no saddle trajectory)."""
    bps = _branch_points(spec)
    sing = _singularities(spec)
    out = []
    for (ta, ia, a), (tb, ib, b) in itertools.combinations(bps, 2):
        if ta == "p" and tb == "p":
            continue
        obst = [o for o in sing if abs(o - a) > 1e-12 and abs(o - b) > 1e-12]
        cands = [[a, b]]
        nrm = 1j * (b - a) / abs(b - a)
        for o in obst:
            d, q, _k = _path_dist([a, b], o)
            if d > 0.6 * abs(b - a):
                continue                                 # far: both sides homotopic to the segment
            # distance at which to pass o: half the way to its nearest other singularity / ends
            others = [x for x in obst if x != o] + [a, b]
            r = 0.5 * min(abs(o - x) for x in others)
            for side in (1, -1):
                cands.append([a, o + side * r * nrm, b])
        got = []
        for path in cands:
            if not _path_ok(path, obst):
                path = _push_away(path, obst)
                if path is None:
                    continue
            P = _period_path(spec["num"], spec["den"], path)
            P2 = P * P
            if all(abs(P2 - g) > 1e-7 * (1 + abs(P2)) for g in got):
                got.append(P2)
                out.append(((ta, ia), (tb, ib), tuple(path), P))
    return out


def factors(fam, lam, fine=False):
    """[(i, j, path, P^2, obstacles), ...], spec"""
    num, den = fam(lam)
    spec = sw.rational(num, den)
    sing = _singularities(spec)
    out = []
    for i, j, path, P in periods(spec):
        obst = tuple(o for o in sing if abs(o - path[0]) > 1e-12 and abs(o - path[-1]) > 1e-12)
        out.append((i, j, path, P * P, obst))
    return out, spec


def track(fam, lam, ref):
    """The factor `ref` (from factors() at a nearby lam) followed to lam IN THE SAME PATH CLASS.
    Returns the new factor tuple, or None if the class cannot be followed (a singularity crossed
    the path, or the ends cannot be matched)."""
    num, den = fam(lam)
    spec = sw.rational(num, den)
    bps = _branch_points(spec)
    sing = _singularities(spec)
    if len(bps) < 2:
        return None
    old = list(ref[2])
    a_new = min(bps, key=lambda t: abs(t[2] - old[0]))
    b_new = min(bps, key=lambda t: abs(t[2] - old[-1]))
    if a_new is b_new:
        return None
    new = [a_new[2]] + old[1:-1] + [b_new[2]]
    obst_new = [o for o in sing if abs(o - new[0]) > 1e-12 and abs(o - new[-1]) > 1e-12]
    if not _path_ok(new, obst_new):
        new = _push_away(new, obst_new)
        if new is None:
            return None
    # obstacles matched old -> new by proximity
    obs_old = list(ref[4])
    if len(obs_old) != len(obst_new):
        return None
    pairs = [(o, min(obst_new, key=lambda x: abs(x - o))) for o in obs_old]
    if not _same_class(old, new, [p[0] for p in pairs], [p[1] for p in pairs]):
        return None
    P = _period_path(num, den, new)
    return ((a_new[0], a_new[1]), (b_new[0], b_new[1]), tuple(new), P * P, tuple(obst_new))


def field(fam, lam):
    """Signed wall field: Im(P^2)/|P^2| of the WALL factor (Re P^2 > 0) with the smallest modulus.

    Crossing a wall, the vanishing factor stays the minimizer and changes sign continuously, so
    the wall is a zero contour; where the minimizer switches between factors the field jumps --
    such spurious contour pieces are removed afterwards (vertex residual check).  Unlike the
    product of all factors, this also sees walls on the real axis of real families, where several
    factors vanish at once (the product then touches zero without changing sign).
    Anti-walls (Re P^2 < 0) are excluded by construction."""
    try:
        fs, _ = factors(fam, lam)
    except Exception:
        return np.nan
    best = None
    for P2 in (f[3] for f in fs):
        if P2.real <= 0 or abs(P2) == 0:
            continue
        g = P2.imag / abs(P2)
        if best is None or abs(g) < abs(best):
            best = g
    return 1.0 if best is None else best


def field_product(fam, lam):
    """Product over all pairs and classes of sin(2 arg P) (label-free, includes anti-walls)."""
    try:
        fs, _ = factors(fam, lam)
    except Exception:
        return np.nan
    v = 1.0
    for P2 in (f[3] for f in fs):
        v *= P2.imag / abs(P2) if abs(P2) > 0 else 0.0
    return v

# ============================================================================ landmarks (exact)

def _sylvester_res(p, q):
    p, q = np.trim_zeros(np.asarray(p, complex), "f"), np.trim_zeros(np.asarray(q, complex), "f")
    m, n = len(p) - 1, len(q) - 1
    if m < 1 and n < 1:
        return 1.0
    S = np.zeros((m + n, m + n), dtype=complex)
    for i in range(n):
        S[i, i:i + m + 1] = p
    for i in range(m):
        S[n + i, i:i + n + 1] = q
    return np.linalg.det(S)


def _sqfree(coeffs):
    """Square-free part (monic) from clustered roots; [1] if constant."""
    c = np.trim_zeros(np.asarray(coeffs, complex), "f")
    if len(c) <= 1:
        return np.array([1.0 + 0j])
    cl = sw._cluster(np.roots(c), 1e-4)
    return np.poly([z for z, _ in cl]) if cl else np.array([1.0 + 0j])


def _recover_poly(f, center=0j, radius=1.0, K=128, rtol=1e-9):
    lam = center + radius * np.exp(2j * np.pi * np.arange(K) / K)
    vals = np.array([f(l) for l in lam])
    c = np.fft.fft(vals) / K                       # NOT ifft (sign of the exponent)
    c = c / radius ** np.arange(K)                 # coefficients of (lam - center)^m
    mx = np.max(np.abs(c))
    if mx == 0:
        return None
    nz = np.nonzero(np.abs(c) > rtol * mx)[0]
    deg = nz[-1]
    if deg >= K // 2:                              # not a polynomial of low degree
        return None
    return c[:deg + 1][::-1]                       # highest first, in (lam - center)


def wall_branch_points(fam, labels=False, radius=None):
    """Branch points of the wall graph: roots (in lam) of disc_z N, Res_z(N, D), disc_z D
    (square-free parts) and of the leading coefficients of N and D.  Each is a polynomial in lam,
    recovered exactly by sampling on a circle + FFT."""
    n0, d0 = fam(0.37 + 0.21j)
    dn, dd = len(np.trim_zeros(np.asarray(n0, complex), "f")) - 1, len(np.trim_zeros(np.asarray(d0, complex), "f")) - 1

    def coeffs_fixed(c, d):
        c = np.asarray(c, complex)
        return np.concatenate([np.zeros(max(0, d + 1 - len(c))), c])[-(d + 1):] if d >= 0 else c

    def N(l):
        return coeffs_fixed(fam(l)[0], dn)

    def D(l):
        return coeffs_fixed(fam(l)[1], dd)

    quantities = [("lc N", lambda l: N(l)[0])]
    if dd >= 1:
        quantities.append(("lc D", lambda l: D(l)[0]))
    quantities.append(("disc N", lambda l: (lambda s: _sylvester_res(s, np.polyder(s)))(_sqfree(N(l)))))
    if dd >= 1:
        quantities.append(("Res(N,D)", lambda l: _sylvester_res(N(l), _sqfree(D(l)))))
        quantities.append(("disc D", lambda l: (lambda s: _sylvester_res(s, np.polyder(s)) if len(s) > 2 else 1.0)(_sqfree(D(l)))))
    out = []
    for lab, f in quantities:
        for rad in ([radius] if radius else [1.0, 4.0, 0.25]):
            p = _recover_poly(f, radius=rad)
            if p is not None:
                break
        if p is None or len(p) < 2:
            continue
        for r, mult in sw._cluster(np.roots(p), 3e-3):
            out.append((complex(r), lab))
    # merge identical landmarks from different quantities
    merged = []
    for r, lab in out:
        for k, (r2, lab2) in enumerate(merged):
            if abs(r - r2) < 1e-6 * max(1, abs(r)):
                merged[k] = (r2, lab2 + ", " + lab if lab not in lab2 else lab2)
                break
        else:
            merged.append((r, lab))
    return merged if labels else [r for r, _ in merged]


def auto_window(fam, factor=1.6, minimum=1.0):
    pts = wall_branch_points(fam)
    if not pts:
        return (-2.0, 2.0, -2.0, 2.0)
    c, R = sw.auto_box(pts, factor=factor, minimum=minimum)
    return (c.real - R, c.real + R, c.imag - R, c.imag + R)

# ============================================================================ walls

def _wall_residual(fam, lam):
    """min over WALL factors (Re P^2 > 0) of |Im P^2|/|P^2|, and the minimizing factor."""
    try:
        fs, spec = factors(fam, lam)
    except Exception:
        return np.inf, None
    best, bf = np.inf, None
    for f in fs:
        P2 = f[3]
        if P2.real <= 0 or abs(P2) == 0:
            continue
        r = abs(P2.imag) / abs(P2)
        if r < best:
            best, bf = r, f
    return best, bf


def _g(fam, lam, ref):
    """signed Im P^2/|P^2| of the factor `ref` followed to lam in the same path class."""
    f = track(fam, lam, ref)
    if f is None or f[3] == 0:
        return None
    return f[3].imag / abs(f[3]), f


def _refine(fam, lam, ref, step, iters=6):
    """Newton for Im P^2 = 0 of the matched factor, moving along the gradient."""
    for _ in range(iters):
        g0 = _g(fam, lam, ref)
        if g0 is None:
            return lam, np.inf, ref
        v, ref = g0
        if abs(v) < 1e-12:
            return lam, abs(v), ref
        gx = _g(fam, lam + step, ref); gy = _g(fam, lam + 1j * step, ref)
        if gx is None or gy is None:
            return lam, abs(v), ref
        grad = complex((gx[0] - v) / step, (gy[0] - v) / step)
        if abs(grad) == 0:
            return lam, abs(v), ref
        dl = -v * grad / abs(grad) ** 2
        if abs(dl) > 3 * step:
            dl *= 3 * step / abs(dl)
        lam = lam + dl
    g0 = _g(fam, lam, ref)
    return lam, (abs(g0[0]) if g0 else np.inf), ref


def _has_saddle(fam, lam, h=None):
    """Does the Stokes graph at lam contain a saddle connection?  The step adapts to the distance
    between turning points, so that short connections near a branch point are also seen."""
    num, den = fam(lam)
    spec = sw.rational(num, den)
    if not spec["zeros"]:
        return False
    pts = spec["zeros"] + spec["poles"]
    dmin = min([abs(a - b) for a, b in itertools.combinations(pts, 2)] + [1.0])
    if h is None:
        h = min(0.006, 0.03 * dmin)
    c, R = sw.auto_box(pts)
    cs = sw.stokes_graph(spec["Q"], spec["zeros"], spec["poles"], spec["zero_orders"], spec["pole_orders"],
                         h=h, R=R, center=c, num=spec["num"], den=spec["den"])
    return any(tr["stop"] in ("zero", "spole") for tr in cs)


def _runs_from_grid(fam, window, grid, accept, min_points, progress=False, bps=(), node_cells=1.0):
    """Contour the signed field on a grid; keep contour vertices that Newton moves onto a wall
    (residual < accept).  Returns (runs, residuals, cell)."""
    import contourpy
    x0, x1, y0, y1 = window
    xs, ys = np.linspace(x0, x1, grid), np.linspace(y0, y1, grid)
    F = np.empty((grid, grid))
    FS = [[None] * grid for _ in range(grid)]          # all factors at every node (for seeds)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            try:
                fs, _ = factors(fam, complex(x, y))
            except Exception:
                fs = []
            FS[iy][ix] = fs
            best = None
            for f in fs:
                P2 = f[3]
                if P2.real <= 0 or abs(P2) == 0:
                    continue
                g = P2.imag / abs(P2)
                if best is None or abs(g) < abs(best):
                    best = g
            F[iy, ix] = 1.0 if best is None else best
        if progress and iy % 20 == 0:
            print(f"  field row {iy}/{grid}", flush=True)
    _runs_from_grid.last_factors = (xs, ys, FS)
    cell = max((x1 - x0), (y1 - y0)) / (grid - 1)
    lines = contourpy.contour_generator(xs, ys, np.nan_to_num(F, nan=1.0)).lines(0.0)
    runs, resid = [], []
    for ln in lines:
        cur, curP2 = [], []
        for x, y in ln:
            lam = complex(x, y)
            if bps and min(abs(lam - b) for b in bps) < node_cells * cell:
                # near a node walls meet at angles below the grid resolution: the contour cuts
                # corners there.  Split; the continuation will lead every branch into the node.
                if len(cur) >= min_points:
                    runs.append(cur)
                cur, curP2 = [], []
                continue
            r, f = _wall_residual(fam, lam)
            ok = False
            P2 = None
            if f is not None and r < 0.05:
                lam2, r2, f2 = _refine(fam, lam, f, step=0.25 * cell)
                # a contour vertex lies within one cell of the zero set: a larger move means that
                # Newton went to a NEIGHBOURING wall
                if r2 < accept and abs(lam2 - lam) < 0.75 * cell:
                    ok, lam = True, lam2
                    P2 = None                                   # unit tangent of the wall here
                    if f2 is not None:
                        dl = 1e-3 * cell
                        g1 = track(fam, lam + dl, f2)
                        if g1 is not None and g1[3] != f2[3]:
                            fp = (g1[3] - f2[3]) / dl
                            P2 = np.conj(fp) / abs(fp)
                    resid.append(r2)
            if ok and curP2 and P2 is not None and curP2[-1] is not None and \
                    abs((P2 * np.conj(curP2[-1])).real) < 0.9:
                # the run passed a CROSSING and continues on another wall: the TANGENT of the wall
                # (conj of dP^2/dlam, analytic) turns by the crossing angle, while along one wall it
                # turns slowly.  (P^2 itself is no criterion: it may vary fast, and at a crossing on the
                # real axis of a real family the two walls have equal P^2.)  Split; each wall is then
                # continued in its own path class through the crossing.
                if len(cur) >= min_points:
                    runs.append(cur)
                cur, curP2 = [], []
            if ok and cur and abs(lam - cur[-1]) > 1.5 * cell:     # jump between walls: split
                if len(cur) >= min_points:
                    runs.append(cur)
                cur, curP2 = [], []
            if ok and len(cur) >= 2:
                # hairpin: near the end of a wall the zero line of the field goes in along the wall
                # and comes back next to it, and Newton puts both legs onto the same wall -- the run
                # turns back over itself.  Split there (the second leg is then a duplicate, trimmed).
                d1, d2 = cur[-1] - cur[-2], lam - cur[-1]
                if abs(d1) > 0 and abs(d2) > 0 and (d2 * np.conj(d1)).real < -0.5 * abs(d1) * abs(d2):
                    if len(cur) >= min_points:
                        runs.append(cur)
                    cur, curP2 = [], []
            if ok:
                cur.append(lam); curP2.append(P2)
            elif len(cur) >= min_points:
                runs.append(cur); cur, curP2 = [], []
            else:
                cur, curP2 = [], []
        if len(cur) >= min_points:
            runs.append(cur)
    return runs, resid, cell


def _verify_runs(fam, runs, cell, bps, verify, min_points, spacing, bp_radius=1.0):
    """Tracer check along each run (test points every `spacing`); runs are cut where the saddle
    connection is absent.  Points within bp_radius*cell of a branch point inherit the status of
    the nearest decided test point.  Returns (kept runs, number of runs that lost pieces)."""
    near_bp = lambda l: min([abs(l - b) for b in bps] + [np.inf]) <= bp_radius * cell
    kept, dropped = [], 0
    for run in runs:
        length = sum(abs(run[i + 1] - run[i]) for i in range(len(run) - 1))
        if length < 4 * cell and not (near_bp(run[0]) or near_bp(run[-1])):
            dropped += 1                         # short isolated hook: contour noise
            continue
        if not verify:
            kept.append(list(run)); continue
        acc = np.concatenate([[0.0], np.cumsum([abs(run[i + 1] - run[i]) for i in range(len(run) - 1)])])
        ntest = max(verify, int(acc[-1] / spacing) + 1)
        tidx = sorted(set(np.searchsorted(acc, np.linspace(0, acc[-1], ntest + 2)[1:-1]).clip(0, len(run) - 1)))
        status = {i: (None if near_bp(run[i]) else _has_saddle(fam, run[i])) for i in tidx}
        decided = [i for i in tidx if status[i] is not None]
        if not decided:
            continue                             # cannot be verified at all: drop
        good = np.array([status[min(decided, key=lambda i: abs(acc[i] - acc[k]))] for k in range(len(run))])
        cur = []
        for k in range(len(run)):
            if good[k]:
                cur.append(run[k])
            else:
                if len(cur) >= min_points:
                    kept.append(cur)
                cur = []
        if len(cur) >= min_points:
            kept.append(cur)
        if not good.all():
            dropped += 1
    return kept, dropped


def _extend(fam, run, cell, bps, window, accept, others=(), max_steps=600, check_every=4):
    """Predictor-corrector continuation of a wall from the end of `run` (list of complex):
    step along the tangent, Newton back onto Im P^2 = 0 of the SAME factor (matched by P^2),
    tracer check of the saddle connection every few steps (not near branch points, where the
    connection is too short to be traced).  The step shrinks like the distance to the nearest
    branch point, so a wall entering a node is followed up to it; the node is appended when closer
    than 0.05 cell.  Stops on meeting another curve (`others`: array of complex points), whose
    point is then appended.  Returns the new points."""
    if len(run) < 2:
        return []
    x0, x1, y0, y1 = window
    r, f = _wall_residual(fam, run[-1])
    if f is None:
        return []
    ref = f
    # others: list of curves (polylines) or a flat list of points
    if len(others) and isinstance(others[0], (list, tuple, np.ndarray)) and np.ndim(others[0]) > 0:
        segs = [(np.asarray(r[:-1], complex), np.asarray(r[1:], complex)) for r in others if len(r) > 1]
        OSA = np.concatenate([a for a, _ in segs]) if segs else np.array([], complex)
        OSB = np.concatenate([b for _, b in segs]) if segs else np.array([], complex)
        others = np.concatenate([np.asarray(r, complex) for r in others]) if others else np.array([], complex)
    else:
        others = np.asarray(others, dtype=complex)
        OSA = OSB = None
    new, prev, cur = [], run[-2], run[-1]
    last_ok = 0                                   # len(new) at the last successful tracer check
    _extend.reason = "max_steps"
    for k in range(max_steps):
        dbp = min([abs(cur - b) for b in bps] + [np.inf])
        if dbp < 0.05 * cell:
            new.append(min(bps, key=lambda b: abs(b - cur)))
            _extend.reason = "reached node"
            break
        step = min(0.5 * cell, 0.3 * dbp)
        # tangent of {Im P^2 = 0}: P^2 is holomorphic in lam, so Im(f'(lam) d) = 0 gives d || conj(f');
        # the sign is taken from the previous chord (the chord itself is noisy at curve ends)
        chord = cur - prev
        d = chord
        try:
            g0 = _g(fam, cur, ref); g1 = _g(fam, cur + 1e-3 * step, ref)
            if g0 is not None and g1 is not None:
                fp = (g1[1][3] - g0[1][3]) / (1e-3 * step)
                if abs(fp) > 0:
                    t = np.conj(fp) / abs(fp)
                    if abs(chord) > 0 and (t * np.conj(chord)).real < 0:
                        t = -t
                    d = t
        except Exception:
            pass
        if abs(d) == 0:
            break
        for _try in range(6):                      # strongly curved near nodes: halve the step
            pred = cur + step * d / abs(d)
            lam, res, ref2 = _refine(fam, pred, ref, step=0.2 * step, iters=10)
            if res <= accept and abs(lam - pred) <= 0.5 * step and abs(lam - cur) >= 0.3 * step:
                break
            step *= 0.5
        else:
            _extend.reason = f"corrector failed at {cur:.4f} (res {res:.1e}, |lam-pred|/step {abs(lam-pred)/step:.2f}, |lam-cur|/step {abs(lam-cur)/step:.2f})"
            break
        if not (x0 <= lam.real <= x1 and y0 <= lam.imag <= y1):
            _extend.reason = "window edge"
            break
        if (k == 0 or k % check_every == check_every - 1) and dbp > 3 * cell:
            if not _has_saddle(fam, lam):
                del new[last_ok:]                 # roll back the points added since the last check
                _extend.reason = f"no saddle at {lam:.4f}"
                break
            last_ok = len(new) + 1
        own = np.asarray(run[:-3] + new[:-3], dtype=complex)
        if len(own) and np.min(np.abs(own - lam)) < 0.3 * step:
            _extend.reason = f"ran back over its own curve at {lam:.4f}"
            break
        if len(others) and dbp > 3 * cell:          # near a node branches are tangent: no merging
            seg_dir = None
            if OSA is not None and len(OSA):
                dseg, _kk, qseg = _seg_nearest(OSA, OSB, lam)
                j = int(np.argmin(np.abs(others - lam)))
                near_pt, near_d = qseg, dseg
                seg_dir = OSB[_kk] - OSA[_kk]
            else:
                j = int(np.argmin(np.abs(others - lam)))
                near_pt, near_d = others[j], abs(others[j] - lam)
            parallel = True
            if seg_dir is not None and abs(seg_dir) > 0 and abs(lam - cur) > 0:
                # a TRANSVERSAL curve is a crossing, not the same wall (at a crossing on the real axis
                # of a real family two mirror walls even have equal P^2)
                u1, u2 = (lam - cur) / abs(lam - cur), seg_dir / abs(seg_dir)
                parallel = abs((u1 * np.conj(u2)).real) > 0.9
            if near_d < 0.4 * step + 0.05 * cell and parallel:
                # merge only into the SAME wall; a different wall met here is a crossing: go on
                try:
                    fo, _ = factors(fam, complex(others[j]))
                except Exception:
                    fo = []
                P2 = ref2[3]
                # only the period that is REAL at that point is that curve's wall; the same period of
                # our own wall is of course also present there (lam is close) and must not count
                fo = [f for f in fo if f[3].real > 0 and abs(f[3].imag) < 1e-4 * abs(f[3])]
                if any(abs(f[3] - P2) < 1e-3 * (abs(f[3]) + abs(P2)) for f in fo):
                    new.append(complex(near_pt))
                    _extend.reason = f"merged into another curve at {complex(near_pt):.4f}"
                    break
        new.append(lam)
        prev, cur, ref = cur, lam, ref2
    return new


def _seg_nearest(segA, segB, p):
    """nearest points of the segments [A_k, B_k] to p: (distance, index, point)"""
    d = segB - segA
    L2 = np.where(np.abs(d) ** 2 > 0, np.abs(d) ** 2, 1.0)
    tt = np.clip(((p - segA) * np.conj(d)).real / L2, 0.0, 1.0)
    q = segA + tt * d
    k = int(np.argmin(np.abs(q - p)))
    return abs(q[k] - p), k, q[k]


def _trim_duplicates(fam, kept, cell, tol_cells=0.25):
    """Continuations of two branches of the same wall may run along each other (a wall that goes
    around a node is continued from both sides).  Trim END segments that duplicate another curve:
    within tol of its POLYLINE, parallel, and on the same wall (a common vanishing period P^2).
    Tangent walls with different periods (near a node) and transversal crossings are kept."""
    tol = tol_cells * cell

    def vanishing(l):
        try:
            fs, _ = factors(fam, l)
        except Exception:
            return []
        # loose: the nearest point of the other curve lies on a chord between two wall points
        return [f[3] for f in fs if f[3].real > 0 and abs(f[3].imag) < 1e-3 * abs(f[3])]

    def tangent(z, k, w=3):
        t = z[min(k + w, len(z) - 1)] - z[max(k - w, 0)]
        return t / abs(t) if abs(t) > 0 else 1.0

    for i in range(len(kept)):
        segs = []
        for j, r2 in enumerate(kept):
            if j == i or len(r2) < 2:
                continue
            z2 = np.asarray(r2, dtype=complex)
            segs.append((z2[:-1], z2[1:]))
        if not segs:
            continue
        SA = np.concatenate([a for a, _ in segs]); SB = np.concatenate([b for _, b in segs])
        run = np.asarray(kept[i], dtype=complex)

        def dup(k):
            dist, kk, q = _seg_nearest(SA, SB, run[k])
            if dist >= tol:
                return False
            to = SB[kk] - SA[kk]
            if abs(to) > 0 and abs((tangent(run, k) * np.conj(to / abs(to))).real) < 0.95:
                return False                                  # transversal: a crossing
            A, Bv = vanishing(run[k]), vanishing(q)
            return any(abs(a - b) < 1e-3 * (abs(a) + abs(b)) for a in A for b in Bv)

        a, b = 0, len(run)
        while a < b - 2 and dup(a) and dup(a + 1):
            a += 1
        while b - 1 > a + 2 and dup(b - 1) and dup(b - 2):
            b -= 1
        kept[i] = list(run[a:b])
    return kept


def _prune_detours(fam, kept, cell, bps, angle_deg=25.0, reach=3):
    """A contour can leave a wall for a short detour along the zero line of a neighbouring period
    that is not a wall and come back (verification samples every few cells and misses it).  At
    every sharp turn the vertex and its neighbours (up to `reach` on each side) are checked by the
    tracer; vertices without a saddle connection are removed and the curve is split there.
    Afterwards pieces lying entirely on other curves are dropped."""
    cosmax = np.cos(np.radians(angle_deg))
    out = []
    n_cut = 0
    for run in kept:
        z = np.asarray(run, dtype=complex)
        if len(z) < 3:
            out.append(list(z)); continue
        bad = np.zeros(len(z), bool)
        checked = {}
        def ok(k):
            if k not in checked:
                checked[k] = _has_saddle(fam, z[k])
            return checked[k]
        for k in range(1, len(z) - 1):
            u, v = z[k] - z[k - 1], z[k + 1] - z[k]
            if abs(u) == 0 or abs(v) == 0:
                continue
            if (u.real * v.real + u.imag * v.imag) / (abs(u) * abs(v)) > cosmax:
                continue
            if min([abs(z[k] - b) for b in bps] + [np.inf]) < 1.5 * cell:
                continue
            for j in range(max(0, k - reach), min(len(z), k + reach + 1)):
                if not ok(j):
                    bad[j] = True
        if not bad.any():
            out.append(list(z)); continue
        n_cut += 1
        piece = []
        for k in range(len(z)):
            if bad[k]:
                if len(piece) >= 2:
                    out.append(piece)
                piece = []
            else:
                piece.append(z[k])
        if len(piece) >= 2:
            out.append(piece)
    # drop pieces that lie entirely on other curves
    final = []
    for i, run in enumerate(out):
        others = [r for j, r in enumerate(out) if j != i and len(r) > 1]
        if others:
            SA = np.concatenate([np.asarray(r[:-1]) for r in others])
            SB = np.concatenate([np.asarray(r[1:]) for r in others])
            if all(_seg_nearest(SA, SB, l)[0] < 0.5 * cell for l in run):
                out[i] = []
                continue
        final.append(run)
    return [r for r in final if len(r) >= 2], n_cut


def _split_corners(kept, cell, bps, angle_deg=35.0, w=2):
    """Split curves at CORNERS (direction turns by more than angle_deg between the chords over +-w
    points), away from branch points: a curve that turns at a crossing onto another wall hides the
    free end of that wall; after the split the duplicate part is trimmed and the end continued."""
    cmin = math.cos(math.radians(angle_deg))
    out = []
    for run in kept:
        z = list(run)
        cuts = []
        for k in range(w, len(z) - w):
            if min([abs(z[k] - b) for b in bps] + [np.inf]) < 1.5 * cell:
                continue
            d1, d2 = z[k] - z[k - w], z[k + w] - z[k]
            if abs(d1) > 0 and abs(d2) > 0 and (d2 * np.conj(d1)).real < cmin * abs(d1) * abs(d2):
                if not cuts or k - cuts[-1] > 2 * w:
                    cuts.append(k)
        start = 0
        for k in cuts:
            out.append(z[start:k + 1]); start = k
        out.append(z[start:])
    return [r for r in out if len(r) >= 2]


def _factor_seeds(xs, ys, FS, match_tol=0.3):
    """Points where SOME period (not only the one closest to real) becomes real: for every grid edge
    the periods at its two nodes are matched by continuity of P^2, and a sign change of Im P^2 of a
    matched wall-type pair (Re P^2 > 0) gives a seed (linear interpolation) with its factor.  The
    signed min-field hides a wall that runs close to another one; these seeds do not."""
    seeds = []
    ny, nx = len(ys), len(xs)
    for iy in range(ny):
        for ix in range(nx):
            fa = FS[iy][ix]
            if not fa:
                continue
            za = complex(xs[ix], ys[iy])
            for jy, jx in ((iy, ix + 1), (iy + 1, ix)):
                if jy >= ny or jx >= nx or not FS[jy][jx]:
                    continue
                fb = FS[jy][jx]
                zb = complex(xs[jx], ys[jy])
                Pb = np.array([f[3] for f in fb])
                for f in fa:
                    Pa = f[3]
                    if Pa.real <= 0:
                        continue
                    k = int(np.argmin(np.abs(Pb - Pa)))
                    if abs(Pb[k] - Pa) > match_tol * abs(Pa) or Pb[k].real <= 0:
                        continue
                    ga, gb = Pa.imag, Pb[k].imag
                    if ga == 0 or gb == 0 or (ga > 0) == (gb > 0):
                        continue
                    t = ga / (ga - gb)
                    seeds.append((za + t * (zb - za), f))
    return seeds


def _march(fam, lam, f, cell, bps, window, accept, others, nsteps=10):
    """Points along the zero set of the factor f from lam in both directions WITHOUT saddle checks
    (to mark a rejected wall-candidate, so that its other seeds are not traced again)."""
    pts = [lam]
    g0 = _g(fam, lam, f)
    if g0 is None:
        return pts
    g1 = _g(fam, lam + 1e-3 * cell, f)
    if g1 is None:
        return pts
    fp = (g1[1][3] - g0[1][3]) / (1e-3 * cell)
    if fp == 0:
        return pts
    t = np.conj(fp) / abs(fp)
    for sgn in (1, -1):
        cur, ref = lam, g0[1]
        for _ in range(nsteps):
            l2, res, ref2 = _refine(fam, cur + sgn * 0.5 * cell * t, ref, step=0.1 * cell, iters=6)
            if res > accept or abs(l2 - cur) < 0.2 * cell:
                break
            t2 = (l2 - cur) / abs(l2 - cur)
            t = t2 if sgn == 1 else -t2
            pts.append(l2); cur, ref = l2, ref2
    return pts


def _recover_hidden(fam, kept, seeds, cell, bps, window, accept, max_new=200):
    """Trace the walls whose seeds are not covered by the curves found so far."""
    def covered(l, curves, extra, tol):
        segs = [(np.asarray(r[:-1], complex), np.asarray(r[1:], complex)) for r in curves if len(r) > 1]
        if segs:
            SA = np.concatenate([a for a, _ in segs]); SB = np.concatenate([b for _, b in segs])
            if _seg_nearest(SA, SB, l)[0] < tol:
                return True
        return bool(extra) and np.min(np.abs(np.asarray(extra) - l)) < tol
    rejected = []
    n_new = n_rej = 0
    seeds = sorted(seeds, key=lambda sf: (sf[0].real, sf[0].imag))
    for lam0, f in seeds:
        if n_new >= max_new:
            break
        if min([abs(lam0 - b) for b in bps] + [np.inf]) < 1.5 * cell:
            continue
        if covered(lam0, kept, rejected, 1.0 * cell):
            continue
        lam, res, f2 = _refine(fam, lam0, f, step=0.25 * cell, iters=8)
        if res > accept or abs(lam - lam0) > cell or f2 is None:
            continue
        if covered(lam, kept, rejected, 0.7 * cell):
            continue
        if not _has_saddle(fam, lam):
            rejected += _march(fam, lam, f2, cell, bps, window, accept, kept)
            n_rej += 1
            continue
        # a hidden wall: trace it both ways from the seed
        g0 = _g(fam, lam, f2); g1 = _g(fam, lam + 1e-3 * cell, f2)
        if g0 is None or g1 is None:
            continue
        fp = (g1[1][3] - g0[1][3]) / (1e-3 * cell)
        if fp == 0:
            continue
        t = np.conj(fp) / abs(fp)
        others = [r for r in kept if len(r) > 1]
        fwd = _extend(fam, [lam - 0.3 * cell * t, lam], cell, bps, window, accept, others=others)
        bwd = _extend(fam, [lam + 0.3 * cell * t, lam], cell, bps, window, accept, others=others)
        run = list(bwd[::-1]) + [lam] + list(fwd)
        if len(run) >= 3:
            kept.append(run); n_new += 1
    return kept, n_new, n_rej


def wall_curves(fam, window, grid=150, verify=3, accept=1e-5, min_points=4, progress=False,
                extend=True, zoom_nodes=False, zoom_cells=8, zoom_grid=70, seeds_all=True, bps=None):
    """Wall curves in the window (xmin, xmax, ymin, ymax).  Returns (curves, report).

    1. zero contour of the signed field on the grid, vertices moved onto the walls by Newton
       (moves larger than 0.75 cell = a jump to a neighbouring wall: the run is split there);
    2. tracer verification along every run (cut where there is no saddle connection);
    3. continuation from both ends of every run (predictor-corrector on the same factor), which
       follows a wall into a branch point and stops on meeting another curve -- this replaces the
       grid where the grid cannot resolve the walls (near nodes the periods are small);
    4. short pieces touching no branch point are removed.
    zoom_nodes=True additionally runs local grids around the branch points (off by default: the
    continuation reaches the nodes, and local grids only duplicate the curves)."""
    x0, x1, y0, y1 = window
    cell = max((x1 - x0), (y1 - y0)) / (grid - 1)
    bps = [b for b in (wall_branch_points(fam) if bps is None else bps) if x0 - cell <= b.real <= x1 + cell and y0 - cell <= b.imag <= y1 + cell]
    runs, resid_all, cell = _runs_from_grid(fam, window, grid, accept, min_points, progress, bps=bps)
    kept, dropped = _verify_runs(fam, runs, cell, bps, verify, min_points, spacing=max(4 * cell, (x1 - x0) / 40))
    n_zoom = 0
    if zoom_nodes and bps:
        for b in bps:
            hw = zoom_cells * cell
            loc, rl, cl = _runs_from_grid(fam, (b.real - hw, b.real + hw, b.imag - hw, b.imag + hw),
                                          zoom_grid, accept, 3)
            kz, dz = _verify_runs(fam, loc, cl, bps, verify, 3, spacing=4 * cl, bp_radius=1.5)
            kept += kz; dropped += dz; n_zoom += len(kz); resid_all += rl
    n_ext = 0
    if extend:
        # several passes: an end can only merge into a piece that exists already
        done = set()
        for _pass in range(3):
            grew = False
            for idx, run in enumerate(kept):
                for side in (0, 1):
                    seq = run if side == 1 else run[::-1]
                    key = (idx, side, complex(np.round(seq[-1], 9)))
                    if key in done or min([abs(seq[-1] - b) for b in bps] + [np.inf]) < 0.05 * cell:
                        continue
                    done.add(key)
                    others = [r2 for j, r2 in enumerate(kept) if j != idx and len(r2) > 1]
                    ext = _extend(fam, seq, cell, bps, window, accept, others=others)
                    if ext:
                        n_ext += 1; grew = True
                        if side == 1:
                            run.extend(ext)
                        else:
                            run[:0] = ext[::-1]
            if not grew:
                break
    kept = _trim_duplicates(fam, kept, cell)
    # junctions: an end left within 3 cells of another curve after trimming is joined to it
    for i, run in enumerate(kept):
        segs = [(np.asarray(r2[:-1], complex), np.asarray(r2[1:], complex)) for j, r2 in enumerate(kept)
                if j != i and len(r2) > 1]
        if not segs or len(run) < 2:
            continue
        SA = np.concatenate([a for a, _ in segs]); SB = np.concatenate([b for _, b in segs])
        for k in (0, -1):
            e = run[k]
            if min([abs(e - b) for b in bps] + [np.inf]) < 0.2 * cell:
                continue
            d, _, q = _seg_nearest(SA, SB, e)
            if 0 < d < 3 * cell:
                if k == 0:
                    run.insert(0, complex(q))
                else:
                    run.append(complex(q))
    def _len(run):
        return sum(abs(run[i + 1] - run[i]) for i in range(len(run) - 1))
    def _touch(run):
        return min([abs(run[k] - b) for b in bps for k in (0, -1)] + [np.inf]) < 0.1 * cell
    n0 = len(kept)
    kept = [run for run in kept if _len(run) >= 6 * cell or _touch(run)]
    dropped += n0 - len(kept)
    # walls hidden by the signed min-field (another wall close by): seeds of every period
    n_hidden = n_rejected = n_detours = 0
    if seeds_all and extend:
        xs_, ys_, FS_ = _runs_from_grid.last_factors
        seeds = _factor_seeds(xs_, ys_, FS_)
        kept, n_hidden, n_rejected = _recover_hidden(fam, kept, seeds, cell, bps, window, accept)
    kept = _split_corners(kept, cell, bps)
    kept = _trim_duplicates(fam, kept, cell)
    # final gap filling: the cleanups above (trimming duplicates, dropping short pieces) can remove
    # the piece an end had merged into; every end that is neither at a node nor at the window edge
    # is continued once more, along its own wall, against the final set of curves
    if extend:
        edge = lambda z: min(z.real - x0, x1 - z.real, z.imag - y0, y1 - z.imag) < 1.5 * cell
        for _pass in range(2):
            grew = False
            for idx, run in enumerate(kept):
                for side in (0, 1):
                    seq = run if side == 1 else run[::-1]
                    e = seq[-1]
                    if edge(e) or min([abs(e - b) for b in bps] + [np.inf]) < 0.05 * cell or len(seq) < 2:
                        continue
                    others = [r2 for j, r2 in enumerate(kept) if j != idx and len(r2) > 1]
                    ext = _extend(fam, seq, cell, bps, window, accept, others=others)
                    if ext:
                        grew = True; n_ext += 1
                        if side == 1:
                            run.extend(ext)
                        else:
                            run[:0] = ext[::-1]
            if not grew:
                break
        kept = _trim_duplicates(fam, kept, cell)
        # detours onto the zero line of a neighbouring non-wall period
        kept, n_detours = _prune_detours(fam, kept, cell, bps)
        # free ends: drop end vertices that are not on a wall (no saddle connection) or that turn
        # back (hairpin) -- a vertex can be left on the zero set of a neighbouring period that is
        # not a wall (z^2+λ+i/z near λ = -0.9: three periods vanish within 0.05 there)
        for run in kept:
            for k in (0, -1):
                for _ in range(3):
                    if len(run) < 3:
                        break
                    e, a, b = run[k], run[k + 1 if k == 0 else k - 1], run[k + 2 if k == 0 else k - 2]
                    if edge(e) or min([abs(e - bp) for bp in bps] + [np.inf]) < 0.05 * cell:
                        break
                    u, v = a - e, b - a
                    hairpin = abs(u) > 0 and abs(v) > 0 and (u.real * v.real + u.imag * v.imag) < 0
                    if hairpin or not _has_saddle(fam, e):
                        run.pop(k)
                    else:
                        break
        # last: close the small gaps the trimming may leave at junctions (end -> nearest point of
        # another curve, if closer than 1.5 cells)
        for i, run in enumerate(kept):
            segs = [(np.asarray(r2[:-1], complex), np.asarray(r2[1:], complex)) for j, r2 in enumerate(kept)
                    if j != i and len(r2) > 1]
            if not segs or len(run) < 2:
                continue
            SA = np.concatenate([a for a, _ in segs]); SB = np.concatenate([b for _, b in segs])
            for k in (0, -1):
                e = run[k]
                if edge(e) or min([abs(e - b) for b in bps] + [np.inf]) < 0.05 * cell:
                    continue
                d, _, q = _seg_nearest(SA, SB, e)
                if 1e-12 < d < 1.5 * cell:
                    if k == 0:
                        run.insert(0, complex(q))
                    else:
                        run.append(complex(q))
    def _dedup(run):
        out = [run[0]]
        for l in run[1:]:
            if abs(l - out[-1]) > 1e-9 * max(1.0, abs(l)):
                out.append(l)
        return out
    kept = [_dedup(run) for run in kept if len(run) >= 2]
    kept = [np.array([[l.real, l.imag] for l in run]) for run in kept if len(run) >= 2]
    report = {"n_curves": len(kept), "n_points": int(sum(len(c) for c in kept)), "dropped": dropped,
              "extended_ends": n_ext, "zoom_pieces": n_zoom,
              "hidden_walls": n_hidden, "rejected_seeds": n_rejected, "detours_cut": n_detours,
              "median_residual": float(np.median(resid_all)) if resid_all else None, "grid": grid}
    # conjugation symmetry (families with real coefficients): diagnostic
    try:
        n1, d1 = fam(0.3 + 0.7j); n2, d2 = fam(0.3 - 0.7j)
        real_fam = np.allclose(np.conj(n1), n2) and np.allclose(np.conj(d1), d2)
    except Exception:
        real_fam = False
    if real_fam and kept:
        Zs = [c[:, 0] + 1j * c[:, 1] for c in kept]
        SA = np.concatenate([z[:-1] for z in Zs]); SB = np.concatenate([z[1:] for z in Zs])
        report["asymmetry"] = float(max(_seg_nearest(SA, SB, np.conj(z))[0] for z in np.concatenate(Zs)))
    return kept, report

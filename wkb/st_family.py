"""Shapiro-Tater family of arXiv 2203.16889 in the t-plane, J = n+1, hbar = 1:
    y'' = Q y,  Q(x; t) = x^4 + t x^2 + 2(n+1) x + Lambda_k(t),  Lambda = lambda + t^2/4,
lambda_k(t) the eigenvalues of the 4-diagonal matrix M_n(t) (1.5) (quasi-polynomial eigenfunctions).
The family is (n+1)-valued in t; sheet k = k-th eigenvalue in lexicographic order (Re, then Im).
Landmarks: zeros of D_n(t) = disc_lambda det(M_n(t) - lambda) (degenerate spectrum, the
Shapiro-Tater points) and zeros of prod_k disc_x Q_k (two turning points merge)."""
import numpy as np
import param_plane as pp


def M(n, t):
    A = np.zeros((n + 1, n + 1), complex)
    for k in range(n + 1):                 # L x^k = k(k-1) x^{k-2} + t k x^{k-1} + 2(k-n) x^{k+1}
        if k >= 2:
            A[k - 2, k] = k * (k - 1)
        if k >= 1:
            A[k - 1, k] = t * k
        if k + 1 <= n:
            A[k + 1, k] = 2 * (k - n)
    return A


def eig_sorted(n, t):
    ev = np.linalg.eigvals(M(n, t))
    return ev[np.lexsort((np.round(ev.imag, 9), np.round(ev.real, 9)))]


_CACHE = {}


def eig_continued(n, t, steps=None):
    key = (n, complex(t), steps)
    if key in _CACHE:
        return _CACHE[key]
    if len(_CACHE) > 200000:
        _CACHE.clear()
    _CACHE[key] = val = _eig_continued(n, t, steps)
    return val


def _eig_continued(n, t, steps=None):
    """Eigenvalues continued from t = 0 along the segment [0, t] (nearest matching).
    Sheet k = k-th eigenvalue of M_n(0) in lexicographic order; the cuts are the rays from the
    zeros of D_n(t) away from the origin."""
    cur = eig_sorted(n, 0j)
    N = steps or max(8, int(12 * abs(t)) + 8)
    for j in range(1, N + 1):
        ev = np.linalg.eigvals(M(n, t * j / N))
        used = set(); nxt = np.empty_like(cur)
        for i in np.argsort([np.min(np.abs(ev - c)) for c in cur]):
            d = np.abs(ev - cur[i]); d[list(used)] = np.inf
            m = int(np.argmin(d)); used.add(m); nxt[i] = ev[m]
        cur = nxt
    return cur


def family(n, k, sheets="continued"):
    def fam(t):
        lam = (eig_continued(n, t) if sheets == "continued" else eig_sorted(n, t))[k]
        Lam = lam + t * t / 4
        return [1, 0, t, 2 * (n + 1), Lam], [1]
    return fam


def charpoly(n, t):
    return np.poly(M(n, t))


def D(n, t):
    p = charpoly(n, t)
    return pp._sylvester_res(p, np.polyder(p))


def coalesce(n, t):
    out = 1.0 + 0j
    for lam in np.linalg.eigvals(M(n, t)):
        q = np.array([1, 0, t, 2 * (n + 1), lam + t * t / 4])
        out *= pp._sylvester_res(q, np.polyder(q))
    return out


def roots_of(f, radius, K=512):
    c = pp._recover_poly(f, 0j, radius, K=K, rtol=1e-11)
    return np.roots(c) if c is not None and len(c) > 1 else np.array([])


def landmarks(n):
    R = 3.0 * (n + 1) ** (2 / 3)
    d = roots_of(lambda t: D(n, t), R)
    c = roots_of(lambda t: coalesce(n, t), R)
    return d, c

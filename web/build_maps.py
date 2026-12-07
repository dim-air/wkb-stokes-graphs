"""Precompute the gray-line maps for the web page (web/index.html).

    cd web && python3 build_maps.py                 # all three families
    cd web && python3 build_maps.py cubic quartic   # some of them

Writes web/data/<family>.json: expr, consts, window, grid, landmarks (triple points) and curves
(per gray line: a, lam, c, d as [Re...], [Im...] arrays, rounded to 1e-10).
Uses wkb/gray_lines.py unchanged; numbers are the same as in explore_gray.py.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "wkb"))
import gray_lines as gl  # noqa: E402

FAMILIES = {
    "cubic": dict(title="cubic", expr="x**3 + a*x + lam", consts={},
                  window=(-3, 3, -3, 3), grid=60),
    "quartic": dict(title="quartic", expr="x**4 + a*x**2 + 2*x + lam", consts={},
                    window=(-7.42, 6.22, -6.82, 6.82), grid=60),
    "sextic": dict(title="sextic (arXiv:2606.30357)",
                   expr="(x**4 + 2*(s2*a)*x**3 + ((s2*a)**2 - 2*M - 3)*x**2 - lam*x + n**2)/(4*x**2)",
                   consts={"s2": 1.4142135623730951, "M": 17.5, "n": 9},
                   window=(-12, 12, -12, 12), grid=100),
}


def ri(z, nd=10):
    """[Re...], [Im...] rounded to nd decimals (None: full precision)"""
    z = np.asarray(z, dtype=complex).ravel()
    if nd is None:
        return [z.real.tolist(), z.imag.tolist()]
    return [np.round(z.real, nd).tolist(), np.round(z.imag, nd).tolist()]


def curve_json(cv, landmarks):
    """a, lam, c, d of one gray line rounded to 1e-10, except an end at a triple point: there the
    zeros split like (error)^(1/3), so rounding a to 1e-10 would separate them by ~5e-4, beyond the
    1e-4 clustering of stokes_wkb.rational; that end keeps full precision."""
    out = {k: ri(cv[k]) for k in ("a", "lam", "c", "d")}
    lms = np.asarray(landmarks, dtype=complex)
    for e in (0, -1):
        if len(lms) and np.min(np.abs(lms - cv["a"][e])) < 1e-9 * max(1, abs(cv["a"][e])):
            for k in ("a", "lam", "c", "d"):
                z = complex(cv[k][e])
                out[k][0][e], out[k][1][e] = z.real, z.imag
    return out


def build(name):
    F = FAMILIES[name]
    fam = gl.family(F["expr"], **F["consts"])
    t0 = time.time()
    curves, rep = gl.gray_lines(fam, F["window"], grid=F["grid"], progress=True)
    dt = time.time() - t0
    if rep["free_ends"]:
        print(f"WARNING {name}: free ends {rep['free_ends']}")
    out = dict(name=name, title=F["title"], expr=F["expr"], consts=F["consts"], window=list(F["window"]),
               grid=F["grid"], landmarks=ri(rep["landmarks"], None), n_free_ends=len(rep["free_ends"]),
               curves=[curve_json(cv, rep["landmarks"]) for cv in curves])
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    path = os.path.join(HERE, "data", name + ".json")
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"{name}: {len(curves)} curves, {len(rep['landmarks'])} landmarks, "
          f"{len(rep['free_ends'])} free ends, {dt:.0f} s -> {path} ({os.path.getsize(path) // 1024} KB)")


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(FAMILIES)):
        build(n)

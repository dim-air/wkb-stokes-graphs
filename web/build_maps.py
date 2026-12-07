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


def ri(z):
    z = np.asarray(z, dtype=complex).ravel()
    return [np.round(z.real, 10).tolist(), np.round(z.imag, 10).tolist()]


def build(name):
    F = FAMILIES[name]
    fam = gl.family(F["expr"], **F["consts"])
    t0 = time.time()
    curves, rep = gl.gray_lines(fam, F["window"], grid=F["grid"], progress=True)
    dt = time.time() - t0
    if rep["free_ends"]:
        print(f"WARNING {name}: free ends {rep['free_ends']}")
    out = dict(name=name, title=F["title"], expr=F["expr"], consts=F["consts"], window=list(F["window"]),
               grid=F["grid"], landmarks=ri(rep["landmarks"]), n_free_ends=len(rep["free_ends"]),
               curves=[dict(a=ri(cv["a"]), lam=ri(cv["lam"]), c=ri(cv["c"]), d=ri(cv["d"])) for cv in curves])
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    path = os.path.join(HERE, "data", name + ".json")
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"{name}: {len(curves)} curves, {len(rep['landmarks'])} landmarks, "
          f"{len(rep['free_ends'])} free ends, {dt:.0f} s -> {path} ({os.path.getsize(path) // 1024} KB)")


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(FAMILIES)):
        build(n)

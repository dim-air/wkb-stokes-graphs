"""Quality audit of a computed wall map (pickle written by demo_walls.py).

    python3 audit_walls.py out/try/p1_quartic.pkl [...]

For every map:
  * symmetry: for families with real coefficients the map must be symmetric under conjugation;
    reports the largest distance from a point to the mirrored curves;
  * dangling ends: curve ends that are neither at a branch point nor at the window edge.  For each,
    the SAME wall (same period P^2) is continued beyond the end exactly as the builder does:
    'genuine end' if the saddle connection disappears there (a wall can end on another wall, where
    its connection runs into a third turning point), 'gap' if it joins another piece, 'MISSING PIECE'
    if it continues;
  * short pieces (< 6 cells) not touching a branch point.
"""
import pickle
import sys

import numpy as np

import param_plane as pp
from wkb_expr import qparse


def audit(path):
    D = pickle.load(open(path, "rb"))
    fam = lambda l: qparse(D["expr"], lam=l)
    curves, win = D["curves"], D["window"]
    cell = (win[1] - win[0]) / (D["report"].get("grid", 160) - 1)
    bps = pp.wall_branch_points(fam)
    print(f"== {D['expr']}   {len(curves)} curves, window {np.round(win, 3)}")
    Z = [c[:, 0] + 1j * c[:, 1] for c in curves]
    allz = np.concatenate(Z)
    # symmetry
    n1, d1 = fam(0.3 + 0.7j); n2, d2 = fam(0.3 - 0.7j)
    if np.allclose(np.conj(n1), n2) and np.allclose(np.conj(d1), d2):
        segA = np.concatenate([z[:-1] for z in Z]); segB = np.concatenate([z[1:] for z in Z])
        worst, wz = 0.0, None
        for z in allz[::3]:
            d, _, _ = pp._seg_nearest(segA, segB, np.conj(z))
            if d > worst:
                worst, wz = d, z
        print(f"   symmetry: max distance to the mirror image {worst:.2e}" + (f" at {wz:.3f}" if worst > 0.5 * cell else "  OK"))
    # dangling ends
    edge = lambda z: min(z.real - win[0], win[1] - z.real, z.imag - win[2], win[3] - z.imag) < 1.5 * cell
    node = lambda z: min([abs(z - b) for b in bps] + [np.inf]) < 0.2 * cell
    n_dang = 0
    for k, z in enumerate(Z):
        for end, prev in ((z[-1], z[max(0, len(z) - 4)]), (z[0], z[min(len(z) - 1, 3)])):
            if edge(end) or node(end):
                continue
            n_dang += 1
            # probe beyond the end along the SAME wall (same period), as the builder does
            seq = list(z) if end == z[-1] else list(z[::-1])
            others = [r2 for j, r2 in enumerate(Z) if j != k and len(r2) > 1]
            ext = pp._extend(fam, seq, cell, bps, win, 1e-5, others=others)
            reason = pp._extend.reason
            # extension points that are not already drawn by other curves
            segs = [(np.asarray(r2[:-1]), np.asarray(r2[1:])) for j, r2 in enumerate(Z) if j != k and len(r2) > 1]
            SA = np.concatenate([a for a, _ in segs]); SB = np.concatenate([b for _, b in segs])
            new_pts = [l for l in ext if pp._seg_nearest(SA, SB, l)[0] > 0.5 * cell]
            if len(ext) >= 3 and not new_pts:
                verdict = f"covered: continues along an existing curve ({reason})"
            elif len(new_pts) >= 3 and not reason.startswith("no saddle"):
                verdict = (f"MISSING PIECE: {len(new_pts)} undrawn wall points, from {new_pts[0]:.4f} "
                           f"to {new_pts[-1]:.4f} ({reason})")
            elif reason.startswith("merged"):
                verdict = f"gap: joins another piece of the same wall ({reason})"
            else:
                verdict = f"genuine end ({reason})"
            print(f"   dangling end of curve {k} at {end:.4f}: {verdict}")
    if n_dang == 0:
        print("   no dangling ends")
    # short pieces
    short = [k for k, z in enumerate(Z) if np.sum(np.abs(np.diff(z))) < 6 * cell
             and not (node(z[0]) or node(z[-1]))]
    print(f"   short pieces: {short if short else 'none'}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        audit(p)

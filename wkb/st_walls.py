"""Walls in the t-plane of the Shapiro-Tater family (st_family.py), one sheet per run.
    python3 st_walls.py n k [grid]     -> out/st/n{n}_sheet{k}.pkl"""
import sys, pickle, os, time
import numpy as np
import stokes_wkb as sw
import param_plane as pp
import st_family as S

n, k = int(sys.argv[1]), int(sys.argv[2])
grid = int(sys.argv[3]) if len(sys.argv) > 3 else 160
d, c = S.landmarks(n)
pts = list(d) + list(c)
cen, R = sw.auto_box(pts, factor=1.35, minimum=1.0)
cen = 0j
win = (-R, R, -R, R)
fam = S.family(n, k)
# landmarks that belong to this sheet: merging turning points of Q_k, or an eigenvalue collision
def on_sheet(t):
    if any(abs(t - x) < 1e-9 for x in d):
        return True
    num, _ = fam(t)
    q = np.array(num)
    return abs(pp._sylvester_res(q, np.polyder(q))) < 1e-6 * max(1.0, abs(t)) ** 6
bps = [t for t in pts if on_sheet(t)]
t0 = time.time()
curves, rep = pp.wall_curves(fam, win, grid=grid, bps=bps)
rep["time"] = time.time() - t0
os.makedirs("out/st", exist_ok=True)
pickle.dump({"expr": f"ST n={n} sheet {k}", "n": n, "sheet": k, "curves": curves, "report": rep,
             "window": win, "D": d, "coalesce": c, "bps": bps},
            open(f"out/st/n{n}_sheet{k}.pkl", "wb"))
print(n, k, rep, "bps on sheet:", np.round(bps, 3))

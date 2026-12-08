"""Basin radius r_B of full employment under the rule, sets A, W, V (constant gain 0.05).

r_B is the smallest relative shock to the forecasts (c^e, L^e) after which learning does not
return to full employment. round5.py estimates it by bisection along 24 directions, which
assumes that tipping is monotone along each ray and can miss the direction of the saddle E_1.
Here each direction is scanned outward from the full-employment point, with no such assumption,
on a finer set of directions, and the first tipping radius is then refined by bisection between
the last radius that returns and the first that does not.

Usage: python basin_radius.py A     (or W, or V)
"""
import sys
import numpy as np
sys.path.insert(0, '.')
from floor_trap2 import BFkink

P = dict(A=dict(sig=0.5, beta=0.98, gf=1.03, ibar=0.02, d=0.012, n=6, phi=8),
         W=dict(sig=0.5, beta=0.98, gf=1.04, ibar=0.08, d=0.02, n=6, phi=8),
         V=dict(sig=0.7, beta=0.98, gf=1.04, ibar=0.06, d=0.02, n=3, phi=3 + 3 / 7 + 2))
case = sys.argv[1]
m = BFkink(**P[case])
vf = np.array([m.cf, 1.0])
z = [L for L in m.roots if L < m.Lkink]
v1, _ = m.ss(z[0])
v2, _ = m.ss(z[-1])
rel1 = v1 / vf - 1
d1 = float(np.linalg.norm(rel1))
ang1 = float(np.degrees(np.arctan2(rel1[1], rel1[0])) % 360)
GAIN = 0.05


def run(v, T=40000):
    """Learning under the rule from forecasts v: 'full', 'trap' or 'none' (neither within T)."""
    v = np.array(v, float)
    for t in range(T):
        cc, L, _, _ = m.temp_eq(*v)
        v = v + GAIN * (np.array([cc, L]) - v)
        if t >= 200:
            if np.linalg.norm(v - vf) < 1e-7:
                return 'full'
            if np.linalg.norm(v - v2) < 1e-7:
                return 'trap'
    return 'none'


def shock(x, deg):
    th = np.radians(deg)
    return vf * (1 + x * np.array([np.cos(th), np.sin(th)]))


def first_tip(deg, radii):
    """First radius on the list that does not return to full employment, and the one before it."""
    prev = 0.0
    for x in radii:
        out = run(shock(x, deg))
        if out != 'full':
            return prev, x, out
        prev = x
    return None


def refine(deg, lo, hi, it=14):
    for _ in range(it):
        mid = (lo + hi) / 2
        if run(shock(mid, deg)) != 'full':
            hi = mid
        else:
            lo = mid
    return hi


print(case, P[case])
print(f' saddle E_1: relative distance from full employment {100 * d1:.4f}%, direction {ang1:.2f} deg')

# stage 1: 144 directions, radii from 0.5 to 1.5 times the distance to the saddle
radii1 = d1 * np.arange(0.50, 1.5001, 0.05)
stage1 = {}
for deg in np.arange(0, 360, 2.5):
    r = first_tip(deg, radii1)
    if r is not None:
        stage1[float(deg)] = r
best = min(stage1, key=lambda k: stage1[k][1])
print(f' stage 1: {len(stage1)} of 144 directions tip within 1.5 times the saddle distance;'
      f' directions that tip: {min(stage1):.1f} to {max(stage1):.1f} deg')
print(f' stage 1: smallest first tipping radius {100 * stage1[best][1]:.4f}% at {best:.1f} deg')

# stage 2: finer directions around the best one, and the direction of the saddle itself
x0 = stage1[best][1]
dirs = sorted(set([round(float(a), 2) for a in np.arange(best - 12, best + 12.001, 0.25)] + [ang1]))
radii2 = x0 * np.arange(0.80, 1.0501, 0.005)
res = []
for deg in dirs:
    r = first_tip(deg, radii2)
    if r is None:
        continue
    lo, hi, out = r
    res.append((refine(deg, lo, hi), deg))
rB, degB = min(res)
print(f' stage 2: {len(dirs)} directions from {dirs[0]:.2f} to {dirs[-1]:.2f} deg, step 0.25 deg')
print(f' basin radius r_B = {100 * rB:.4f}% at {degB:.2f} deg   (saddle distance {100 * d1:.4f}%)')
on_saddle = [r for r, a in res if a == ang1]
if on_saddle:
    print(f' first tipping radius in the direction of the saddle: {100 * on_saddle[0]:.4f}%')

# check: every shock inside the ball returns to full employment
bad = 0
tested = 0
for deg in np.arange(0, 360, 1.0):
    for frac in [0.25, 0.5, 0.75, 0.9, 0.98]:
        tested += 1
        if run(shock(frac * rB, deg)) != 'full':
            bad += 1
print(f' inside check: {tested} shocks at 0.25, 0.5, 0.75, 0.9, 0.98 of r_B on 360 directions;'
      f' not returning to full employment: {bad}')

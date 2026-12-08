"""Held cuts: how far employment rises above one while the rate is held below neutral.

round5.py holds the rate at ibar - D* for N periods (D* the held-hike threshold) and reports
that the economy then returns to full employment. While the rate is held, the employment cap
L <= 1 cannot be enforced through the rate, and the pegged temporary equilibrium of round5.py
lets employment exceed one. This program repeats those runs at gain 0.05 and prints the largest
employment reached during the hold, and the outcome.

Usage: python cut_hold_employment.py A     (or W, or V)
"""
import sys
import numpy as np
sys.path.insert(0, '.')
from floor_trap2 import BFkink
from scipy.optimize import brentq

P = dict(A=dict(sig=0.5, beta=0.98, gf=1.03, ibar=0.02, d=0.012, n=6, phi=8),
         W=dict(sig=0.5, beta=0.98, gf=1.04, ibar=0.08, d=0.02, n=6, phi=8),
         V=dict(sig=0.7, beta=0.98, gf=1.04, ibar=0.06, d=0.02, n=3, phi=3 + 3 / 7 + 2))
case = sys.argv[1]
m = BFkink(**P[case])
vf = np.array([m.cf, 1.0])
z = [L for L in m.roots if L < m.Lkink]
v2, _ = m.ss(z[-1])
GAIN = 0.05


def Tpeg(v, i):
    ce, Le = v
    f = lambda L: m.F(L, ce, Le, m.ibar, i=i)
    L = brentq(f, 1e-6, 2.0, xtol=1e-15)
    _, g, q = m.blocks(L, Le, m.ibar, i)
    return np.array([q * ce, L])


def run(i, N, T=40000):
    """Hold the rate at i for N periods from full employment, then follow the rule."""
    v = vf.copy()
    Lmax = 0.0
    for t in range(T):
        if t < N:
            cc, L = Tpeg(v, i)
            Lmax = max(Lmax, L)
        else:
            cc, L, _, _ = m.temp_eq(*v)
        v = v + GAIN * (np.array([cc, L]) - v)
        if t >= max(N, 200):
            if np.linalg.norm(v - vf) < 1e-7:
                return 'full', Lmax
            if np.linalg.norm(v - v2) < 1e-7:
                return 'trap', Lmax
    return 'none', Lmax


def threshold(N, lo=0.0, hi=0.5, it=22):
    if run(m.ibar + hi, N)[0] != 'trap':
        return np.inf
    for _ in range(it):
        mid = (lo + hi) / 2
        if run(m.ibar + mid, N)[0] == 'trap':
            hi = mid
        else:
            lo = mid
    return hi


print(case, P[case], 'gain', GAIN)
for N in [4, 8, 12, 16, 20]:
    D = threshold(N)
    out, Lmax = run(m.ibar - D, N)
    print(f'  N={N:2d}  D*={100 * D:.4f} points  held cut of the same size -> {out};'
          f' largest employment during the hold {Lmax:.5f}')

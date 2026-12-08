"""Checks of the closed forms for sets A, W and V of the kinked family.

For each set this prints: the window 0 < r-g < d < rho and phi > n-a; the full-employment
Jacobian from below (analytic and by finite differences), with the determinant and trace
conditions; the steady states E_1 and E_2 from the closed forms and the relative distance from
full employment to the saddle E_1; the growth-loss identity of Theorem 5(iv); the Jacobian at
full employment while the rate is held (analytic determinant -c(n-a)/Psi against finite
differences) and its eigenvalues; and the constants K_u, K_s of Proposition 6 in relative
coordinates.

Usage: python set_checks.py
"""
import sys
import numpy as np
sys.path.insert(0, '.')
from floor_trap2 import BFkink
from scipy.optimize import brentq

P = dict(A=dict(sig=0.5, beta=0.98, gf=1.03, ibar=0.02, d=0.012, n=6, phi=8),
         W=dict(sig=0.5, beta=0.98, gf=1.04, ibar=0.08, d=0.02, n=6, phi=8),
         V=dict(sig=0.7, beta=0.98, gf=1.04, ibar=0.06, d=0.02, n=3, phi=3 + 3 / 7 + 2))
GAIN = 0.05
for name, p in P.items():
    m = BFkink(**p)
    s = m.sig
    a = (1 - s) / s
    n = m.n
    phi = m.phi
    c, g, kap, Psi = m.cf, m.gf, m.kap, m.Psi
    rho = -np.log(m.beta)
    rg = m.rg()
    print(name, p)
    print('  r-g=%.6f  d=%.4f  rho=%.6f  window 0<r-g<d<rho: %s ;  n-a=%.4f  phi>n-a: %s'
          % (rg, m.d, rho, 0 < rg < m.d < rho, n - a, phi > n - a))
    # full-employment Jacobian from below (rule regime)
    D = Psi + phi * (c + kap * g)
    mm = c * (n - a) + kap * g * (1 + n)
    J = np.array([[-c * phi / D, c * ((n - a) - phi * mm / D)], [1 / D, mm / D - 1]])
    Jn = m.jac_T(np.array([c, 1 - 1e-6]), h=1e-8) - np.eye(2)
    print('  full employment, rule: det analytic %.6f  numeric %.6f ; trace analytic %.6f  numeric %.6f'
          % (np.linalg.det(J), np.linalg.det(Jn), np.trace(J), np.trace(Jn)))
    print('    eigenvalues analytic', np.sort(np.linalg.eigvals(J).real), ' numeric', np.sort(np.linalg.eigvals(Jn).real))
    print('    trace condition phi > %.4f ; sufficient condition c(n-a+1) >= kap(1+a g): %.4f >= %.4f'
          % ((c * (n - a - 1) + kap * (1 + n * g)) / (2 * c + kap * g), c * (n - a + 1), kap * (1 + a * g)))
    # steady states from the closed forms
    L1 = np.exp(-np.log(1 + m.ibar) / (n - a))
    g1 = (m.beta * m.chi * m.gam * m.varpi * L1) ** (1 / s)
    c1 = Psi * L1 - kap * (g1 - 1)
    g2 = (m.psim / m.beta) ** (1 / (1 - s))
    L2 = (g2 / g) ** s
    c2 = Psi * L2 - kap * (g2 - 1)
    print('  E_1: L=%.6f g=%.6f ; relative distance from full employment %.4f%% (L gap %.4f%%, c gap %.4f%%)'
          % (L1, g1, 100 * np.hypot(1 - c1 / c, 1 - L1), 100 * (1 - L1), 100 * (1 - c1 / c)))
    print('  E_2: L=%.6f g=%.6f ; c_2 > sigma*kappa: %.5f > %.5f ; kink of the rule at L=%.6f ; floor reached below L=%.6f'
          % (L2, g2, c2, s * kap, m.Lkink, (m.psim / m.piw) ** (1 / n)))
    print('    roots found numerically:', [round(float(L), 6) for L in m.roots])
    print('    growth loss ln g^f - ln g_2 = %.7f ; (d-(r-g))/(1-sigma) = %.7f ; employment gap -ln L_2 = %.7f ; sigma*loss = %.7f'
          % (np.log(g) - np.log(g2), (m.d - rg) / (1 - s), -np.log(L2), s * (np.log(g) - np.log(g2))))
    # held rate: Jacobian at full employment from below
    Jp = np.array([[0, c * (n - a)], [1 / Psi, (c * (n - a) + kap * g * (1 + n)) / Psi - 1]])

    def Tpeg(v, i):
        ce, Le = v
        f = lambda L: m.F(L, ce, Le, m.ibar, i=i)
        L = brentq(f, 1e-6, 2.0, xtol=1e-15)
        _, gg, q = m.blocks(L, Le, m.ibar, i)
        return np.array([q * ce, L])

    v0 = np.array([c, 1 - 1e-6])
    h = 1e-8
    Jpn = np.column_stack([(Tpeg(v0 + h * e, m.ibar) - Tpeg(v0 - h * e, m.ibar)) / (2 * h) for e in np.eye(2)]) - np.eye(2)
    ev, V = np.linalg.eig(Jp)
    k = int(np.argmax(ev.real))
    lam = ev[k].real
    mu = ev[1 - k].real
    Winv = np.linalg.inv(V)
    wu, ws = Winv[k], Winv[1 - k]
    eu, es = V[:, k], V[:, 1 - k]
    b = (Tpeg(v0, m.ibar + 1e-6) - Tpeg(v0, m.ibar - 1e-6)) / 2e-6
    print('  held rate: det analytic -c(n-a)/Psi = %.6f  finite differences %.6f ; lambda=%.4f mu=%.4f ; 1+gain*mu=%.4f'
          % (-c * (n - a) / Psi, np.linalg.det(Jpn), lam, mu, 1 + GAIN * mu))
    S = np.diag(1 / np.array([c, 1.0]))   # relative coordinates
    Ku = abs(wu @ b) * np.linalg.norm(S @ eu)
    Ks = abs(ws @ b) * np.linalg.norm(S @ es) / abs(mu)
    print('  Proposition 6, relative coordinates: K_u=%.4f  K_s=%.4f' % (Ku, Ks))

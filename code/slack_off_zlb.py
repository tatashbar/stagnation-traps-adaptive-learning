"""A steady state with slack and a positive policy rate (not at the zero lower bound).

Example for the remark after Theorem 4: sigma = 2, beta = 0.99, g^f = 1.02, ibar = 0.06, phi = 1.5,
and a wage Phillips curve with a zero floor on nominal wage growth,
    psi(L) = max{1, pi_w * min(L/0.995, 1)^8}.
The program lists the roots of H, checks which are steady states, prints the policy rate, growth and
the eigenvalues of DT - I at each, and runs learning at gain 0.05 from forecasts below full employment.

Usage: python slack_off_zlb.py
"""
import sys
import numpy as np
sys.path.insert(0, '.')
from model import BF
from scipy.optimize import brentq


class BFpsi(BF):
    """Baseline model with a wage Phillips curve psi evaluated at the employment forecast."""
    def __init__(self, sig, beta, gf, ibar, phi, La, n, floor, gam=1.05, alpha=0.5):
        piw = beta * (1 + ibar) * gf ** (1 - sig)
        super().__init__(beta=beta, sig=sig, gam=gam, alpha=alpha, piw=piw, phi=phi, gf_target=gf, cap=True)
        self.ibar = ibar
        self.Lkink = (1 + ibar) ** (-1 / phi)
        self.La, self.n, self.floor = La, n, floor

    def psi(self, L):
        return max(self.floor, self.piw * min(L / self.La, 1.0) ** self.n)

    def blocks(self, L, Le, ib, i=None):
        if i is None:
            i = self.rate(L, ib)
        p = self.psi(Le)
        g = max(1.0, self.chi * self.gam * self.varpi * p * Le / (1 + i))
        q = (p * g ** (self.sig - 1) / (self.beta * (1 + i))) ** (1 / self.sig)
        return i, g, q

    def H(self, l):
        s = self.sig
        L = np.exp(l)
        return (s - 1) / s * (s * np.log(self.gf) + l) - np.log(self.beta) + np.log(self.psi(L)) - np.log(1 + self.rate(L, self.ibar))

    def ss(self, L):
        g = (self.beta * self.chi * self.gam * self.varpi * L) ** (1 / self.sig)
        return np.array([self.Psi * L - self.kap * (g - 1), L]), g


m = BFpsi(sig=2.0, beta=0.99, gf=1.02, ibar=0.06, phi=1.5, La=0.995, n=8.0, floor=1.0)
print('sigma=%.1f beta=%.2f gf=%.2f ibar=%.2f phi=%.1f ; pi_w=%.5f ; kink of the rule at L=%.5f ; floor psi=1'
      % (m.sig, m.beta, m.gf, m.ibar, m.phi, m.piw, m.Lkink))
vf = np.array([m.cf, 1.0])
e = np.linalg.eigvals(m.jac_T(vf - np.array([0, 1e-6]), h=1e-8) - np.eye(2))
print('full employment: L=1 growth=%.4f rate=%.4f eigenvalues of DT-I (from below) %s' % (m.gf, m.ibar, np.round(np.sort(e.real), 4)))
ls = np.linspace(-0.3, -1e-9, 60001)
hv = np.array([m.H(l) for l in ls])
idx = np.where(np.sign(hv[:-1]) * np.sign(hv[1:]) < 0)[0]
roots = sorted([np.exp(brentq(m.H, ls[j], ls[j + 1], xtol=1e-15)) for j in idx], reverse=True)
slack = None
for L in roots:
    v, g = m.ss(L)
    res = np.linalg.norm(m.T(v) - v)
    if res > 1e-8:
        print('root of H at L=%.5f: implied growth %.4f, not a steady state (|T(v)-v|=%.1e)' % (L, g, res))
        continue
    e = np.linalg.eigvals(m.jac_T(v, h=1e-8) - np.eye(2))
    stable = bool(np.all(e.real < 0))
    print('steady state: L=%.5f growth=%.4f rate=%.4f psi=%.5f beta*g^(1-sigma)=%.4f eigenvalues %s %s'
          % (L, g, m.rate(L, m.ibar), m.psi(L), m.beta * g ** (1 - m.sig), np.round(e, 4), 'E-stable' if stable else 'not E-stable'))
    if stable:
        slack = v
for shock in [(0.9995, 0.9995), (0.99, 0.985)]:
    v = vf * np.array(shock)
    for t in range(60000):
        c, L, g, i = m.temp_eq(*v)
        v = v + 0.05 * (np.array([c, L]) - v)
    where = 'full employment' if np.linalg.norm(v - vf) < 1e-6 else ('the slack steady state' if slack is not None and np.linalg.norm(v - slack) < 1e-6 else 'elsewhere')
    print('learning at gain 0.05 from forecasts %s times full employment -> %s (L=%.5f, growth=%.4f, rate=%.4f)' % (shock, where, L, g, i))

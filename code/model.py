"""Benigno-Fornaro (REStud 2018) baseline stagnation-trap model under
steady-state Euler-equation learning.

Forecasts: ce = E*[c_{t+1}], Le = E*[L_{t+1}] (point forecasts, constant PLM).
Temporary equilibrium given (ce, Le):
  g = max(1, X*Le/(1+i)),           X = chi*gamma*varpi*pibar_w
  q = (pibar_w * g**(sig-1) / (beta*(1+i)))**(1/sig),   c = q*ce
  Psi*L = c + kap*(g-1),            kap = 1/(chi*(gamma-1))
  1+i = max((1+ibar)*L**phi, 1)
Optional capacity regime: if the solution has L>1, set L=1 and raise i to clear.
"""
import numpy as np
from scipy.optimize import brentq


class BF:
    def __init__(self, beta=0.99, sig=2.0, gam=1.05, chi=89.14, alpha=0.5,
                 piw=0.98, phi=1.0, cap=True, gf_target=None):
        self.beta, self.sig, self.gam, self.chi, self.alpha = beta, sig, gam, chi, alpha
        self.piw, self.phi, self.cap = piw, phi, cap
        xi = min(gam ** (1 - alpha), 1 / alpha)
        self.varpi = (xi - 1) * (alpha / xi) ** (1 / (1 - alpha))
        self.Psi = (alpha / xi) ** (alpha / (1 - alpha)) * (1 - alpha / xi)
        if gf_target is not None:  # choose chi to hit a full-employment growth rate
            chi = gf_target ** sig / (beta * gam * self.varpi)
            self.chi = chi
        self.kap = 1 / (chi * (gam - 1))
        self.X = chi * gam * self.varpi * piw
        # steady states
        self.gf = max((beta * chi * gam * self.varpi) ** (1 / sig), 1.0)
        self.ibar = self.gf ** (sig - 1) * piw / beta - 1
        self.cf = self.Psi - self.kap * (self.gf - 1)
        self.gu = (beta / piw) ** (1 / (sig - 1))
        self.Lu = self.gu ** sig / (beta * chi * gam * self.varpi)
        self.cu = self.Psi * self.Lu - self.kap * (self.gu - 1)
        self.Lkink = (1 + self.ibar) ** (-1 / phi)

    def rate(self, L, ib):
        return max((1 + ib) * L ** self.phi, 1.0) - 1

    def blocks(self, L, Le, ib, i=None):
        if i is None:
            i = self.rate(L, ib)
        g = max(1.0, self.X * Le / (1 + i))
        q = (self.piw * g ** (self.sig - 1) / (self.beta * (1 + i))) ** (1 / self.sig)
        return i, g, q

    def F(self, L, ce, Le, ib, i=None):
        i, g, q = self.blocks(L, Le, ib, i)
        return self.Psi * L - q * ce - self.kap * (g - 1)

    def temp_eq(self, ce, Le, ib=None):
        """Return (c, L, g, i) given forecasts. F is strictly increasing in L."""
        ib = self.ibar if ib is None else ib
        if self.cap and self.F(1.0, ce, Le, ib) < 0:
            # excess demand at full employment: rate rises above the rule
            i0 = self.rate(1.0, ib)
            f = lambda i: self.F(1.0, ce, Le, ib, i)
            hi = i0 + 1.0
            while f(hi) < 0:
                hi = 2 * hi + 1
            i = brentq(f, i0, hi, xtol=1e-14)
            _, g, q = self.blocks(1.0, Le, ib, i)
            return q * ce, 1.0, g, i
        hi = 2.0
        while self.F(hi, ce, Le, ib) < 0:
            hi *= 2
        L = brentq(lambda L: self.F(L, ce, Le, ib), 1e-300, hi, xtol=1e-14)
        i, g, q = self.blocks(L, Le, ib)
        return q * ce, L, g, i

    def T(self, v, ib=None):
        c, L, g, i = self.temp_eq(v[0], v[1], ib)
        return np.array([c, L])

    def jac_T(self, v, h=1e-7, ib=None):
        J = np.zeros((2, 2))
        for k in range(2):
            e = np.zeros(2); e[k] = h
            J[:, k] = (self.T(v + e, ib) - self.T(v - e, ib)) / (2 * h)
        return J

    def learn(self, v0, n, gain, ib_path=None):
        """Constant-gain (gain float) or decreasing-gain (gain callable t->gain)."""
        v = np.array(v0, float); out = [v.copy()]; acts = []
        for t in range(n):
            ib = None if ib_path is None else ib_path(t)
            c, L, g, i = self.temp_eq(v[0], v[1], ib)
            acts.append((c, L, g, i))
            a = gain(t) if callable(gain) else gain
            v = v + a * (np.array([c, L]) - v)
            out.append(v.copy())
            if v[0] < 1e-8:
                break
        return np.array(out), np.array(acts)

"""Benigno-Fornaro model with utility from (zero net supply) bond wealth, under
steady-state Euler-equation learning (Section 5.3 of the paper).

Detrended Euler equation (xi = marginal utility of wealth, scaled by A_t^(-sigma)):
  c_t^(-sigma) = beta (1+i_t) psi(L^e)^(-1) g^(1-sigma) (c^e)^(-sigma) + xi
Free entry unchanged:  g^sigma = beta X L^e q^sigma  (g >= 1), q = c/c^e, X = chi gamma varpi
Resource constraint:   Psi L = c + kap (g - 1)
Rule:                  1+i = max((1+ibar) L^phi, 1), employment cap as in model.py
Wage inflation:        psi(L) = max(psim, piw min(L,1)^n)   (n = 0: constant, nu = 0)
ibar is set so that L = 1 is a steady state: 1+ibar = (1 - xi cf^sigma) piw gf^(sigma-1) / beta.

The program checks the Jacobians of Theorem 6 (growth and no-growth steady states) against
finite differences, lists the steady states of three examples, checks the concavity
used in Theorem 7, and simulates learning.
Run from inside code/:  python -I wealth_utility.py
"""
import numpy as np
from scipy.optimize import brentq


class WIU:
    def __init__(self, beta=0.99, sig=2.0, gam=1.05, alpha=0.5, gf=1.02, piw=1.0,
                 phi=1.0, xi=0.0, cap=True, n=0.0, psim=None):
        self.beta, self.sig, self.piw, self.phi, self.xi, self.cap = beta, sig, piw, phi, xi, cap
        self.n, self.psim = n, (piw if psim is None else psim)
        x = min(gam ** (1 - alpha), 1 / alpha)
        varpi = (x - 1) * (alpha / x) ** (1 / (1 - alpha))
        self.Psi = (alpha / x) ** (alpha / (1 - alpha)) * (1 - alpha / x)
        chi = gf ** sig / (beta * gam * varpi)
        self.kap = 1 / (chi * (gam - 1))
        self.X = chi * gam * varpi
        self.gf = gf
        self.cf = self.Psi - self.kap * (gf - 1)
        self.delta_f = xi * self.cf ** sig
        self.ibar = (1 - self.delta_f) * piw * gf ** (sig - 1) / beta - 1
        self.Lk = (1 + self.ibar) ** (-1 / phi) if self.ibar > 0 else 1.0

    def psi(self, L):
        return max(self.psim, self.piw * min(L, 1.0) ** self.n)

    def nu(self, L):
        return self.n if (L < 1 and self.piw * L ** self.n > self.psim) else 0.0

    # ----- temporary equilibrium -------------------------------------------------
    def rate(self, L):
        return max((1 + self.ibar) * L ** self.phi, 1.0) - 1

    def cg(self, i, ce, Le):
        """Consumption and growth for given rate and forecasts (unique)."""
        s, b = self.sig, self.beta
        base = (b * self.X * Le) ** (1 / s) / ce
        ps = self.psi(Le)

        def g_of(c):
            return max(1.0, base * c)

        def phi_(c):  # strictly decreasing in c
            return 1 - c ** s * (b * (1 + i) / ps * g_of(c) ** (1 - s) * ce ** (-s) + self.xi)
        hi = 1.0
        while phi_(hi) > 0:
            hi *= 2
        c = brentq(phi_, 1e-300, hi, xtol=1e-15, rtol=1e-15)
        return c, g_of(c)

    def F(self, L, ce, Le, i=None):
        i = self.rate(L) if i is None else i
        c, g = self.cg(i, ce, Le)
        return self.Psi * L - c - self.kap * (g - 1)

    def temp_eq(self, ce, Le):
        if self.cap and self.F(1.0, ce, Le) < 0:
            i0 = self.rate(1.0)
            f = lambda i: self.F(1.0, ce, Le, i)
            hi = i0 + 1.0
            while f(hi) < 0:
                hi = 2 * hi + 1
            i = brentq(f, i0, hi, xtol=1e-15)
            c, g = self.cg(i, ce, Le)
            return c, 1.0, g, i
        hi = 2.0
        while self.F(hi, ce, Le) < 0:
            hi *= 2
        L = brentq(lambda L: self.F(L, ce, Le), 1e-12, hi, xtol=1e-15, rtol=1e-15)
        i = self.rate(L)
        c, g = self.cg(i, ce, Le)
        return c, L, g, i

    def T(self, v):
        c, L, g, i = self.temp_eq(v[0], v[1])
        return np.array([c, L])

    def fd_jac(self, v, h=1e-7, side=0):
        """DT - I in log deviations by finite differences (side=-1: one-sided from below)."""
        J = np.zeros((2, 2))
        Tv = self.T(v)
        for k in range(2):
            e = np.zeros(2); e[k] = h * v[k]
            if side == 0:
                J[:, k] = (self.T(v + e) - self.T(v - e)) / (2 * h * v[k])
            else:
                J[:, k] = (Tv - self.T(v - e)) / (h * v[k])
        J = J * (v[None, :] / Tv[:, None])
        return J - np.eye(2)

    # ----- steady states -------------------------------------------------------
    def ss_point(self, L):
        g = max(1.0, (self.beta * self.X * L) ** (1 / self.sig))
        c = self.Psi * L - self.kap * (g - 1)
        return g, c

    def G(self, L, zlb=False):
        g, c = self.ss_point(L)
        i = 0.0 if zlb else self.rate(L)
        return 1 - self.xi * max(c, 0) ** self.sig - self.beta * (1 + i) * g ** (1 - self.sig) / self.psi(L)

    def steady_states(self, n=100001):
        Ls = np.linspace(1e-3, 1.0 - 1e-9, n)
        Gs = np.array([self.G(L) for L in Ls])
        roots = []
        for j in range(n - 1):
            if Gs[j] * Gs[j + 1] < 0:
                roots.append(brentq(self.G, Ls[j], Ls[j + 1], xtol=1e-15))
        out = []
        for L in roots:
            g, c = self.ss_point(L)
            out.append((L, g, c, self.rate(L)))
        if abs(self.G(1.0)) < 1e-12:
            g, c = self.ss_point(1.0)
            out.append((1.0, g, c, self.rate(1.0)))
        return out

    def analytic(self, L):
        """Analytic DT - I in log deviations at a ZLB steady state."""
        g, c = self.ss_point(L)
        s, nu = self.sig, self.nu(L)
        delta = self.xi * c ** s
        R = 1 - delta
        if g > 1:
            h = (s - 1) / s + nu
            m = c / (self.Psi * L)
            k = self.kap * g / (self.Psi * L)
            D = R + delta * s
            J = np.array([[-delta * s / D, R * h / D],
                          [m - (m + k) * delta * s / D, k / s + (m + k) * R * h / D - 1]])
            dstar = m * h / (s - k + m * h)
            return J, dict(delta=delta, m=m, k=k, D=D, dstar=dstar, nu=nu,
                           det_formula=(delta * (s - k) - R * m * h) / D)
        J = np.array([[-delta, R * nu / s], [1 - delta, R * nu / s - 1]])
        return J, dict(delta=delta, nu=nu, det_formula=delta - R * nu / s)


def report(mod, name):
    print(f"=== {name} ===")
    print(f"sigma={mod.sig} beta={mod.beta} piw={mod.piw:.6f} psim={mod.psim:.6f} n={mod.n} "
          f"phi={mod.phi} xi={mod.xi:.6f} gf={mod.gf} Psi={mod.Psi:.6f} kap={mod.kap:.6f}")
    print(f"ibar={mod.ibar:.6f}  kink of rule L_k={mod.Lk:.6f}  delta at L=1: {mod.delta_f:.6f}  "
          f"no-entry bound 1/(beta X)={1/(mod.beta*mod.X):.6f}")
    res = []
    for (L, g, c, i) in mod.steady_states():
        v = np.array([c, L])
        resid = mod.T(v) - v
        if L < 1:
            Jfd = mod.fd_jac(v)
        else:  # full employment: rule-side Jacobian, cap switched off, slope of psi from below
            mod.cap = False
            Jfd = mod.fd_jac(v, side=-1)
            mod.cap = True
        ev = np.linalg.eigvals(Jfd)
        stab = "E-stable" if np.all(ev.real < 0) else ("saddle" if np.prod(ev.real) < 0 else "unstable")
        delta = mod.xi * c ** mod.sig
        rr = np.log(g / mod.psi(L) * (1 + i))
        print(f"L={L:.6f} g={g:.6f} c={c:.6f} i={i:.6f} psi={mod.psi(L):.6f} delta={delta:.6f} "
              f"log real rate={rr:.5f} |T(v)-v|={np.abs(resid).max():.1e}")
        print(f"   eigenvalues of DT-I (finite differences): {np.round(ev, 5)}  -> {stab}")
        if i == 0 and L < 1:
            Ja, info = mod.analytic(L)
            print(f"   analytic DT-I = {np.round(Ja, 6).tolist()}  (nu={info['nu']})")
            print(f"   max |analytic - finite difference| = {np.abs(Ja - Jfd).max():.2e}; "
                  f"det formula {info['det_formula']:.6f} vs det {np.linalg.det(Jfd):.6f}")
            if 'dstar' in info:
                print(f"   m={info['m']:.6f} k={info['k']:.6f} delta*={info['dstar']:.6f}")
        res.append((L, g, c, i, stab))
    return res


def run(mod, v0, gain=0.05, n=4000):
    v = np.array(v0, float)
    for t in range(n):
        c, L, g, i = mod.temp_eq(v[0], v[1])
        v = v + gain * (np.array([c, L]) - v)
    return v


def simulate(mod, v0, gain=0.05, n=4000, label=""):
    v = run(mod, v0, gain, n)
    c, L, g, i = mod.temp_eq(v[0], v[1])
    print(f"   {label}: start ce={v0[0]:.6f} Le={v0[1]:.6f} -> after {n} periods "
          f"ce={v[0]:.6f} Le={v[1]:.6f} (L={L:.6f}, g={g:.6f}, i={i:.6f})")
    return v


def concavity(mod, label):
    """Largest second difference of G at the ZLB in ln L on the stretch with g > 1, up to L = 1,
    and the largest k = kap g/(Psi L) there."""
    Lstar = min(1.0, 1 / (mod.beta * mod.X))
    ell = np.linspace(np.log(Lstar) + 1e-6, 0.0, 4001)
    Gz = np.array([mod.G(np.exp(x), zlb=True) for x in ell])
    d2 = np.diff(Gz, 2) / (ell[1] - ell[0]) ** 2
    kmax = max(mod.kap * mod.ss_point(np.exp(x))[0] / (mod.Psi * np.exp(x)) for x in ell)
    print(f"   {label}: on g>1 at the ZLB, max second derivative of G in ln L = {d2.max():.4e} "
          f"(negative: concave); max k = {kmax:.4f} < sigma = {mod.sig}")


def tipping_shock(mod, gain=0.05, n=3000):
    lo, hi = 0.0, 0.2
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        v = run(mod, (mod.cf * (1 - mid), 1 - mid), gain, n)
        if abs(v[1] - 1) < 1e-3:
            lo = mid
        else:
            hi = mid
    return lo, hi


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    print("delta* = m h/(sigma - k + m h) with nu = 0, m = 1, k = 0.48 (k at E_f in calibration A):")
    for s in [1.01, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0]:
        h = (s - 1) / s
        print(f"   sigma={s}: delta*={h/(s-0.48+h):.4f}")

    # ---------------------------------------------------------------------------------
    # Example 1: sigma = 2, calibration A technology, constant zero wage inflation (psi = 1),
    # xi chosen so that the no-growth corner has L = 0.93.
    beta, Lc = 0.99, 0.93
    tmp = WIU(beta=beta, piw=1.0)
    xi1 = (1 - beta / 1.0) / (tmp.Psi * Lc) ** 2
    m1 = WIU(beta=beta, sig=2.0, piw=1.0, phi=1.0, xi=xi1)
    r1 = report(m1, "Example 1: sigma = 2, psi = 1 (no-growth trap)")
    concavity(m1, "Example 1")
    trap = [x for x in r1 if x[4] == "E-stable" and x[0] < 1][0]
    print(" learning, constant gain 0.05:")
    for eps in [0.01, 0.03, 0.05, 0.10, 0.30]:
        simulate(m1, (m1.cf * (1 - eps), 1 - eps), label=f"{eps:.0%} pessimistic shock")
    simulate(m1, (trap[2] * 1.02, trap[0] * 1.02), n=20000, label="2% above the trap")
    simulate(m1, (trap[2] * 0.98, trap[0] * 0.98), n=20000, label="2% below the trap")
    lo, hi = tipping_shock(m1)
    print(f"   proportional shock to both forecasts that tips the economy (gain 0.05): {lo:.5f} to {hi:.5f}")
    print(" path from a 5% pessimistic shock (period: Le, L, g, i):")
    v = np.array((m1.cf * 0.95, 0.95))
    for t in range(0, 20001):
        c, L, g, i = m1.temp_eq(v[0], v[1])
        if t in (0, 10, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
            print(f"   t={t}: Le={v[1]:.6f} L={L:.6f} g={g:.6f} i={i:.6f}")
        v = v + 0.05 * (np.array([c, L]) - v)

    # ---------------------------------------------------------------------------------
    # Example 2: constant psi, a learnable trap with growth exists only when full employment
    # would need a negative policy rate (Theorem 7(i)).
    t2 = WIU(beta=0.99, sig=2.0, gf=1.05)
    L2, d2 = 0.95, 0.30
    g2, c2 = t2.ss_point(L2)
    xi2 = d2 / c2 ** 2
    ps2 = 0.99 * g2 ** (-1) / (1 - d2)
    m2 = WIU(beta=0.99, sig=2.0, gf=1.05, piw=ps2, phi=1.0, xi=xi2)
    report(m2, "Example 2: sigma = 2, constant psi, trap with growth (full employment needs ibar < 0)")
    concavity(m2, "Example 2")

    # ---------------------------------------------------------------------------------
    # Example 3: kinked Phillips curve; E-stable full employment, saddle, E-stable trap with growth.
    t3 = WIU(beta=0.99, sig=2.0, gf=1.05)
    L3, d3, n3, ib3, phi3 = 0.95, 0.30, 3.0, 0.02, 4.0
    g3, c3 = t3.ss_point(L3)
    xi3 = d3 / c3 ** 2
    psim3 = 0.99 * g3 ** (-1) / (1 - d3)
    piw3 = (1 + ib3) * 0.99 / ((1 - xi3 * t3.cf ** 2) * 1.05)
    m3 = WIU(beta=0.99, sig=2.0, gf=1.05, piw=piw3, psim=psim3, n=n3, phi=phi3, xi=xi3)
    r3 = report(m3, "Example 3: sigma = 2, kinked psi, trap with growth next to full employment")
    print(f"   floor of psi reached below L_m = {(psim3/piw3)**(1/n3):.6f}")
    trap3 = [x for x in r3 if x[4] == "E-stable" and x[0] < 1][0]
    for eps in [0.002, 0.01, 0.03]:
        simulate(m3, (m3.cf * (1 - eps), 1 - eps), label=f"{eps:.1%} pessimistic shock")
    simulate(m3, (trap3[2] * 1.01, trap3[0] * 1.01), label="1% above the trap")

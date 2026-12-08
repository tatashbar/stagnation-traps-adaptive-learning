"""Figure 1. Reads manifold.npy and grid.npy (written by basins.py) and writes phase_plane.png.

Panel (a): the grid of initial forecasts, coloured by whether learning returns to full employment,
and the stable manifold of the stagnation saddle. Panel (b): expected employment over time after a
hike of the rule's intercept held for 20 periods from full employment, for a hike that returns
(0.040) and one that tips (0.043). The program also checks, and prints, that every grid point that
does not return to full employment enters the collapse region of Lemma 2 under learning at gain 0.05.

Usage: python fig.py
"""
import sys
import numpy as np
sys.path.insert(0, '.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import BF

m = BF(cap=True, gf_target=1.02, phi=1.0)
M = np.load('manifold.npy')
G = np.load('grid.npy')
cs = np.linspace(0.02, 0.40, 39)
Ls = np.linspace(0.05, 1.0, 39)
CC, LL = np.meshgrid(cs, Ls)
blue, red, green, orange = '#4C78A8', '#E45756', '#54A24B', '#F58518'

fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.0, 4.0), gridspec_kw={'width_ratios': [1.15, 1]})

ax.scatter(CC[G == 1], LL[G == 1], s=7, c=blue, label='returns to full employment')
ax.scatter(CC[G != 1], LL[G != 1], s=7, c=red, label='falls toward zero (collapse)')
ax.plot(M[:, 0], M[:, 1], 'k-', lw=1.5, label='stable manifold of the saddle (E-stability ODE)')
ax.plot(m.cf, 1, 'o', c=blue, ms=8, mec='k', mew=0.6, zorder=5)
ax.plot(m.cu, m.Lu, 's', c='k', ms=6, zorder=5)
ax.annotate('full employment $E_f$', (m.cf, 1.0), xytext=(0.2525, 0.925), fontsize=7.5,
            bbox=dict(fc='w', ec='none', pad=1.5), arrowprops=dict(arrowstyle='-', lw=0.6))
ax.annotate('stagnation saddle $E_u$', (m.cu, m.Lu), xytext=(0.176, 0.925), fontsize=7.5,
            bbox=dict(fc='w', ec='none', pad=1.5), arrowprops=dict(arrowstyle='-', lw=0.6))
ax.set_xlabel(r'expected normalized consumption $c^e$')
ax.set_ylabel(r'expected employment $L^e$')
ax.set_xlim(0.15, 0.30)
ax.set_ylim(0.6, 1.012)
ax.set_title('(a) Where forecasts go under the rule', fontsize=9)
ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False)

T = 400
for D, col, ls, lab in [(0.040, green, '-', 'hike of 0.040: returns'), (0.043, orange, '--', 'hike of 0.043: tips')]:
    p, _ = m.learn([m.cf, 1.0], T, 0.05, lambda t, D=D: m.ibar + D if t < 20 else m.ibar)
    bx.plot(np.arange(len(p)), p[:, 1], ls, color=col, lw=1.6, label=lab)
bx.axvspan(0, 20, color='0.88', lw=0, label='hike in force (20 periods)')
bx.axhline(1.0, color=blue, lw=0.7, ls=':')
bx.axhline(m.Lu, color='k', lw=0.7, ls=':')
bx.text(T, 1.0008, '$E_f$', fontsize=8, ha='right', va='bottom')
bx.text(T, m.Lu + 0.0008, '$E_u$', fontsize=8, ha='right', va='bottom')
bx.set_xlim(0, T)
bx.set_ylim(0.95, 1.004)
bx.set_xlabel('periods since the start of the hike')
bx.set_ylabel(r'expected employment $L^e$')
bx.set_title('(b) Two 20-period hikes from full employment', fontsize=9)
bx.legend(fontsize=8, loc='upper right', bbox_to_anchor=(1.0, 0.55), frameon=False, handlelength=1.6)

fig.tight_layout()
fig.savefig('phase_plane.png', dpi=300)

# Check behind the red label: the collapse region Z_0 of Lemma 2 is L^e <= L_0 and q_0 c^e / Psi <= L_0.
L0 = m.Lu / m.gu
q0 = (m.piw / m.beta) ** (1 / m.sig)


def enters_Z0(v, n=5000):
    v = np.array(v, float)
    for _ in range(n):
        c, L, g, i = m.temp_eq(v[0], v[1])
        v = v + 0.05 * (np.array([c, L]) - v)
        if v[1] <= L0 and q0 * v[0] / m.Psi <= L0:
            return True
    return False


miss = sum(not enters_Z0([c, L]) for L, row in zip(Ls, G) for c, k in zip(cs, row) if k != 1)
print('grid points that return to full employment:', int((G == 1).sum()))
print('grid points that do not return:', int((G != 1).sum()),
      '; of these, not entering the collapse region of Lemma 2:', miss)

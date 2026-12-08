"""Round 2: basins and tipping hikes in the learnable-trap example
(sigma=0.8, g^f=1.03, phi=2, ibar=0.005, psi S-shaped: psimin=beta+0.0002, Lm=0.99, w=0.001, beta=0.97)."""
import numpy as np, sys
sys.path.insert(0,'.')
from learnable import BFpsi2, estable
np.set_printoptions(precision=5, suppress=True)
m=BFpsi2(psimin=0.9702,Lm=0.99,w=0.001,sig=0.8,beta=0.97,ibar=0.005,gf=1.03,phi=2.0)
r=m.report()
for x in r: print(x[0],f'L={x[1]:.5f} g={x[2]:.5f}','eig',np.round(x[3],4),'E-stable' if estable(x[3]) else 'E-unstable')
vf=np.array([m.cf,1.0]); v1,g1=m.ss(m.roots[0]); v2,g2=m.ss(m.roots[1])
print('E_f',vf,'E_1',v1,'E_2',v2, 'lower bound on trap employment (g^f)^-sigma =',m.gf**-m.sig)
def run(v,gain=0.05,ib_path=None,T=60000):
    v=np.array(v,float)
    for t in range(T):
        ib=None if ib_path is None else ib_path(t)
        c,L,g,i=m.temp_eq(*v,ib=ib); v=v+gain*(np.array([c,L])-v)
        if ib_path is None or ib==m.ibar or ib is None:
            if np.linalg.norm(v-vf)<1e-7: return 'full'
            if np.linalg.norm(v-v2)<1e-7: return 'trap'
            if v[0]<1e-6: return 'collapse'
    return 'none'
# global grid of initial expectations
cs=np.linspace(0.05,0.40,25); Ls=np.linspace(0.5,1.0,25)
from collections import Counter
cnt=Counter(run([c,L]) for c in cs for L in Ls); print('grid outcomes:',dict(cnt))
def dstar(N,gain):
    lo,hi=0.0,0.5
    if run(vf,gain,lambda t: m.ibar+hi if t<N else m.ibar)!='trap': return np.inf
    for _ in range(26):
        mid=(lo+hi)/2
        if run(vf,gain,lambda t: m.ibar+mid if t<N else m.ibar)=='trap': hi=mid
        else: lo=mid
    return hi
for gain in [0.02,0.05,0.1]:
    print(f'gain {gain}: D* (N=1,2,4,8,12) =',np.round([dstar(N,gain) for N in [1,2,4,8,12]],4))
print('cut of 0.5pp for 8 periods ->',run(vf,0.05,lambda t: max(m.ibar-0.005,0) if t<8 else m.ibar))

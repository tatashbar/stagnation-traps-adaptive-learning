"""Round 4: (1) general-psi sufficiency, (2) learning-free no-go for zero floor, (3) basin vs hike reconciliation."""
import numpy as np, sys
sys.path.insert(0,'.')
from floor_trap2 import BFkink, eig
from scipy.optimize import brentq
np.set_printoptions(precision=6,suppress=True)
# (1) smooth psi equal to psi_m below Lm, C^1 rise to piw at L=1
class BFsmooth(BFkink):
    def __init__(self,Lm,p,**kw):
        self.Lm,self.p=Lm,p
        super().__init__(**kw)
    def psi(self,L):
        L=min(L,1.0)
        if L<=self.Lm: return self.psim
        x=(L-self.Lm)/(1-self.Lm); s=x*x*(3-2*x)
        return self.psim+(self.piw-self.psim)*s**self.p
print('(1) smooth psi, flat below Lm')
for Lm,p in [(0.994,1),(0.995,2),(0.99,1),(0.98,1)]:
    m=BFsmooth(Lm,p,sig=0.5,beta=0.98,gf=1.03,ibar=0.02,d=0.012,n=6,phi=8)
    s,b=m.sig,m.beta
    l2=s/(1-s)*np.log(b*m.gf**(1-s)/m.psim); g2=(m.psim/b)**(1/(1-s))
    print(f' Lm={Lm} p={p}: closed L2={np.exp(-l2):.6f} g2={g2:.6f}; roots',np.round(m.roots,6))
    for L in m.roots:
        v,g=m.ss(L); e=eig(m,v)
        print(f'    L={L:.6f} g={g:.6f} H\'={(m.H(np.log(L)+1e-7)-m.H(np.log(L)-1e-7))/2e-7:+.4f} c={v[0]:.4f} sig*kap={s*m.kap:.4f}',np.round(e,4),'E-stable' if np.all(e.real<0) else 'unstable')
# (2) zero floor, r>g: scan for any ZLB root, many sigma (incl sigma>1)
print('(2) zero floor (d=0), r>g: number of ZLB steady states')
for sig in [0.3,0.5,0.8,1.5,2.0,3.0]:
    for gf in [1.01,1.02,1.03]:
        beta=0.97
        if np.log(gf**sig/beta) <= np.log(gf): continue   # need r>g
        m=BFkink(sig=sig,beta=beta,gf=gf,ibar=0.02,d=0.0,n=8,phi=12)
        z=[L for L in m.roots if L<m.Lkink]
        print(f'  sig={sig} gf={gf}: r-g={m.rg():+.4f} ZLB roots={len(z)}')
# (3) basin boundary and hike impact in the round-3 example
m=BFkink(sig=0.5,beta=0.98,gf=1.03,ibar=0.02,d=0.012,n=6,phi=8)
vf=np.array([m.cf,1.0]); v1,_=m.ss(m.roots[0]); v2,_=m.ss(m.roots[1])
def run(v,gain=0.05,ib_path=None,T=80000):
    v=np.array(v,float)
    for t in range(T):
        ib=None if ib_path is None else ib_path(t)
        cc,L,gg,i=m.temp_eq(*v,ib=ib); v=v+gain*(np.array([cc,L])-v)
        if ib_path is None or t>=300:
            if np.linalg.norm(v-vf)<1e-8: return 'full'
            if np.linalg.norm(v-v2)<1e-8: return 'trap'
    return 'none'
def bis(f,lo,hi,it=40):
    for _ in range(it):
        mid=(lo+hi)/2
        if f(mid)=='trap': lo=mid
        else: hi=mid
    return (lo+hi)/2
print('(3) E_1 at L=',m.roots[0],' c=',v1[0],' E_f c=',m.cf)
Lb=bis(lambda x: run([m.cf,1-x]),0.0,0.05)   # smallest drop in L^e (c^e=c^f) that tips
print('  basin boundary along L^e at c^e=c^f: tips if L^e < 1 -',Lb)
cb=bis(lambda x: run([m.cf*(1-x),1.0]),0.0,0.9)
print('  along c^e at L^e=1: tips if c^e < c^f*(1-',cb,')')
# impact of hike on temp-eq L at E_f expectations
for D in [0.01,0.05,0.10]:
    c,L,g,i=m.temp_eq(m.cf,1.0,ib=m.ibar+D); print(f'  hike {D}: temp-eq L={L:.6f} (dL={1-L:.5f}), i={i:.4f}, g={g:.5f}')
# grid reach: fraction of grid points below E1's L
print('  grid in round 3: L^e in [0.90,1.0]; share of rows with L^e < L(E_1):',np.mean(np.linspace(0.9,1.0,20)<m.roots[0]))

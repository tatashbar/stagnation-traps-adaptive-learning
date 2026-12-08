"""(1) Wage Phillips curve extension psi(L)=piw*L**nu (B-F Section 4.2 style);
(2) decreasing-gain hike thresholds, classified by the E-stability ODE basin."""
import numpy as np, sys
sys.path.insert(0,'.')
from model import BF
from scipy.optimize import brentq
np.set_printoptions(precision=5, suppress=True)
class BFpsi(BF):
    def __init__(self,nu=0.5,**kw):
        super().__init__(**kw); self.nu=nu
        f=lambda L: (self.beta/self.psi(L))**(1/(self.sig-1)) - (self.beta*self.chi*self.gam*self.varpi*L)**(1/self.sig)
        self.Lu=brentq(f,1e-6,1.0); self.gu=(self.beta*self.chi*self.gam*self.varpi*self.Lu)**(1/self.sig)
        self.cu=self.Psi*self.Lu-self.kap*(self.gu-1)
    def psi(self,L): return self.piw*min(L,1.0)**self.nu
    def blocks(self,L,Le,ib,i=None):
        if i is None: i=self.rate(L,ib)
        p=self.psi(Le)
        g=max(1.0,self.chi*self.gam*self.varpi*p*Le/(1+i))
        q=(p*g**(self.sig-1)/(self.beta*(1+i)))**(1/self.sig)
        return i,g,q
for nu in [0.02,0.05,0.1,0.2,0.3]:
    m=BFpsi(nu=nu,gf_target=1.02)
    vu=np.array([m.cu,m.Lu])
    if not m.Lu<m.Lkink: print(f"nu={nu}: no ZLB stagnation steady state in this calibration"); continue
    assert np.allclose(m.T(vu),vu,atol=1e-10)
    print(f'nu={nu}: Lu={m.Lu:.4f} gu={m.gu:.4f} ZLB binds={m.Lu<m.Lkink}  eig(DT-I) at stagnation =',np.linalg.eigvals(m.jac_T(vu)-np.eye(2)))
    vf=np.array([m.cf,1.0-1e-9])
    print('   eig left of full employment =',np.linalg.eigvals(m.jac_T(vf-np.array([0,1e-4]),h=1e-6)-np.eye(2)))
# sigma < 1 aside (outside B-F Assumption 1): does a stagnation steady state exist and is it E-stable?
# (2) decreasing gain
m=BF(cap=True,gf_target=1.02)
vf=np.array([m.cf,1.0]); L0=m.Lu/m.gu; q0=(m.piw/m.beta)**(1/m.sig)
def ode_basin(v):
    for t in range(200000):
        c,L,g,i=m.temp_eq(*v); v=v+0.05*(np.array([c,L])-v)
        if v[1]<=L0 and q0*v[0]/m.Psi<=L0: return -1
        if np.linalg.norm(v-vf)<1e-6: return 1
    return 0
def after_hike(D,N,t0):
    v=vf.copy()
    for t in range(N):
        c,L,g,i=m.temp_eq(*v,ib=m.ibar+D); v=v+(1/(t+t0))*(np.array([c,L])-v)
    return v
def dstar(N,t0):
    lo,hi=0.0,1.0
    if ode_basin(after_hike(hi,N,t0))==1: return np.inf
    for _ in range(25):
        mid=(lo+hi)/2
        if ode_basin(after_hike(mid,N,t0))==1: lo=mid
        else: hi=mid
    return hi
for t0 in [10,20,50]:
    print(f'decreasing gain 1/(t+{t0}) D*(N=1,4,8,20,40) =',np.round([dstar(N,t0) for N in [1,4,8,20,40]],4))

"""Round 3b: wage floor psi_m = exp(-d) (max nominal wage deflation d), kinked Phillips curve
psi(L) = max(psi_m, piw*min(L,1)^n). Free ibar; piw = beta*(1+ibar)*g^f^(1-sigma).
Theorem Z: learnable ZLB trap needs psi_m < beta*g^f^(1-sigma) = g^f/(1+r), i.e. ln(1+r)-ln g^f < d.
Well-posed full employment (bounded utility) needs r > g. Zero floor d=0: window empty."""
import numpy as np, sys
sys.path.insert(0,'.')
from model import BF
from scipy.optimize import brentq
class BFkink(BF):
    def __init__(self, sig, beta, gf, ibar, d, n, phi, gam=1.05, alpha=0.5):
        piw=beta*(1+ibar)*gf**(1-sig)
        super().__init__(beta=beta,sig=sig,gam=gam,alpha=alpha,piw=piw,phi=phi,gf_target=gf)
        self.ibar=ibar; self.Lkink=(1+ibar)**(-1/phi); self.n=n; self.psim=np.exp(-d); self.d=d
        k=sig*np.log(gf)
        self.H=lambda l: (sig-1)/sig*(k+l)-np.log(beta)+np.log(self.psi(np.exp(l)))-np.log(1+self.rate(np.exp(l),ibar))
        ls=np.linspace(-0.3,-1e-9,300001); hv=np.array([self.H(l) for l in ls])
        idx=np.where(np.sign(hv[:-1])*np.sign(hv[1:])<0)[0]
        self.roots=sorted([np.exp(brentq(self.H,ls[j],ls[j+1],xtol=1e-15)) for j in idx],reverse=True)
    def psi(self,L): return max(self.psim, self.piw*min(L,1.0)**self.n)
    def blocks(self,L,Le,ib,i=None):
        if i is None: i=self.rate(L,ib)
        p=self.psi(Le); g=max(1.0,self.chi*self.gam*self.varpi*p*Le/(1+i))
        q=(p*g**(self.sig-1)/(self.beta*(1+i)))**(1/self.sig)
        return i,g,q
    def ss(self,L):
        g=(self.beta*self.chi*self.gam*self.varpi*L)**(1/self.sig)
        return np.array([self.Psi*L-self.kap*(g-1),L]),g
    def rg(self): return np.log(self.gf**self.sig/self.beta)-np.log(self.gf)   # ln(1+r)-ln g
def eig(m,v,h=1e-9): return np.linalg.eigvals(m.jac_T(v,h=h)-np.eye(2))
if __name__=='__main__':
    np.set_printoptions(precision=5,suppress=True)
    m=BFkink(sig=0.5,beta=0.98,gf=1.03,ibar=0.02,d=0.012,n=6,phi=8)
    s,b=m.sig,m.beta; a=(1-s)/s
    print('r-g (log)=',m.rg(),' d=',m.d,' rho=',-np.log(b),' piw=',m.piw,' utility bounded at E_f (beta g^(1-s)<1):',b*m.gf**(1-s)<1)
    l2=s/(1-s)*np.log(b*m.gf**(1-s)/m.psim); g2=(m.psim/b)**(1/(1-s))
    print('closed: |l1|=',np.log(1+m.ibar)/(m.n-a),' |l_floor|=',np.log(m.piw/m.psim)/m.n,' |l2|=',l2,' g2=',g2,' |l_kink|=',np.log(1+m.ibar)/m.phi)
    print('numeric |l| roots:',[-np.log(L) for L in m.roots])
    vf=np.array([m.cf,1.0]); print('E_f eig',eig(m,vf-np.array([0,1e-6]),1e-8))
    for L in m.roots:
        v,g=m.ss(L); e=eig(m,v)
        print(f'  L={L:.6f} g={g:.6f} c={v[0]:.5f} sig*kap={s*m.kap:.4f} psi={m.psi(L):.5f} beta*g^(1-s)={b*g**(1-s):.5f}',e,'E-stable' if np.all(e.real<0) else 'E-unstable')
    # Sweep: does a learnable ZLB root exist? compare with necessary condition r-g<d
    print('\nsweep (gf, d): learnable root found / condition 0<r-g<d')
    bad=0; tot=0
    for gf in [1.02,1.025,1.03,1.035,1.04]:
        for d in [0.0,0.004,0.008,0.012,0.016]:
            for n in [4,8,16,40]:
                mm=BFkink(sig=0.5,beta=0.98,gf=gf,ibar=0.02,d=d,n=n,phi=n+4)
                found=False
                for L in mm.roots:
                    if L<mm.Lkink:
                        v,g=mm.ss(L); e=eig(mm,v)
                        if np.all(e.real<0) and g>1: found=True
                cond = mm.rg()<d
                tot+=1
                if found and not cond: bad+=1; print('  VIOLATION',gf,d,n)
            print(f'  gf={gf} d={d}: r-g={mm.rg():+.4f} cond={mm.rg()<d} learnable(n=4,8,16,40)=',
                  [any(np.all(eig(x,x.ss(L)[0]).real<0) for L in x.roots if L<x.Lkink) for x in [BFkink(0.5,0.98,gf,0.02,d,nn,nn+4) for nn in [4,8,16,40]]])
    print('necessary-condition violations:',bad,'of',tot)

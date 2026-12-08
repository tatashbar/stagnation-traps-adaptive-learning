"""Round 3: stagnation trap from a (steep) zero wage-inflation floor, sigma<1.
psi(L) = max(1, piw*min(L,1)^n): wage inflation falls with slack but never below zero.
piw = g^f, so price inflation is zero at full employment; 1+ibar = 1+r = g^f^sigma/beta.
Closed forms (a=(1-sigma)/sigma):
  E1 (saddle): |l1| = ln(1+ibar)/(n-a), needs phi > n-a
  E2 (trap):   |l2| = sigma*ln(g^f/(1+r))/(1-sigma), g2 = beta^(-1/(1-sigma)); exists iff
               ln(g^f/(1+r)) > a ln(piw)/n  (-> r<g as n->inf); E-stable iff c2 > sigma*kappa
"""
import numpy as np, sys
sys.path.insert(0,'.')
from model import BF
from scipy.optimize import brentq
class BFfloor(BF):
    def __init__(self, sig, beta, gf, n, phi, gam=1.05, alpha=0.5, piw=None):
        piw = gf if piw is None else piw
        ibar = beta*... if False else None
        super().__init__(beta=beta,sig=sig,gam=gam,alpha=alpha,piw=piw,phi=phi,gf_target=gf)
        self.n=n
        # full employment Euler: (1+ibar) = piw*gf^(sig-1)/beta ; with piw=gf -> gf^sig/beta
        self.ibar = piw*gf**(sig-1)/beta - 1
        self.Lkink = (1+self.ibar)**(-1/phi)
        k=sig*np.log(gf)
        self.H=lambda l: (sig-1)/sig*(k+l)-np.log(beta)+np.log(self.psi(np.exp(l)))-np.log(1+self.rate(np.exp(l),self.ibar))
        ls=np.linspace(-0.2,-1e-9,400001); hv=np.array([self.H(l) for l in ls])
        idx=np.where(np.sign(hv[:-1])*np.sign(hv[1:])<0)[0]
        self.roots=sorted([np.exp(brentq(self.H,ls[j],ls[j+1],xtol=1e-15)) for j in idx],reverse=True)
    def psi(self,L): return max(1.0, self.piw*min(L,1.0)**self.n)
    def blocks(self,L,Le,ib,i=None):
        if i is None: i=self.rate(L,ib)
        p=self.psi(Le); g=max(1.0,self.chi*self.gam*self.varpi*p*Le/(1+i))
        q=(p*g**(self.sig-1)/(self.beta*(1+i)))**(1/self.sig)
        return i,g,q
    def ss(self,L):
        g=(self.beta*self.chi*self.gam*self.varpi*L)**(1/self.sig)
        return np.array([self.Psi*L-self.kap*(g-1),L]),g
    def closed(self):
        s,b,gf,n,phi=self.sig,self.beta,self.gf,self.n,self.phi; a=(1-s)/s
        r=gf**s/b-1
        return dict(a=a,r=r,l1=np.log(1+self.ibar)/(n-a),lfloor=np.log(self.piw)/n,
                    l2=s*np.log(gf/(1+r))/(1-s),lk=np.log(1+self.ibar)/phi,g2=b**(-1/(1-s)),
                    exists=np.log(gf/(1+r))>a*np.log(self.piw)/n, phi_needed=n-a)
def eig(m,v,h=1e-9): return np.linalg.eigvals(m.jac_T(v,h=h)-np.eye(2))
if __name__=='__main__':
    np.set_printoptions(precision=5,suppress=True)
    m=BFfloor(sig=0.5,beta=0.99,gf=1.03,n=10,phi=12)
    cf=m.closed()
    print('ibar=r=',m.ibar,'closed',{k:(round(v,5) if not isinstance(v,(bool,np.bool_)) else v) for k,v in cf.items()})
    print('numeric roots |l| =',[-np.log(L) for L in m.roots], 'kink |l|=',-np.log(m.Lkink))
    vf=np.array([m.cf,1.0])
    print('E_f eig',eig(m,vf-np.array([0,1e-6]),1e-8))
    for L in m.roots:
        v,g=m.ss(L); e=eig(m,v)
        print(f'L={L:.6f} g={g:.6f} c={v[0]:.5f} sigma*kappa={m.sig*m.kap:.5f} resid={np.abs(m.T(v)-v).max():.1e} eig',e,
              'E-stable' if np.all(e.real<0) else 'E-unstable')
        a=cf['a']; H1 = -a if L<np.exp(-cf['lfloor']) else m.n-a
        print('   analytic det',-v[0]*H1/(m.Psi*L),'trace',(v[0]*H1+m.kap*g*(1+(0 if H1<0 else m.n)))/(m.Psi*L)-1,
              ' numeric det',np.prod(e).real,'trace',np.sum(e).real)

"""Round 2: a learnable (E-stable) interior stagnation trap.
B-F with a wage Phillips curve psi(L) (W_t >= psi(L_t) W_{t-1}, psi(1)=piw) and EIS > 1 (sigma < 1).
Steady states are roots of
 H(l) = ((sig-1)/sig)(k + l) - ln beta + ln psi(e^l) - ln(1+i(e^l)),  k = sig ln g^f,
with 1+i(L) = max((1+ibar)L^phi, 1); H(0) = 0 is full employment.
psi here is S-shaped: psimin + (piw-psimin)*logistic((L-Lm)/w)/logistic((1-Lm)/w)."""
import numpy as np, sys
sys.path.insert(0,'.')
from model import BF
from scipy.optimize import brentq
class BFpsi2(BF):
    def __init__(self, psimin, Lm, w, sig, beta, ibar, gf, phi=1.0, gam=1.05, alpha=0.5):
        piw=beta*(1+ibar)/gf**(sig-1)
        super().__init__(beta=beta,sig=sig,gam=gam,alpha=alpha,piw=piw,phi=phi,gf_target=gf)
        self.psimin,self.Lm,self.w=psimin,Lm,w
        self.S1=1/(1+np.exp(-(1-Lm)/w))
        k=sig*np.log(gf)
        self.H=lambda l: (sig-1)/sig*(k+l)-np.log(beta)+np.log(self.psi(np.exp(l)))-np.log(1+self.rate(np.exp(l),self.ibar))
        ls=np.linspace(-1.0,-1e-7,400001); hv=np.array([self.H(l) for l in ls])
        idx=np.where(np.sign(hv[:-1])*np.sign(hv[1:])<0)[0]
        self.roots=sorted([np.exp(brentq(self.H,ls[j],ls[j+1],xtol=1e-15)) for j in idx],reverse=True)
    def psi(self,L):
        L=min(L,1.0); S=1/(1+np.exp(-(L-self.Lm)/self.w))/self.S1
        return self.psimin+(self.piw-self.psimin)*S
    def nu(self,L,h=1e-7): return (np.log(self.psi(L+h))-np.log(self.psi(L-h)))/(2*h)*L
    def blocks(self,L,Le,ib,i=None):
        if i is None: i=self.rate(L,ib)
        p=self.psi(Le); g=max(1.0,self.chi*self.gam*self.varpi*p*Le/(1+i))
        q=(p*g**(self.sig-1)/(self.beta*(1+i)))**(1/self.sig)
        return i,g,q
    def ss(self,L):
        g=(self.beta*self.chi*self.gam*self.varpi*L)**(1/self.sig)
        return np.array([self.Psi*L-self.kap*(g-1),L]),g
    def report(self,verbose=True):
        out=[]
        vf=np.array([self.cf,1.0])
        ef=np.linalg.eigvals(self.jac_T(vf-np.array([0,1e-6]),h=1e-8)-np.eye(2))
        out.append(('E_f',1.0,self.gf,ef))
        for L in self.roots:
            v,g=self.ss(L); J=self.jac_T(v,h=1e-9)-np.eye(2)
            out.append(('zlb' if L<self.Lkink else 'int',L,g,np.linalg.eigvals(J),np.abs(self.T(v)-v).max(),v))
        return out
def estable(e): return bool(np.all(np.real(e)<0))
if __name__=='__main__':
    np.set_printoptions(precision=4, suppress=True)
    best=None
    for phi in [1.0,2.0,4.0]:
      for Lm in [0.95,0.97,0.98]:
        for w in [0.002,0.004,0.008]:
          for ib in [0.005,0.01]:
            m=BFpsi2(psimin=0.9702,Lm=Lm,w=w,sig=0.5,beta=0.97,ibar=ib,gf=1.02,phi=phi)
            r=m.report()
            if len(r)>=3 and estable(r[0][3]) and all(x[0]=='zlb' for x in r[1:]) and estable(r[-1][3]) and r[-1][2]>1:
                print(f'phi={phi} Lm={Lm} w={w} ibar={ib}:')
                for x in r: print('   ',x[0],f'L={x[1]:.5f} g={x[2]:.5f}','eig',np.round(x[3],4),'E-stable' if estable(x[3]) else 'E-unstable')
                best=best or (phi,Lm,w,ib)
    print('first working example:',best)

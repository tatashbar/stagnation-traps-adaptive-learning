import numpy as np, sys, itertools
sys.path.insert(0,'.')
from floor_trap2 import BFkink, eig
from scipy.optimize import brentq
def peg_lambda(m):
    def Tpeg(v):
        ce,Le=v; f=lambda L: m.F(L,ce,Le,m.ibar,i=m.ibar)
        L=brentq(f,1e-6,2.0,xtol=1e-15); _,g,q=m.blocks(L,Le,m.ibar,m.ibar); return np.array([q*ce,L])
    v=np.array([m.cf,1-1e-6]); h=1e-8
    J=np.column_stack([(Tpeg(v+h*e)-Tpeg(v-h*e))/(2*h) for e in np.eye(2)])-np.eye(2)
    return max(np.linalg.eigvals(J).real)
rows=[]
for sig,beta,gf,ib,d,n,dphi in itertools.product([0.5,0.7],[0.98,0.97],[1.03,1.04],[0.02,0.04,0.06,0.08],[0.012,0.02],[3,4,6],[1,3]):
    a=(1-sig)/sig
    if n<=a: continue
    try: m=BFkink(sig=sig,beta=beta,gf=gf,ibar=ib,d=d,n=n,phi=n-a+dphi)
    except Exception as e: continue
    rg=m.rg()
    if not (0<rg<d<-np.log(beta)): continue
    z=[L for L in m.roots if L<m.Lkink]
    if len(z)<2: continue
    v2,g2=m.ss(z[-1])
    if not np.all(eig(m,v2).real<0): continue
    if not np.all(eig(m,np.array([m.cf,1-1e-6]),1e-8).real<0): continue
    lam=peg_lambda(m)
    rows.append((sig,beta,gf,ib,d,n,m.phi,1-z[0],1-z[-1],np.log(m.gf/g2),lam))
rows.sort(key=lambda r:-r[7])
print('sig beta gf ibar d n phi | gapE1 gapE2 growthloss lam_peg')
for r in rows[:25]: print(' '.join(f'{x:.4g}' for x in r))
print(len(rows),'admissible')

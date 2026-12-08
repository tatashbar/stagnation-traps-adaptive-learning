import numpy as np, sys
sys.path.insert(0,'.')
from model import BF
np.set_printoptions(precision=5, suppress=True)
gu=1.0099; beta=0.96
m=BF(beta=beta,sig=2.0,gam=1.55,alpha=0.17,piw=beta/gu,phi=1.5,gf_target=1.05)
print({k:round(float(getattr(m,k)),5) for k in ['chi','Psi','kap','gf','ibar','cf','gu','Lu','cu','Lkink']})
print('A2(28) phi>',max(1-1/m.sig,1/m.gf),' A2(29) gf<',min(1+m.Psi*m.chi*(m.gam-1),m.gam),' cu>0',m.cu>0)
vu=np.array([m.cu,m.Lu]); vf=np.array([m.cf,1.0])
print('stagnation eig',np.linalg.eigvals(m.jac_T(vu)-np.eye(2)))
print('full-emp eig (interior)',np.linalg.eigvals(BF(beta=beta,sig=2.0,gam=1.55,alpha=0.17,piw=beta/gu,phi=1.5,gf_target=1.05,cap=False).jac_T(vf)-np.eye(2)))
L0=m.Lu/m.gu; q0=(m.piw/m.beta)**(1/m.sig)
def basin(v):
    for t in range(100000):
        c,L,g,i=m.temp_eq(*v); v=v+0.05*(np.array([c,L])-v)
        if v[1]<=L0 and q0*v[0]/m.Psi<=L0: return -1
        if np.linalg.norm(v-vf)<1e-6: return 1
    return 0
# separatrix at L^e = 1: critical c^e
lo,hi=0.0,m.cf
for _ in range(30):
    mid=(lo+hi)/2
    if basin(np.array([mid,1.0]))==1: hi=mid
    else: lo=mid
print('critical c^e at L^e=1:',hi,' = fall of',1-hi/m.cf,'from c^f')
lo,hi=0.0,1.0
for _ in range(30):
    mid=(lo+hi)/2
    if basin(np.array([m.cf,mid]))==1: hi=mid
    else: lo=mid
print('critical L^e at c^e=c^f:',hi)
def after(D,N,gain=0.05):
    v=vf.copy()
    for t in range(N):
        c,L,g,i=m.temp_eq(*v,ib=m.ibar+D); v=v+gain*(np.array([c,L])-v)
    return v
for N in [1,4,8,20]:
    lo,hi=0.0,1.0
    if basin(after(hi,N))==1: print(N,'inf'); continue
    for _ in range(25):
        mid=(lo+hi)/2
        if basin(after(mid,N))==1: lo=mid
        else: hi=mid
    print('N',N,'D*',round(hi,4))

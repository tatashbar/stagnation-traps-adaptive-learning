import numpy as np, sys
sys.path.insert(0,'.')
from model import BF
np.set_printoptions(precision=5, suppress=True)
m=BF(cap=True,gf_target=1.02)
vu=np.array([m.cu,m.Lu]); vf=np.array([m.cf,1.0])
J=m.jac_T(vu)-np.eye(2); w,V=np.linalg.eig(J)
ks=np.argmin(w.real); vs=V[:,ks].real; print('stable eig',w[ks],'vec',vs)
# stable manifold: integrate ODE backward in notional time from vu +/- eps*vs
def f(v): return m.T(v)-v
def manifold(sign,h=1e-3,steps=20000):
    v=vu+sign*1e-6*vs; pts=[v.copy()]
    for _ in range(steps):
        # backward RK4
        k1=-f(v);k2=-f(v+h/2*k1);k3=-f(v+h/2*k2);k4=-f(v+h*k3)
        v=v+h/6*(k1+2*k2+2*k3+k4); pts.append(v.copy())
        if v[0]<=1e-4 or v[1]<=1e-3 or v[0]>0.6 or v[1]>1.0: break
    return np.array(pts)
M1=manifold(+1); M2=manifold(-1)
print('manifold branch +: start',M1[0],'end',M1[-1],len(M1))
print('manifold branch -: start',M2[0],'end',M2[-1],len(M2))
np.save('manifold.npy',np.vstack([M2[::-1],M1]))
# classify grid under constant-gain learning
def classify(v0,gain=0.05,n=4000):
    path,_=m.learn(v0,n,gain)
    v=path[-1]
    if np.linalg.norm(v-vf)<1e-4: return 1
    if v[0]<1e-6: return -1
    return 0
cs=np.linspace(0.02,0.40,39); Ls=np.linspace(0.05,1.0,39)
G=np.array([[classify([c,L]) for c in cs] for L in Ls])
print('fractions: full',np.mean(G==1),'collapse',np.mean(G==-1),'other',np.mean(G==0))
np.save('grid.npy',G)
# critical L^e on the boundary for c^e = c^f (pessimism about employment only)
def crit_L(c,gain=0.05):
    lo,hi=0.05,1.0
    if classify([c,lo],gain)==1: return lo
    for _ in range(40):
        mid=(lo+hi)/2
        if classify([c,mid],gain)==1: hi=mid
        else: lo=mid
    return hi
for gain in [0.01,0.05,0.2]:
    print('gain',gain,'critical Le at ce=cf:',crit_L(m.cf,gain),' at ce=cu:',crit_L(m.cu,gain))

import numpy as np, sys
sys.path.insert(0,'.')
from floor_trap2 import BFkink, eig
from collections import Counter
m=BFkink(sig=0.5,beta=0.98,gf=1.03,ibar=0.02,d=0.012,n=6,phi=8)
vf=np.array([m.cf,1.0]); v2,g2=m.ss(m.roots[1])
def run(v,gain=0.05,ib_path=None,T=80000):
    v=np.array(v,float)
    for t in range(T):
        ib=None if ib_path is None else ib_path(t)
        cc,L,gg,i=m.temp_eq(*v,ib=ib); v=v+gain*(np.array([cc,L])-v)
        if ib_path is None or t>=300:
            if np.linalg.norm(v-vf)<1e-8: return 'full'
            if np.linalg.norm(v-v2)<1e-8: return 'trap'
            if v[0]<1e-6: return 'collapse'
    return 'none'
print('near grid:',dict(Counter(run([c,L]) for c in np.linspace(0.02,0.3,20) for L in np.linspace(0.9,1.0,20))))
print('deep grid:',dict(Counter(run([c,L]) for c in np.linspace(0.02,0.3,10) for L in np.linspace(0.3,0.9,10))))
def dstar(N,gain):
    lo,hi=0.0,0.4
    if run(vf,gain,lambda t: m.ibar+hi if t<N else m.ibar)!='trap': return np.inf
    for _ in range(22):
        mid=(lo+hi)/2
        if run(vf,gain,lambda t: m.ibar+mid if t<N else m.ibar)=='trap': hi=mid
        else: lo=mid
    return hi
for gain in [0.02,0.05,0.1]:
    print(f'gain {gain}: D* (pp per period) N=1,2,4,8,12:',np.round(100*np.array([dstar(N,gain) for N in [1,2,4,8,12]]),2))
print('cut to ZLB x 20 ->',run(vf,0.05,lambda t: 0.0 if t<20 else m.ibar))
print('from trap, cut to ZLB x 60 ->',run(v2,0.05,lambda t: 0.0 if t<60 else m.ibar))

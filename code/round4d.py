import numpy as np, sys
sys.path.insert(0,'.')
from floor_trap2 import BFkink
from scipy.optimize import brentq
from collections import Counter
m=BFkink(sig=0.5,beta=0.98,gf=1.03,ibar=0.02,d=0.012,n=6,phi=8)
vf=np.array([m.cf,1.0]); v2,_=m.ss(m.roots[1]); v1,_=m.ss(m.roots[0])
def teq_peg(ce,Le,i):
    f=lambda L: m.F(L,ce,Le,m.ibar,i=i)
    if f(1.0)<0: L=1.0
    else: L=brentq(f,1e-6,1.0,xtol=1e-15)
    _,g,q=m.blocks(L,Le,m.ibar,i); return q*ce,L
def run(v,gain=0.05,peg=None,N=0,T=80000):
    v=np.array(v,float)
    for t in range(T):
        if t<N: cc,L=teq_peg(*v,peg)
        else: cc,L,_,_=m.temp_eq(*v)
        v=v+gain*(np.array([cc,L])-v)
        if t>=max(N,300):
            if np.linalg.norm(v-vf)<1e-8: return 'full'
            if np.linalg.norm(v-v2)<1e-8: return 'trap'
    return 'none'
def bis(f,lo,hi,it=26):
    if f(hi)!='trap': return np.inf
    for _ in range(it):
        mid=(lo+hi)/2
        if f(mid)=='trap': hi=mid
        else: lo=mid
    return hi
print('Pegged-rate hike: i_t = ibar + D for N periods (realized rate), then the rule')
print('gain', [1,2,4,8,12])
for gain in [0.02,0.05,0.1]:
    print(gain,[round(100*bis(lambda D: run(vf,gain,m.ibar+D,N),0,0.3),3) for N in [1,2,4,8,12]])
# local basin picture near E_f
print('fine grid: c^e in [0.97,1.01] c^f, L^e in [0.97,1.0]')
cs=np.linspace(0.97,1.01,9); Ls=np.linspace(0.97,1.0,7)
for L in Ls[::-1]:
    print(f'  L^e={L:.3f}: ',''.join('T' if run([m.cf*c,L])=='trap' else 'F' for c in cs))
print('  columns c^e/c^f =',np.round(cs,3))

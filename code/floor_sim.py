import numpy as np, sys
sys.path.insert(0,'.')
from floor_trap import BFfloor, eig
from collections import Counter
np.set_printoptions(precision=5,suppress=True)
m=BFfloor(sig=0.5,beta=0.99,gf=1.03,n=10,phi=12)
vf=np.array([m.cf,1.0]); e=eig(m,vf-np.array([0,1e-6]),1e-8)
c,g,a,n,phi=m.cf,m.gf,0.5/0.5,m.n,m.phi; s=c+m.kap*g; D=m.Psi+phi*s
print('E_f numeric det',np.prod(e).real,'trace',np.sum(e).real)
print('E_f analytic det',c*(phi-(n-a))/D,'trace',(c*(n-a-1-2*phi)+m.kap*g*(n-phi)+m.kap)/D)
v1,g1=m.ss(m.roots[0]); v2,g2=m.ss(m.roots[1])
def run(v,gain=0.05,ib_path=None,T=60000):
    v=np.array(v,float)
    for t in range(T):
        ib=None if ib_path is None else ib_path(t)
        cc,L,gg,i=m.temp_eq(*v,ib=ib); v=v+gain*(np.array([cc,L])-v)
        if ib_path is None or t>=200:
            if np.linalg.norm(v-vf)<1e-8: return 'full'
            if np.linalg.norm(v-v2)<1e-8: return 'trap'
            if v[0]<1e-6: return 'collapse'
    return 'none'
cs=np.linspace(0.02,0.30,25); Ls=np.linspace(0.90,1.0,25)
cnt=Counter(run([cc,L]) for cc in cs for L in Ls); print('grid outcomes (c in [.02,.30], L in [.90,1]):',dict(cnt))
cnt=Counter(run([cc,L]) for cc in np.linspace(0.02,0.3,10) for L in np.linspace(0.3,0.9,10)); print('deep slack grid:',dict(cnt))
def dstar(N,gain):
    lo,hi=0.0,0.05
    if run(vf,gain,lambda t: m.ibar+hi if t<N else m.ibar)!='trap': return np.inf
    for _ in range(24):
        mid=(lo+hi)/2
        if run(vf,gain,lambda t: m.ibar+mid if t<N else m.ibar)=='trap': hi=mid
        else: lo=mid
    return hi
for gain in [0.02,0.05,0.1]:
    print(f'gain {gain}: D* (pp per period) N=1,2,4,8,12:',np.round(100*np.array([dstar(N,gain) for N in [1,2,4,8,12]]),3))
print('cut 1pp x 8 ->',run(vf,0.05,lambda t: m.ibar-0.01 if t<8 else m.ibar))
print('cut 2.5pp (to ZLB) x 20 ->',run(vf,0.05,lambda t: 0.0 if t<20 else m.ibar))
# exit from trap: does a cut/hike from E2 return to E_f?
def run_from(v0,path,gain=0.05): return run(v0,gain,path)
print('from trap, cut to 0 for 40 ->',run_from(v2,lambda t:0.0 if t<40 else m.ibar))

import numpy as np, sys
sys.path.insert(0,'.')
from floor_trap2 import BFkink
m=BFkink(sig=0.5,beta=0.98,gf=1.03,ibar=0.02,d=0.012,n=6,phi=8)
vf=np.array([m.cf,1.0]); v2,_=m.ss(m.roots[1]); v1,_=m.ss(m.roots[0])
def run(v,gain=0.05,ib_path=None,N=0,T=80000):
    v=np.array(v,float); irs=[]
    for t in range(T):
        ib=None if ib_path is None else ib_path(t)
        cc,L,gg,i=m.temp_eq(*v,ib=ib)
        if t<N: irs.append(i)
        v=v+gain*(np.array([cc,L])-v)
        if t>=max(N,300):
            if np.linalg.norm(v-vf)<1e-8: return 'full',irs
            if np.linalg.norm(v-v2)<1e-8: return 'trap',irs
    return 'none',irs
def bis(f,lo,hi,it=30):
    for _ in range(it):
        mid=(lo+hi)/2
        if f(mid)=='trap': hi=mid
        else: lo=mid
    return hi
# expectation shocks along rays from E_f (monotone direction: both down)
for name,dirn in [('both c^e and L^e down by x (proportional)',np.array([1,1])),('L^e only',np.array([0,1])),('c^e only',np.array([1,0]))]:
    x=bis(lambda x: run(vf*(1-x*dirn))[0],0,0.5)
    print(f'smallest expectation shock that tips, {name}: x = {100*x:.3f}%')
print('E_1 relative to E_f: c',100*(1-v1[0]/vf[0]),'% L',100*(1-v1[1]),'%')
# realized rate under the tipping hike
print('gain N   D*(intercept, pp)   avg realized rise in i (pp)')
for gain in [0.05,0.1]:
    for N in [4,8,12]:
        D=bis(lambda D: run(vf,gain,lambda t: m.ibar+D if t<N else m.ibar,N)[0],0,0.5,24)
        out,irs=run(vf,gain,lambda t: m.ibar+D if t<N else m.ibar,N)
        print(f'{gain} {N:3d}   {100*D:7.2f}            {100*(np.mean(irs)-m.ibar):.3f}  (max {100*(max(irs)-m.ibar):.3f})')
# pass-through of intercept to realized rate at E_f expectations
c,L,g,i=m.temp_eq(m.cf,1.0,ib=m.ibar+0.01); print('pass-through of a 1pp intercept rise to realized i:',100*(i-m.ibar),'pp; 1/(1+phi*s/Psi-ish)')

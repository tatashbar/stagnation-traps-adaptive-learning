import numpy as np, sys
sys.path.insert(0,'.')
from floor_trap2 import BFkink, eig
m0=None
print('(2) zero floor, sigma>1 roots: growth at root')
for sig in [1.5,2.0,3.0]:
    m=BFkink(sig=sig,beta=0.97,gf=1.02,ibar=0.02,d=0.0,n=8,phi=12)
    for L in m.roots:
        if L<m.Lkink: v,g=m.ss(L); print(f'  sig={sig} L={L:.4f} implied g={g:.5f} (needs g>=1), beta*g^(1-s)={0.97*g**(1-sig):.4f} psi={m.psi(L):.4f}')
m=BFkink(sig=0.5,beta=0.98,gf=1.03,ibar=0.02,d=0.012,n=6,phi=8)
vf=np.array([m.cf,1.0]); v2,_=m.ss(m.roots[1]); v1,_=m.ss(m.roots[0])
def path(v,gain=0.05,ib_path=None,T=80000,keep=None):
    v=np.array(v,float)
    for t in range(T):
        ib=None if ib_path is None else ib_path(t)
        cc,L,gg,i=m.temp_eq(*v,ib=ib); v=v+gain*(np.array([cc,L])-v)
        if keep is not None and t==keep-1: return v
        if ib_path is None or t>=300:
            if np.linalg.norm(v-vf)<1e-8: return 'full'
            if np.linalg.norm(v-v2)<1e-8: return 'trap'
    return 'none'
def bis(f,lo,hi,it=40):
    for _ in range(it):
        mid=(lo+hi)/2
        if f(mid)=='trap': lo=mid
        else: hi=mid
    return (lo+hi)/2
print('(3) basin boundary: largest L^e that still tips, for given c^e')
for cr in [1.02,1.01,1.0,0.99,0.98,0.95,0.9,0.8]:
    ce=m.cf*cr
    drop=bis(lambda x: path([ce,1-x]),0.0,0.2)
    print(f'  c^e = {cr:.2f} c^f: tips iff L^e < {1-drop:.5f}')
print('  E_1 =',v1,' E_2 =',v2,' E_f =',vf)
print('  stable eigvec at E_1:',np.linalg.eig(m.jac_T(v1,h=1e-9)-np.eye(2)))
# post-hike expectation point at D* (N=12, gain .05) and just below
for D in [0.0610,0.0615]:
    vN=path(vf,0.05,lambda t: m.ibar+D,keep=12)
    print(f'  hike {D} x12: v_N = c {vN[0]:.6f} ({vN[0]/m.cf:.5f} c^f), L {vN[1]:.6f}; outcome',path(vN,0.05,None))
# temp eq at E_f expectations under hike: c and L
for D in [0.01,0.06]:
    c,L,g,i=m.temp_eq(m.cf,1.0,ib=m.ibar+D); print(f'  hike {D}: temp c={c:.5f} ({c/m.cf:.4f} c^f) L={L:.5f}')

"""Round 5: separation between basin radius and held-hike threshold."""
import numpy as np, sys
sys.path.insert(0,'.')
from floor_trap2 import BFkink, eig
from scipy.optimize import brentq
P=dict(A=dict(sig=0.5,beta=0.98,gf=1.03,ibar=0.02,d=0.012,n=6,phi=8),
       W=dict(sig=0.5,beta=0.98,gf=1.04,ibar=0.08,d=0.02,n=6,phi=8),
       V=dict(sig=0.7,beta=0.98,gf=1.04,ibar=0.06,d=0.02,n=3,phi=3+3/7+2))
case=sys.argv[1]; m=BFkink(**P[case])
vf=np.array([m.cf,1.0]); z=[L for L in m.roots if L<m.Lkink]; v1,_=m.ss(z[0]); v2,g2=m.ss(z[-1])
def Tpeg(v,i):
    ce,Le=v; f=lambda L: m.F(L,ce,Le,m.ibar,i=i)
    L=brentq(f,1e-6,2.0,xtol=1e-15); _,g,q=m.blocks(L,Le,m.ibar,i); return np.array([q*ce,L])
h=1e-8; v0=np.array([m.cf,1-1e-6])
Jp=np.column_stack([(Tpeg(v0+h*e,m.ibar)-Tpeg(v0-h*e,m.ibar))/(2*h) for e in np.eye(2)])-np.eye(2)
ev,V=np.linalg.eig(Jp); k=np.argmax(ev.real); lam=ev[k].real
W=np.linalg.inv(V); w=W[k].real; eu=V[:,k].real
if eu[1]>0: eu=-eu; w=-w    # e_u points toward lower L
b=(Tpeg(v0,m.ibar+1e-6)-Tpeg(v0,m.ibar-1e-6))/2e-6
print(case,P[case]); print(f' E1 gap {1-z[0]:.4f}  trap gap {1-z[-1]:.4f}  trap growth {g2:.4f} vs gf {m.gf}')
print(f' peg Jacobian eig {ev.real}, lambda={lam:.3f}, e_u={eu}, w.b={w@b:.4f}')
def run(v,gain,i=None,N=0,T=40000):
    v=np.array(v,float)
    for t in range(T):
        if t<N: cc,L=Tpeg(v,i)
        else: cc,L,_,_=m.temp_eq(*v)
        v=v+gain*(np.array([cc,L])-v)
        if t>=max(N,200):
            if np.linalg.norm(v-vf)<1e-7: return 'full'
            if np.linalg.norm(v-v2)<1e-7: return 'trap'
    return 'none'
def bis(f,lo,hi,it=22):
    if f(hi)!='trap': return np.inf
    for _ in range(it):
        mid=(lo+hi)/2
        if f(mid)=='trap': hi=mid
        else: lo=mid
    return hi
# basin radius in relative coordinates: min over directions of tipping shock
angs=np.linspace(0,2*np.pi,24,endpoint=False); rs=[]
for th in angs:
    dvec=np.array([np.cos(th),np.sin(th)])
    r=bis(lambda x: run(vf*(1+x*dvec),0.05),0,0.3,18); rs.append(r)
rs=np.array(rs); j=np.argmin(rs)
print(f' basin radius r_B (relative, min over 24 directions) = {100*rs[j]:.3f}% at angle {np.degrees(angs[j]):.0f} deg (c^e,L^e)')
print('  by direction (deg: %):',{int(np.degrees(a)):round(100*r,2) for a,r in zip(angs,rs) if np.isfinite(r)})
# distance along -e_u direction (unstable direction of the hold), relative
du=eu/vf; du=du/np.linalg.norm(du)
r_u=bis(lambda x: run(vf*(1+x*du),0.05),0,0.3,22); print(f' distance to boundary along hold direction e_u: {100*r_u:.3f}%')
for gain in [0.02,0.05]:
    print(f' gain {gain}: N, D*(pp), D*((1+g lam)^N-1)/lam [should be ~flat], hold of a CUT of same size ->')
    for N in [4,8,12,16,20]:
        D=bis(lambda D: run(vf,gain,m.ibar+D,N),0,0.5)
        Dc=run(vf,gain,m.ibar-(D if np.isfinite(D) else 0.01),N)
        print(f'   N={N:2d} D*={100*D:.4f}  scaled={100*D*((1+gain*lam)**N-1)/lam:.4f}  cut-hold -> {Dc}')

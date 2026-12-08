import numpy as np, sys, json
sys.path.insert(0,'.')
from model import BF
np.set_printoptions(precision=5, suppress=True)
def outcome(m,v0,gain,ib_path=None,n=200000):
    vf=np.array([m.cf,1.0]); L0=m.Lu/m.gu; q0=(m.piw/m.beta)**(1/m.sig)
    v=np.array(v0,float)
    for t in range(n):
        ib=None if ib_path is None else ib_path(t)
        c,L,g,i=m.temp_eq(v[0],v[1],ib)
        a=gain(t) if callable(gain) else gain
        v=v+a*(np.array([c,L])-v)
        hiking = ib_path is not None and ib is not None and ib!=m.ibar
        if not hiking:
            if v[1]<=L0 and q0*v[0]/m.Psi<=L0: return -1,t
            if np.linalg.norm(v-vf)<1e-6: return 1,t
    return 0,n
def grid_check(m,gain=0.05):
    cs=np.linspace(0.02,0.40,30); Ls=np.linspace(0.05,1.0,30)
    G=np.array([[outcome(m,[c,L],gain)[0] for c in cs] for L in Ls])
    return {'full':float(np.mean(G==1)),'collapse':float(np.mean(G==-1)),'other':float(np.mean(G==0))}
def dstar(m,N,gain,lo=0.0,hi=0.5):
    path=lambda D:(lambda t: m.ibar+D if t<N else m.ibar)
    if outcome(m,[m.cf,1.0],gain,path(hi))[0]==1: return np.inf
    for _ in range(30):
        mid=(lo+hi)/2
        if outcome(m,[m.cf,1.0],gain,path(mid))[0]==1: lo=mid
        else: hi=mid
    return hi
res={}
base=BF(cap=True,gf_target=1.02)
print('grid',grid_check(base))
print('cut check (D=-ibar, N=40):',outcome(base,[base.cf,1.0],0.05,lambda t: 0.0 if t<40 else base.ibar))
for cap in [True,False]:
  for phi in [1.0,1.5,3.0]:
    m=BF(cap=cap,phi=phi,gf_target=1.02)
    for gain in [0.02,0.05,0.1]:
        row=[dstar(m,N,gain) for N in [1,4,8,20,40]]
        res[f'cap={cap},phi={phi},gain={gain}']=row
        print(f'cap={cap} phi={phi} gain={gain}  D*(N=1,4,8,20,40) =',np.round(row,4))
# decreasing gain 1/(t+t0)
m=BF(cap=True,gf_target=1.02)
for t0 in [10,20,50]:
    row=[dstar(m,N,lambda t,t0=t0:1/(t+t0)) for N in [1,4,8,20,40]]
    print(f'decreasing gain 1/(t+{t0}) D* =',np.round(row,4))
json.dump({k:[float(x) for x in v] for k,v in res.items()},open('hike_thresholds.json','w'),indent=1)

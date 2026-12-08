"""Round 2: tipping hike vs the neutral nominal rate ibar (quarterly calibration).
g^f = 1.005 per quarter (2% a year), beta=.99, sigma=2, gamma=1.05, alpha=.5, phi=1.5.
pibar_w set so that the full-employment nominal rate equals ibar."""
import numpy as np, sys, json
sys.path.insert(0,'.')
from model import BF
def make(ib,phi=1.5,sig=2.0,gf=1.005,beta=0.99):
    piw=beta*(1+ib)/gf**(sig-1)
    return BF(beta=beta,sig=sig,gam=1.05,alpha=0.5,piw=piw,phi=phi,gf_target=gf)
def tips(m,D,N,gain,T=20000):
    vf=np.array([m.cf,1.0]); vu=np.array([m.cu,m.Lu]); L0=m.Lu/m.gu; q0=(m.piw/m.beta)**(1/m.sig)
    v=vf.copy()
    for t in range(T):
        ib=m.ibar+D if t<N else m.ibar
        c,L,g,i=m.temp_eq(*v,ib=ib); v=v+gain*(np.array([c,L])-v)
        if t>=N:
            if (v<vu).all() or (v[1]<=L0 and q0*v[0]/m.Psi<=L0): return True   # below E_u => collapse (Thm)
            if np.linalg.norm(v-vf)<1e-7: return False
    return None
def dstar(m,N,gain):
    lo,hi=0.0,0.2
    if not tips(m,hi,N,gain): return np.inf
    for _ in range(26):
        mid=(lo+hi)/2
        if tips(m,mid,N,gain): hi=mid
        else: lo=mid
    return hi
out={}
for ib in [0.0005,0.001,0.0025,0.004]:
    m=make(ib)
    row={}
    for gain in [0.02,0.05]:
        for N in [4,8,12]:
            row[f'g{gain}_N{N}']=dstar(m,N,gain)
    out[ib]=row
    print(f'ibar={ib:.4f} ({4*ib*100:.1f}% a year): stagnation gap 1-Lu={1-m.Lu:.4f} (closed form {1-(1+ib)**(-2):.4f}); '
          +'; '.join(f'{k}: {4*100*v:.2f}pp/yr' for k,v in row.items()))
json.dump({str(k):v for k,v in out.items()},open('scaling.json','w'),indent=1)

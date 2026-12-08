import numpy as np, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,'.')
from learnable import BFpsi2
from model import BF
np.set_printoptions(precision=5, suppress=True)
m=BFpsi2(psimin=0.9702,Lm=0.99,w=0.001,sig=0.8,beta=0.97,ibar=0.005,gf=1.03,phi=2.0)
vf=np.array([m.cf,1.0]); v2,_=m.ss(m.roots[1])
# inspect 'none' cases: where do they go
for v0 in [[0.05,0.5],[0.1,0.6],[0.05,0.9]]:
    v=np.array(v0,float)
    for t in range(200000):
        c,L,g,i=m.temp_eq(*v); v=v+0.05*(np.array([c,L])-v)
    print(v0,'-> after 2e5 steps',v,'dist to E_2',np.linalg.norm(v-v2),'g',g)
# proved sufficient tipping bound (baseline, calibration A and quarterly):
# tipping if (1-(1-gam)^N) (E_f - T_{ibar+D}(E_f)) >= E_f - E_u componentwise
def bound(mb,N,gain):
    vf=np.array([mb.cf,1.0]); vu=np.array([mb.cu,mb.Lu]); a=1-(1-gain)**N
    f=lambda D: (a*(vf-mb.T(vf,ib=mb.ibar+D)) - (vf-vu)).min()
    hi=1e-4
    while f(hi)<0:
        hi*=2
        if hi>50: return np.inf
    lo=0.0
    for _ in range(50):
        mid=(lo+hi)/2
        if f(mid)>=0: hi=mid
        else: lo=mid
    return hi
mA=BF(gf_target=1.02,phi=1.0)
print('calib A, gain .05: proved sufficient D (N=4,8,20,40):',[round(bound(mA,N,0.05),4) for N in [4,8,20,40]],' (numerical D*: 0.280 0.122 0.042 0.023)')
def make(ib,phi=1.5):
    beta,sig,gf=0.99,2.0,1.005
    return BF(beta=beta,sig=sig,gam=1.05,alpha=0.5,piw=beta*(1+ib)/gf**(sig-1),phi=phi,gf_target=gf)
for ib in [0.0005,0.001,0.0025]:
    mb=make(ib); b=bound(mb,12,0.05)
    print(f'quarterly ibar={ib}: proved sufficient D(N=12,gain .05) = {400*b:.2f}pp/yr;  ratio to ibar {b/ib:.2f}')

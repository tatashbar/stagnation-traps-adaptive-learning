"""Round 2: monotonicity of the learning map on the order interval I=(0,c^f]x(0,1],
conditions C1-C3, closed form for L^u, and an unordered basin boundary."""
import numpy as np, sys
sys.path.insert(0,'.')
from model import BF
def calibs():
    yield 'A', BF(gf_target=1.02, phi=1.0)
    yield 'A phi=1.5', BF(gf_target=1.02, phi=1.5)
    yield 'B', BF(beta=0.96,sig=2.0,gam=1.55,alpha=0.17,piw=0.96/1.0099,phi=1.5,gf_target=1.05)
for name,m in calibs():
    phic=(m.sig-1)*m.Psi*m.Lkink*m.Lu/(m.kap*m.gu)
    C1=m.cu<m.cf; C2=m.kap*m.gu/m.Lu<m.Psi
    Lu_cf=(1+m.ibar)**(-m.sig/(m.sig-1))
    print(f'{name}: ibar={m.ibar:.5f} Lu={m.Lu:.6f} closed form={Lu_cf:.6f}  C1 cu<cf {C1}  C2 {C2}  phi={m.phi} phi_c={phic:.3f}')
    # monotonicity check on a fine grid of I: finite differences of T
    cs=np.linspace(1e-3,m.cf,120); Ls=np.linspace(1e-3,1.0,120); h=1e-7; bad=0; minJ12=np.inf
    for c in cs:
        for L in Ls:
            T0=m.T(np.array([c,L]))
            Tc=m.T(np.array([c+h,L])); TL=m.T(np.array([c,L+h])) if L+h<=1 else None
            if (Tc-T0)[0]<-1e-9 or (Tc-T0)[1]<-1e-9: bad+=1
            if TL is not None:
                d=(TL-T0)/h; minJ12=min(minJ12,d[0])
                if d[0]<-1e-6 or d[1]<-1e-6: bad+=1
            if T0[0]>m.cf+1e-10 or T0[1]>1+1e-10: bad+=1
    print(f'   grid violations of monotonicity/invariance on I: {bad}; min dT_c/dL^e = {minJ12:.4g}')
# monotone in ibar
m=BF(gf_target=1.02)
ok=all((m.T(np.array([c,L]),ib=m.ibar+0.01)<=m.T(np.array([c,L]))+1e-12).all() for c in np.linspace(0.01,m.cf,40) for L in np.linspace(0.01,1,40))
print('T decreasing in ibar on grid:',ok)
# unordered stable manifold: c^e strictly decreasing along it as L^e rises?
M=np.load('manifold.npy'); I=(M[:,1]<=1)&(M[:,0]<=m.cf)
Ms=M[I][np.argsort(M[I][:,1])]
print('stable manifold within I: c^e monotone decreasing in L^e:',bool(np.all(np.diff(Ms[:,0])<=1e-12)), ' c range',Ms[:,0].min(),Ms[:,0].max())

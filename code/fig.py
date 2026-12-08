import numpy as np, sys
sys.path.insert(0,'.')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from model import BF
m=BF(cap=True,gf_target=1.02,phi=1.0)
M=np.load('manifold.npy'); G=np.load('grid.npy')
cs=np.linspace(0.02,0.40,39); Ls=np.linspace(0.05,1.0,39)
fig,ax=plt.subplots(figsize=(6.5,4.5))
CC,LL=np.meshgrid(cs,Ls)
ax.scatter(CC[G==1],LL[G==1],s=6,c='#4C78A8',label='converges to full employment')
ax.scatter(CC[G!=1],LL[G!=1],s=6,c='#E45756',label='collapses')
ax.plot(M[:,0],M[:,1],'k-',lw=1.5,label='stable manifold of stagnation steady state')
for D,N,col in [(0.040,20,'#54A24B'),(0.043,20,'#F58518')]:
    p,_=m.learn([m.cf,1.0],3000,0.05,lambda t,D=D,N=N: m.ibar+D if t<N else m.ibar)
    ax.plot(p[:,0],p[:,1],'-',color=col,lw=1,label=f'20-period hike of {D:.3f}')
ax.plot(m.cf,1,'o',c='#4C78A8',ms=8); ax.plot(m.cu,m.Lu,'s',c='k',ms=7)
ax.set_xlabel('expected normalized consumption c^e'); ax.set_ylabel('expected employment L^e')
ax.set_xlim(0.15,0.30); ax.set_ylim(0.6,1.01); ax.legend(fontsize=7,loc='lower right')
ax.set_title('Learning dynamics, baseline Benigno-Fornaro (calibration A)',fontsize=9)
fig.tight_layout(); fig.savefig('phase_plane.png',dpi=300)

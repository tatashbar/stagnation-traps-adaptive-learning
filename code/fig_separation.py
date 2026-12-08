"""Figure 2: held-hike threshold vs hold length, sets A, W, V (gain 0.05), with the law
D*(N) = K*lam/((1+g*lam)^N - 1), K fitted at N=12. Thresholds and lambda from the round5.py outputs, basin radii from the basin_radius.py outputs."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
N=np.array([4,8,12,16,20]); g=0.05
data={'A':(7.986,[0.7214,0.1485,0.0367,0.0095,0.0025],0.39),
      'W':(7.977,[2.7075,0.5716,0.1421,0.0367,0.0095],1.52),
      'V':(4.099,[5.9267,1.8454,0.7529,0.3349,0.1543],2.34)}
cols={'A':'#257de0','W':'#f47230','V':'#00b894'}; mk={'A':'o','W':'s','V':'^'}
fig,ax=plt.subplots(figsize=(6.4,4.2))
Nf=np.linspace(4,20,100)
for k,(lam,D,rB) in data.items():
    K=D[2]*((1+g*lam)**12-1)/lam
    ax.plot(Nf,K*lam/((1+g*lam)**Nf-1),color=cols[k],lw=1.2,alpha=0.8)
    ax.plot(N,D,mk[k],color=cols[k],ms=7,mec='white',mew=1.5,label=f'Set {k}: basin radius {rB}%')
    ax.annotate(f'Set {k}',(20,D[-1]),xytext=(6,0),textcoords='offset points',va='center',fontsize=9,color='#191919')
ax.set_yscale('log'); ax.set_xlabel('Hold length N (periods)'); ax.set_ylabel('Hike that tips, points above neutral (log)')
ax.set_xlim(3,23); ax.grid(True,which='major',color='#e6e6e6',lw=0.6); ax.set_axisbelow(True)
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.legend(frameon=False,fontsize=8.5,loc='lower left')
ax.set_title(r'Markers: computed thresholds. Lines: the law $K\lambda/((1+\bar{\gamma}\lambda)^N-1)$',fontsize=9,color='#666666')
fig.tight_layout(); fig.savefig('fig_separation.pdf'); fig.savefig('fig_separation.png',dpi=300)

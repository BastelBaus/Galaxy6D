import sys; sys.path.insert(0,'.')
import numpy as np, flex, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=3500/flex.E_
kk=lambda K,i:1/np.linalg.inv(K)[i,i]
def ks(L,U,H):
    ref=(0,0,H+10)
    up=flex.spiral_plate(6,25,3,U[1],U[0],3.0,H,30,ref)*S; b=flex.spiral_plate(6,25,3,L[1],L[0],3.0,0,30,ref)*S+up
    return [kk(b,i) for i in range(6)], kk(up,2)
V={'R6 gedruckt (Abstand 24)':((1.7,360),(1.7,360),24,'#9e9e9e','--',1.8),
   'R9 weich (Abstand 24)':((1.4,333),(0.9,260),24,'#c62828','-.',2.0),
   'V5 (Abstand 36,2, Kegelfeder)':((1.66,363),(1.23,357.5),36.2,'#1565c0','-',2.4)}
K={n:ks(*v[:3]) for n,v in V.items()}
AX=[('X schieben','mm',7),('Y schieben','mm',7),('Z drücken (−) / ziehen (+)','mm',6),('Kippen (Roll)','°',9),('Kippen (Pitch)','°',9),('Drehen (Yaw)','°',15)]
fig,axs=plt.subplots(2,3,figsize=(16,9.5)); k0=K['R6 gedruckt (Abstand 24)']
for i,(ax,(t,u,r)) in enumerate(zip(axs.flat,AX)):
    x=np.linspace(-r,4 if i==2 else r,200); lines=[]
    for n,(L,U,H,c,ls,lw) in V.items():
        kb,ku=K[n]
        y=np.where(x<0,kb[2]*x,ku*x) if i==2 else kb[i]*(x if u=='mm' else np.radians(x))
        ax.plot(x,y,color=c,ls=ls,lw=lw,label=n)
        if n.startswith('R6'): continue
        lines.append(f'{n.split(" (")[0]}: '+(f'Drücken {kb[2]/k0[0][2]:.2f}, Ziehen {ku/k0[1]:.2f}' if i==2 else f'{kb[i]/k0[0][i]:.2f}'))
    ax.axhline(0,color='#999',lw=.6); ax.axvline(0,color='#999',lw=.6); ax.grid(alpha=.3)
    ax.set_title(t,fontsize=12,weight='bold'); ax.set_xlabel('Weg [mm]' if u=='mm' else 'Winkel [°]'); ax.set_ylabel('Kraft [N]' if u=='mm' else 'Moment [Nmm]')
    ax.text(.03,.97,'Steifigkeit relativ zu R6:\n'+'\n'.join(lines),transform=ax.transAxes,va='top',fontsize=8.5,bbox=dict(fc='w',ec='none',alpha=.85))
axs[0,0].legend(fontsize=9,loc='lower right')
fig.suptitle('Federkennlinien am Puck bis zu den Anschlägen: gedruckt (R6), weich (R9) und V5. Balkenmodell PLA, Kegelfeder als flache Feder gerechnet',fontsize=12)
fig.tight_layout(rect=(0,0,1,.96)); fig.savefig('/mnt/project-files/mechanik/v5/Federkennlinien_V5.png',dpi=130)
for n in K: print(n,np.round(np.array(K[n][0])/np.array(k0[0]),2),round(K[n][1]/k0[1],2))

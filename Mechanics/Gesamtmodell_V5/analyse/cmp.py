import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle as R
r=np.linspace(6,25,80); xi=np.clip((25-r)/19,0,1); W=6*(3*xi**2-2*xi**3)
fig,axs=plt.subplots(1,3,figsize=(18,6.5),sharey=True)
cases=[('V5 heute: obere Feder flach',53.24,0*W,62.74,72.7),
       ('Gleich wie unten: außen tiefer, innen hoch',50.34,W,59.84,69.8),
       ('Gespiegelt: innen tiefer (Rand 2,2 mm höher)',55.44,-0.55*W,64.94,74.9)]
for ax,(t,zr,c,zk,H) in zip(axs,cases):
    for sgn in (1,-1):
        rr=sgn*r
        ax.fill_between(rr,zr+c,zr+c+3,color='#e57373',label='obere Feder (Ruhe)' if sgn>0 else None)
        ax.plot(rr,zr+c-W+3*0,'--',color='#c62828',lw=1.2,label='Unterkante beim Drücken 6 mm' if sgn>0 else None)
    ax.add_patch(R((15,24.24),8.3,25,fc='#66bb6a',alpha=.35,label='Akku (vorne, ab R15)')); ax.add_patch(R((-23.3,24.24),8.3,25,fc='#66bb6a',alpha=.35))
    ax.add_patch(R((-30,45.74),19.75,1.6,fc='#8d6e63')); ax.add_patch(R((10.25,45.74),19.75,1.6,fc='#8d6e63',label='Sensorplatine'))
    ax.add_patch(R((16,47.34),7,2.5,fc='#2e7d32',label='GY-273'))
    kz=zr+3+6.5
    ax.add_patch(R((-25,kz),50,6,fc='#fff176',ec='k',label='Knopf'))
    ax.add_patch(R((-29.5,kz+6),59,4,fc='#bdbdbd',ec='k',label='Puck'))
    if t.startswith('Gleich'):
        for x in (-20,20): ax.add_patch(R((x-1,kz+6-1.3),2,2.6,fc='#1565c0',label='Magnet Ø2×1,5 (Knopf/Puck)' if x>0 else None))
    else:
        for x in (-20,20): ax.add_patch(R((x-0.75,kz+1),1.5,1.5,fc='#1565c0',label='Magnet' if x>0 else None))
    ax.axhline(kz+10,color='k',lw=.8); ax.text(-29,kz+10.6,f'Gesamthöhe {H:.1f} mm',fontsize=11)
    ax.set_title(t,fontsize=12); ax.set_xlim(-31,31); ax.set_ylim(40,78); ax.set_aspect('equal'); ax.grid(alpha=.2); ax.set_xlabel('Radius [mm]')
axs[0].set_ylabel('z [mm]'); axs[1].legend(loc='lower center',fontsize=8,ncol=2)
plt.suptitle('Obere Feder: Varianten im Schnitt (schematisch). Rot gestrichelt = Federunterseite ganz gedrückt',fontsize=13)
plt.tight_layout(); fig.savefig('/mnt/project-files/mechanik/v5/V5_obere_Feder_Varianten.png',dpi=90)

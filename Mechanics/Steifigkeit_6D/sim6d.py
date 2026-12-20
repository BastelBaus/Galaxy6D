"""Galaxy6D: 6-Achsen-Steifigkeit der Knopf-Aufhängung.
Jede Feder wird als Wendel aus 3D-Balkenelementen gerechnet (unten eingespannt,
oben starre Scheibe), die drei Federn werden am Knopf zu einer 6x6-Steifigkeit
zusammengesetzt. Ausgabe: Weg bei 2 N Fingerkraft je Achse; für Drehungen als
Weg am Knopfrand (R=25 mm) bei 2 N am Rand.
"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from stiff import *
from flex import spiral_plate
H=20.0
designs=[
 ('Version_08: Metallfeder 25×6, senkrecht, R22,6', spring_K(5.5,10,H,*STEEL,('rd',0.5)), 22.6, 7, 0),
 ('Druckfeder F2, senkrecht, R19',                  spring_K(8,3,H,*PETG,('sq',1.7)),     19,   7, 0),
 ('V2: Doppelhelix F6, 45° geneigt, R21',          spring_K(8,1.5,H,*PETG,('sq',1.2),starts=2), 21, 0, 45),
 ('V3: F7 (2 mm Draht), Knopf Ø50, 10° nach innen', spring_K(10,4,24,*PETG,('sq',2.0)), 17, 0, 0, -10, 24),
]
axes=['X schieben','Y schieben','Z drücken','Kippen X','Kippen Y','Drehen Z']
rows=[]
for d in designs:
    name,Ks,r,dz,g=d[:5]; b=d[5] if len(d)>5 else 0; h=d[6] if len(d)>6 else H
    t=travels(knob_K_tilt(Ks,r,h,h+dz,b,g)); rows.append(t)
    print(f'{name:48s} Faktor max/min {t.max()/t.min():.1f}  ', ' '.join(f'{v:5.2f}' for v in t))
# V4: Doppel-Spiralfeder (2 Ebenen, 3 Arme 270°, 2x2 mm, Abstand 20)
_K4=spiral_plate(6,25,3,270,2.0,2.0,0,24,(0,0,30))+spiral_plate(6,25,3,270,2.0,2.0,20,24,(0,0,30))
t=travels(_K4); rows.append(t); designs.append(('V4: Doppel-Spiralfeder, Knopf Ø50',)) 
print(f"{'V4: Doppel-Spiralfeder, Knopf Ø50':48s} Faktor max/min {t.max()/t.min():.1f}  ", ' '.join(f'{v:5.2f}' for v in t))
out=sys.argv[1] if len(sys.argv)>1 else 'sim6d.png'
cols=['#257de0','#f47230','#00b894','#f2a600','#ee7fac']
fig,ax=plt.subplots(figsize=(9,4.6))
w=0.165; x=np.arange(6)
for i,(d,t) in enumerate(zip(designs,rows)):
    ax.bar(x+(i-2)*w,t,w-0.03,color=cols[i],label=f'{d[0]}  (Faktor {t.max()/t.min():.1f})',zorder=3)
ax.set_xticks(x,axes,color='#191919'); ax.set_ylabel('Weg bei 2 N [mm]',color='#666666')
ax.grid(axis='y',color='#e6e6e6',zorder=0); ax.spines[['top','right']].set_visible(False)
for s in ['left','bottom']: ax.spines[s].set_color('#bbbbbb')
ax.tick_params(colors='#666666')
ax.set_title('Weg je Achse bei gleicher Fingerkraft (2 N, Drehungen am Knopfrand R25)\nFaktor = größter / kleinster Weg; ideal 1',fontsize=10,color='#191919',loc='left')
ax.legend(frameon=False,fontsize=8.5,loc='upper right')
plt.tight_layout(); plt.savefig(out,dpi=130)

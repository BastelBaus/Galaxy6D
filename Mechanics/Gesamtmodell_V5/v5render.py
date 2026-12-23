import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
sys.path.insert(0,'/home/user/galaxy6d/Mechanics/Gesamtmodell_V5'); import gehaeuse_v5 as v
from build123d import Plane
P = v.parts()
COL = {'Z1':'#b0bec5','Z2':'#78909c','Z3':'#424242','Z4':'#ffcc80','Z5':'#66bb6a','Z6':'#42a5f5','Z7':'#ab47bc','Z8':'#ef5350',
       'Z1':'#b0bec5','Z9':'#26a69a','Z10':'#8d6e63','Z11':'#ffb74d','Z12':'#e57373','Z13':'#5c6bc0','Z15':'#fff176','Z16':'#d32f2f',
       'Z18':'#2e7d32','Z19':'#0288d1','Z20':'#bdbdbd'}
def col(n):
    k=n.split('_')[0]; return COL.get(k,'#9e9e9e')
def mesh(s):
    vt, tr = s.tessellate(0.15, 0.4); V=np.array([[p.X,p.Y,p.Z] for p in vt]); return V, np.array(tr)
def draw(ax, shapes, elev, azim, light=np.array([0.4,-0.6,0.7])):
    for n,s in shapes:
        V,T = mesh(s); F=V[T]; nrm=np.cross(F[:,1]-F[:,0],F[:,2]-F[:,0]); nl=np.linalg.norm(nrm,axis=1)+1e-12; nrm/=nl[:,None]
        sh=0.45+0.55*np.clip(nrm@(light/np.linalg.norm(light)),0,1)
        c=np.array(matplotlib.colors.to_rgb(col(n)))
        pc=Poly3DCollection(F,facecolors=np.clip(c[None]*sh[:,None],0,1),edgecolor='none'); ax.add_collection3d(pc)
    ax.set_xlim(-37,37); ax.set_ylim(-37,37); ax.set_zlim(0,74); ax.set_box_aspect((1,1,1)); ax.view_init(elev,azim); ax.axis('off')
from build123d import Box, Pos, Align
cutter = Pos(0,-50,-1)*Box(100,50,100,align=(Align.CENTER,Align.MIN,Align.MIN))   # vordere Hälfte (y<0) weg ... wir behalten y>0
half = Pos(-50,0,-1)*Box(50,100,100,align=(Align.MIN,Align.CENTER,Align.MIN))
fig = plt.figure(figsize=(16,16))
ax=fig.add_subplot(221,projection='3d'); draw(ax, list(P.items()), 20, -60); ax.set_title('V5 außen', fontsize=14)
cut=[(n, s - half) for n,s in P.items()]; cut=[(n,s) for n,s in cut if s.volume>0.5]
ax=fig.add_subplot(222,projection='3d'); draw(ax, cut, 12, -20); ax.set_title('V5 aufgeschnitten (x<0 entfernt)', fontsize=14)
inner=[(n,s) for n,s in P.items() if not n.startswith(('Z1_','Z20','Z15','Z4_'))]
ax=fig.add_subplot(223,projection='3d'); draw(ax, inner, 25, -110); ax.set_title('Innenleben ohne Röhre, Einsatz, Knopf, Puck', fontsize=14)
cut2=[(n, s - (Pos(0,-50,-1)*Box(100,50,100,align=(Align.CENTER,Align.MIN,Align.MIN)))) for n,s in P.items()]
cut2=[(n,s) for n,s in cut2 if s.volume>0.5]
ax=fig.add_subplot(224,projection='3d'); draw(ax, cut2, 8, -90); ax.set_title('Schnitt von vorne (y<0 entfernt, Akku vorne)', fontsize=14)
plt.tight_layout(); fig.savefig('/mnt/project-files/mechanik/v5/V5_CAD_Ansichten.png', dpi=80)
print(sorted(P))

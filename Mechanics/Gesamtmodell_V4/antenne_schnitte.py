"""Schnitte durch die Antenne (Draufsicht z20, Seitenschnitt 210°).  python antenne_schnitte.py  (nach unterteil.py stl)"""
import trimesh, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as PP
import sys; sys.argv=['x']; exec(open('unterteil.py').read().split("if __name__")[0])
P=parts()
d_blk=P['U7_Antenne_40,5x20,3'].distance_to(P['U2_Eisenklotz_D60x12']); d_bat=P['U7_Antenne_40,5x20,3'].distance_to(P['U3_Akku_HJ802540_Bauraum'])
d_scr=min(P['U7_Antenne_40,5x20,3'].distance_to(P[k]) for k in P if 'Schraube' in k)
d_x=P['U7_Antenne_40,5x20,3'].distance_to(P['U5_XIAO_ESP32S3'])
print(d_blk,d_bat,d_scr,d_x)
C={'U1_Deckel':'#1f5fbf','U2_Eisenklotz_D60x12':'#777','U3_Akku_HJ802540_Bauraum':'#f2a531','U4_Unterteil':'#c62828','U5_XIAO_ESP32S3':'#2e7d32','U7_Antenne_40,5x20,3':'#8e24aa'}
for i in (1,2,3): C[f'U6_Schraube_M2,5x55_{i}']='#222'
M={k:trimesh.load(f'stl/{k}.stl') for k in C}
def sec(ax,o,n,proj):
  for k,m in M.items():
    s=m.section(plane_origin=o,plane_normal=n)
    if s is None: continue
    from shapely.geometry import Polygon as SP
    g=None
    for poly in s.discrete:
      q=SP(proj(poly)).buffer(0); g=q if g is None else g.symmetric_difference(q)
    from shapely.plotting import plot_polygon
    plot_polygon(g,ax=ax,add_points=False,facecolor=C[k],edgecolor='k',linewidth=0.4,alpha=0.95)
fig,(a1,a2)=plt.subplots(1,2,figsize=(16,8.5))
# Draufsicht, Schnitt z=20
sec(a1,[0,0,20],[0,0,1],lambda p:p[:,:2])
# Antenne liegt unter z20? z16-36 ja; dicke 0.2 -> nachzeichnen breiter
th=np.radians(np.linspace(ANT_MID-ANT_SPAN/2,ANT_MID+ANT_SPAN/2,60)); a1.plot(ANT_R*np.cos(th),ANT_R*np.sin(th),color='#8e24aa',lw=4,solid_capstyle='butt')
# Klotz (unter Schnitt) als gestrichelter Umriss
t=np.linspace(0,2*np.pi,200); a1.plot(30*np.cos(t),30*np.sin(t),'--',color='#555',lw=1)
for ang in SCREW_ANG: r=SCREW_R; a1.annotate(f'Schraube {ang}°',(r*np.cos(np.radians(ang)),r*np.sin(np.radians(ang))),xytext=(r*1.22*np.cos(np.radians(ang)),r*1.22*np.sin(np.radians(ang))),ha='center',fontsize=9,arrowprops=dict(arrowstyle='-',lw=.6))
am=np.radians(ANT_MID); a1.annotate('Antenne\n(Mitte 210°)',(ANT_R*np.cos(am),ANT_R*np.sin(am)),xytext=(-50,-22),fontsize=11,color='#8e24aa',weight='bold',arrowprops=dict(arrowstyle='->',color='#8e24aa'))
a1.text(-3,-3,'Akku',ha='center',fontsize=11,weight='bold')
a1.annotate('USB-C (hinten)',(0,36),xytext=(0,44),ha='center',fontsize=10,arrowprops=dict(arrowstyle='->'))
a1.text(0,-47,'VORNE',ha='center',fontsize=12,weight='bold'); a1.text(0,50,'HINTEN',ha='center',fontsize=12,weight='bold')
a1.text(-48,-40,f'Klotz (gestrichelt, darunter)\nAbstand Antenne–Akku {d_bat:.1f} mm',fontsize=9)
a1.set_title('Draufsicht, waagerechter Schnitt bei z = 20 mm'); a1.set_xlim(-55,55); a1.set_ylim(-52,55); a1.set_aspect('equal'); a1.grid(alpha=.3)
# Seitenschnitt durch 210°: Ebene enthält z-Achse und Richtung 210°
u=np.array([np.cos(am),np.sin(am),0]); n=np.array([-np.sin(am),np.cos(am),0])
sec(a2,[0,0,0],n,lambda p:np.c_[p@u,p[:,2]])
a2.plot([ANT_R,ANT_R],[ANT_Z,ANT_Z+ANT_H],color='#8e24aa',lw=4)
a2.annotate(f'Antenne z {ANT_Z:.0f}–{ANT_Z+ANT_H:.1f}\nragt {ANT_Z+ANT_H-Z_TOP:.1f} mm ins Oberteil',(ANT_R,30),xytext=(2,36),fontsize=10,color='#8e24aa',weight='bold',arrowprops=dict(arrowstyle='->',color='#8e24aa'))
a2.annotate(f'Abstand zum Klotz {d_blk:.1f} mm\n(steht auf der Haltekante)',(ANT_R,ANT_Z),xytext=(5,4),fontsize=9,arrowprops=dict(arrowstyle='->'))
a2.text(0,8,'Eisenklotz Ø60×12',ha='center',color='w',fontsize=10); a2.text(-3,19,'Akku',ha='center',fontsize=10)
a2.text(0,-4,'Deckel',ha='center',fontsize=9)
a2.axhline(Z_TOP,ls=':',color='k',lw=.8); a2.text(-50,Z_TOP+.6,'Oberkante Unterteil z 31,5',fontsize=8)
a2.text(42,-4,'außen bei 210°\n(vorne links)',ha='right',fontsize=9); a2.text(-42,-4,'außen bei 30°\n(hinten rechts)',fontsize=9)
a2.set_title('Seitenansicht, senkrechter Schnitt durch 210° (Antennenmitte)'); a2.set_xlim(-45,45); a2.set_ylim(-8,44); a2.set_aspect('equal'); a2.grid(alpha=.3)
fig.text(.5,.02,f'lila Antenne · gelb Akku · grau Klotz · rot Unterteil · grün XIAO · blau Deckel · schwarz Schrauben M2,5×55   |   Abstände Antenne: Akku {d_bat:.1f} mm, Klotz {d_blk:.1f} mm, Schraube {d_scr:.1f} mm, XIAO {d_x:.1f} mm',ha='center',fontsize=10)
plt.tight_layout(rect=(0,.04,1,1)); plt.savefig('/mnt/project-files/mechanik/antenne_schnitte.png',dpi=110)

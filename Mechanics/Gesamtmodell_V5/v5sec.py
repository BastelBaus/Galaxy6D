import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, trimesh
from matplotlib.patches import Polygon as MP
sys.path.insert(0,'/home/user/galaxy6d/Mechanics/Gesamtmodell_V5'); sys.path.insert(0,'/tmp/w'); import gehaeuse_v5 as v
exec(open('/tmp/w/v5render.py').read().split('def mesh')[0].split('P = v.parts()')[1])   # COL, col
P = v.parts()
M = {}
for n,s in P.items():
    vt,tr = s.tessellate(0.08,0.3); M[n]=trimesh.Trimesh(np.array([[p.X,p.Y,p.Z] for p in vt]), np.array(tr), process=True)
def sect(ax, origin, normal, to2d, title, xl, yl):
    for n,m in M.items():
        try: s = m.section(plane_origin=origin, plane_normal=normal)
        except Exception: s=None
        if s is None: continue
        import shapely.geometry as sg, shapely.ops as so
        polys=[sg.Polygon(to2d(d)).buffer(0) for d in s.discrete if len(d)>2]
        geo=None
        for p in sorted(polys,key=lambda p:-p.area):
            geo = p if geo is None else (geo.difference(p) if geo.contains(p) else geo.union(p))
        if geo is None: continue
        for g in getattr(geo,'geoms',[geo]):
            if g.is_empty or g.geom_type!='Polygon': continue
            ax.add_patch(MP(np.array(g.exterior.coords), closed=True, fc=col(n), ec='k', lw=0.4, alpha=0.9))
            for i in g.interiors: ax.add_patch(MP(np.array(i.coords), closed=True, fc='white', ec='k', lw=0.4))
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect('equal'); ax.set_title(title, fontsize=12); ax.grid(alpha=.2)
fig, axs = plt.subplots(2, 2, figsize=(16, 16))
sect(axs[0,0], (0,0,0),(1,0,0), lambda d:d[:,[1,2]], 'Längsschnitt x=0 (links vorne = Akku, rechts hinten)', (-38,38),(0,74)); axs[0,0].set_xlabel('y [mm]')
sect(axs[0,1], (0,0,0),(0,1,0), lambda d:d[:,[0,2]], 'Querschnitt y=0 (von vorne)', (-38,38),(0,74)); axs[0,1].set_xlabel('x [mm]')
z1=(v.Z_HUB0+v.Z_PCB)/2
sect(axs[1,0], (0,0,z1),(0,0,1), lambda d:d[:,[0,1]], f'Schnitt von oben z={z1:.1f} (zwischen den Federn)', (-38,38),(-38,38))
z2=v.Z_PCB+2.6
sect(axs[1,1], (0,0,z2),(0,0,1), lambda d:d[:,[0,1]], f'Schnitt von oben z={z2:.1f} (Sensorplatine, Sensoren 350/90/190°)', (-38,38),(-38,38))
for a in v.MAG_ANG:
    x,y=v.polar(v.MAG_R,a); axs[1,1].plot(x,y,'o',mfc='none',mec='#d32f2f',ms=9); axs[1,1].annotate('Magnet (im Knopf)',(x,y),(x+1,y+2),fontsize=8,color='#d32f2f')
import matplotlib.patches as mpa
lab={'Z1':'Röhre','Z2':'Gewindeplatte','Z3':'Eisenklotz','Z4':'Einsatz','Z5':'Akku','Z6':'XIAO','Z7':'Antenne','Z8':'Kegelfeder','Z10':'Sensorplatine','Z11':'Ring oben','Z12':'Feder oben','Z13':'Stift','Z15':'Knopf','Z16':'MPU','Z18':'GY-273','Z20':'Puck'}
fig.legend(handles=[mpa.Patch(color=COL[k],label=t) for k,t in lab.items()], loc='lower center', ncol=8, fontsize=11)
plt.tight_layout(rect=(0,0.04,1,1)); fig.savefig('/mnt/project-files/mechanik/v5/V5_CAD_Schnitte.png', dpi=80)

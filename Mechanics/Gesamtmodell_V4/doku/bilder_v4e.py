import os; os.environ['G6D_VARIANT']='V4e'
import sys, math, json
sys.path.insert(0,'/home/user/galaxy6d/Mechanics/gedruckte_Federn'); sys.path.insert(0,'/home/user/galaxy6d/Mechanics/Gesamtmodell_V4')
from build123d import *
import spiralfeder as sf, oberteil as ob, unterteil as ut
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
OUT='/tmp/g6d_pdf/pages'; os.makedirs(OUT,exist_ok=True)
Z0=ut.Z_TOP; G=lambda s: Pos(0,0,Z0)*s
SCR=ut.SCREW_ANG
# Teile (global z)
U=[('Deckel',ut.lid(),'#9e9e9e'),('Eisenklotz',ut.block(),'#616161'),('Akku',ut.battery(),'#fdd835'),('Unterteil',ut.housing_lower(),'#e0e0e0'),
   ('XIAO',ut.xiao(),'#00897b'),('Antenne',ut.antenna(),'#ef6c00')]
SC=[('Schraube',s,'#424242') for s in ut.screws()]
NOTCH=lambda p,z0,h: p   # Aussparung jetzt in spiralfeder (Mechanik)
O=[('Fußring',G(NOTCH(sf.foot_ring_full(),-1,20)),'#bdbdbd'),('untere Spirale',G(NOTCH(Pos(0,0,6)*sf.spiral_disc_full(),5,5)),'#ff9800'),
   ('Ring unten',G(ob.spacer_lower()),'#cfcfcf'),('Sensorplatine',G(ob.carrier()),'#2e7d32'),('Ring oben',G(ob.spacer_upper()),'#cfcfcf'),
   ('obere Spirale',G(NOTCH(Pos(0,0,30)*sf.spiral_disc_full(),29,5)),'#ff9800'),('Stift',G(Pos(0,0,6)*sf.stem_v4c(24,bore=3.2,t=3.0)),'#555555'),
   ('Hülse',G(Pos(0,0,33)*sf.sleeve_v4c()),'#777777'),('Knopf-Gerüst',G(ob.knob_frame()),'#90caf9')]
S=[('GY-273',G(ob.gy273(a)),'#283593') for a in ob.GY273_ANG]+[('GY-521',G(ob.gy521()),'#6a1b9a')]+[('Magnet',G(m),'#c62828') for m in ob.magnets()]
PUCK='/mnt/project-files/mechanik/knauf/puck/P1_Puck_Lage.step'
PK=[('Puck',G(import_step(PUCK)),'#b39ddb')] if os.path.exists(PUCK) else []
K=[('Litzen Sensorplatine',G(ob.cable_bundle()),'#e91e63')]
ALL=U+SC+O+S+K+PK
# Kollisionen
bad=[]
for i in range(len(ALL)):
    for j in range(i+1,len(ALL)):
        try: v=(ALL[i][1]&ALL[j][1]).volume
        except Exception: v=0
        if v>0.01 and not ('Schraube' in ALL[i][0] and ALL[j][0]=='Ring oben'): bad.append((ALL[i][0],ALL[j][0],round(v,3)))
print('Kollisionen',bad); json.dump(bad,open('/tmp/g6d_pdf/koll.json','w'))
def fill(ax,shape,c,pl,proj,lw=.35):
    try: sec=section(shape,pl)
    except Exception: return
    for f in sec.faces():
        p=[proj(tuple(v)) for v in f.outer_wire().positions(np.linspace(0,1,220))]; ax.fill([q[0] for q in p],[q[1] for q in p],color=c,ec='k',lw=lw)
        for w in f.inner_wires():
            p=[proj(tuple(v)) for v in w.positions(np.linspace(0,1,120))]; ax.fill([q[0] for q in p],[q[1] for q in p],color='w',ec='k',lw=.3)
def vplane(deg):
    t=math.radians(deg); ux=(math.cos(t),math.sin(t))
    return Plane(origin=(0,0,0),x_dir=(ux[0],ux[1],0),z_dir=(-ux[1],ux[0],0)), (lambda p:(p[0]*ux[0]+p[1]*ux[1],p[2]))
def hplane(z): return Plane.XY.offset(z),(lambda p:(p[0],p[1]))
def side_labels(ax,deg,ztxt=-3):
    def name(a):
        a%=360
        return {90:'HINTEN',270:'VORNE'}.get(round(a),f'{round(a)}°')
    ax.text(-37,ztxt,'← '+name(deg+180),ha='left',fontsize=9,weight='bold'); ax.text(37,ztxt,name(deg)+' →',ha='right',fontsize=9,weight='bold')
def page(fig,fn): fig.savefig(f'{OUT}/{fn}.png',dpi=110); plt.close(fig)
def stamp(fig,title,sub=''):
    fig.suptitle(title,fontsize=14,weight='bold',x=.02,ha='left',y=.985)
    if sub: fig.text(.02,.945,sub,fontsize=9,ha='left',va='top',color='#333')
    fig.text(.98,.008,'Galaxy6D V4e – Stand 21.12.2026, Branch claude/project-thread-ocnp6b',ha='right',fontsize=7,color='#888')
A4=(11.69,8.27)
# ---- Seite: Gesamtschnitte
def sect(ax,deg,title,parts=U+SC+O+S+K+PK,scr=True):
    pl,pr=vplane(deg)
    for n,s,c in parts: fill(ax,s,c,pl,pr)
    ax.set_aspect('equal'); ax.set_xlim(-39,39); ax.set_ylim(-6,Z0+60); ax.grid(alpha=.2); ax.set_title(title,fontsize=10)
    ax.axhline(Z0,color='#888',ls=':',lw=.8); ax.text(38,Z0+.6,'Trennung Unter-/Oberteil z 31,5',ha='right',fontsize=6.5,color='#666')
    side_labels(ax,deg)
    for a in SCR:
        d=(a-deg)%360
        if min(d,360-d)<1 or abs(d-180)<1:
            x=ut.SCREW_R*(1 if min(d,360-d)<1 else -1)
            if scr: ax.text(x+(2.6 if x<0 else -2.6),12,'Schraube M2,5×55',rotation=90,fontsize=7,ha='center',va='bottom',bbox=dict(fc='w',ec='none',alpha=.8,pad=.3))
fig,(a,b)=plt.subplots(1,2,figsize=A4)
sect(a,90,'Schnitt vorne/hinten (270°/90°): USB-C, Sensor 90°')
sect(b,210,'Schnitt 30°/210°: Sensor, Magnet, Antenne 210°')
a.annotate('USB-C',(33,29),(22,22),fontsize=7,arrowprops=dict(arrowstyle='->',lw=.6))
b.annotate('Antenne',(30.3,25),(14,20),fontsize=7,arrowprops=dict(arrowstyle='->',lw=.6))
for t,z in [('Deckel',1),('Eisenklotz Ø60×12',8),('Akku',19),('XIAO',28.5),('Fußring',Z0+3),('untere Spirale',Z0+7.5),('Platine + GY-273',Z0+14),('Zwischenring',Z0+22),('obere Spirale',Z0+31.5),('Knopf + MPU',Z0+46)]:
    a.text(-38.5,z,t,fontsize=6.5,va='center',bbox=dict(fc='w',ec='none',alpha=.75,pad=.5))
stamp(fig,'1  Gesamtschnitt','Höhe 0–84,5 mm, Ø72,4. Knopf Ø50 mit 6 mm Weg. Schrauben 30/150/270° (eine vorne), USB-C hinten 90°.')
plt.tight_layout(rect=(0,0.01,1,.93)); page(fig,'p1')
# ---- Seite: Kabelweg
fig,(a,b)=plt.subplots(1,2,figsize=A4)
sect(a,125,'Schnitt 125°/305°: Litzenbündel (pink) Platine → XIAO')
pl,pr=hplane(Z0+7.5)
for n,s,c in O[:2]: fill(b,s,c,pl,pr)
x,y=ob.polar(ob.CABLE_IN_R,ob.CABLE_IN_ANG); b.add_patch(Circle((x,y),ob.CABLE_IN_D/2,fc='#e91e63',ec='k'))
b.annotate(f'Litzenbündel Ø{ob.CABLE_IN_D} bei {ob.CABLE_IN_ANG:.0f}°, R{ob.CABLE_IN_R}\n(VCC, GND, SDA, SCL1-3 = 6 Adern)',(x,y),(-36,33),fontsize=8,arrowprops=dict(arrowstyle='->',lw=.6))
b.text(0,0,'Stift',ha='center',fontsize=7,color='w')
for a_ in SCR:
    sx,sy=ob.polar(ut.SCREW_R,a_); b.add_patch(Circle((sx,sy),1.25,fc='#424242')); b.text(sx*1.08,sy*1.08,'Schr.',fontsize=6,ha='center',va='center')
b.text(0,34,'HINTEN (USB-C)',ha='center',fontsize=9,weight='bold'); b.text(0,-38.3,'VORNE',ha='center',fontsize=9,weight='bold')
b.set_aspect('equal'); b.set_xlim(-38,38); b.set_ylim(-40,38); b.grid(alpha=.2)
b.set_title('Draufsicht untere Spirale (z 37,5): Bündel am festen Rand, Arm hat Luft',fontsize=10)
stamp(fig,'2  Kabelweg Sensorplatine','Kein Kanal mehr in der Außenwand. Die Litzen gehen an der Platinenunterseite ab und senkrecht durch eine Aussparung im festen Innenrand (bis R26,2, 3,4 breit)\nvon Ring, unterer Spirale und Fußring zum XIAO. Abstand zum Federarm 2,9 mm (Arm bewegt sich dort < 1,6 mm), zum XIAO 2,1 mm. Litze mit Bogen, nicht stramm.')
plt.tight_layout(rect=(0,0.01,1,.93)); page(fig,'p2')
# ---- Seite: Sensorebene
fig,(a,b)=plt.subplots(1,2,figsize=A4,gridspec_kw={'width_ratios':[1,1.1]})
sect(a,90,'Schnitt 270°/90° (Ausschnitt)',scr=False)
a.set_ylim(Z0-2,Z0+26); a.set_xlim(-38,38)
zz=Z0+ob.Z_SPLIT+0.8
for n,s,c in O:
    if n in ('Ring oben','Stift'): fill(b,s,c,*hplane(zz))
fill(b,G(ob.carrier()),'#2e7d32',*hplane(Z0+ob.Z_CARRIER+0.8))
for n,s,c in S[:3]: fill(b,s,c,*hplane(zz))
for a_ in ob.GY273_ANG:
    x,y=ob.polar(ob.MAG_R,a_); b.add_patch(Circle((x,y),2,fc='none',ec='#c62828',ls='--',lw=1.2))
    x,y=ob.polar(ob.GY273_R,a_); b.text(x*.82,y*.82,f'GY-273\n{a_}°',ha='center',va='center',fontsize=7,color='w')
b.add_patch(Circle((0,0),8.05,fc='r',alpha=.12,ec='r',lw=1)); b.text(0,-10,'Stab frei Ø16,1',ha='center',fontsize=7,color='r')
x,y=ob.polar(ob.CABLE_IN_R,ob.CABLE_IN_ANG); b.add_patch(Circle((x,y),ob.CABLE_IN_D/2,fc='#e91e63',ec='k')); b.text(x-1,y+2.5,'Litzen',fontsize=7,ha='right')
for a_ in SCR:
    sx,sy=ob.polar(ut.SCREW_R,a_); b.add_patch(Circle((sx,sy),1.25,fc='#424242')); b.text(sx*1.1,sy*1.1,'Schraube',fontsize=6,ha='center',va='center')
b.text(0,34.5,'HINTEN (USB-C)',ha='center',fontsize=9,weight='bold'); b.text(0,-38.3,'VORNE',ha='center',fontsize=9,weight='bold')
b.text(0,12.8,'Loch Ø24',ha='center',fontsize=7)
b.set_aspect('equal'); b.set_xlim(-38,38); b.set_ylim(-40,37); b.grid(alpha=.2)
b.set_title(f'Draufsicht: Platine Ø{ob.PCB_OD:.0f}/Ø{ob.CARRIER_ID:.0f} × 1,6, Module R{ob.GY273_R} bei 90/210/330°',fontsize=10)
stamp(fig,'3  Sensorebene',f'Platine liegt in einer Stufe des unteren Rings (z {Z0+ob.Z_CARRIER:.1f}–{Z0+ob.Z_SPLIT:.1f}), außen nur Kunststoff. Module in Einzeltaschen bis R29. Magnete R{ob.MAG_R:.0f}, max. 7,2 G bei vollem Weg.')
plt.tight_layout(rect=(0,0.01,1,.93)); page(fig,'p3')
# ---- Seite: Knopf
fig,ax=plt.subplots(figsize=A4)
kn=G(ob.knob_frame())
fill(ax,kn,'#90caf9',*hplane(Z0+ob.Z_KNOB+ob.KNOB_H-1.0))
g=S[3][1]; bb=g.bounding_box(); fill(ax,g,'#6a1b9a',*hplane((bb.min.Z+bb.max.Z)/2))
for a_ in ob.GY273_ANG:
    x,y=ob.polar(ob.MAG_R,a_); ax.add_patch(Circle((x,y),2,fc='#c62828',ec='k'))
for a_ in ob.GY273_ANG:
    c=[ob.local(u,v,a_,0).position for u,v in ((-9.25,-6.75),(9.25,-6.75),(9.25,6.75),(-9.25,6.75))]
    ax.add_patch(Polygon([(p.X,p.Y) for p in c],closed=True,fill=False,ec='#283593',ls='--',lw=1.3))
    x,y=ob.polar(ob.MAG_R,a_); ax.annotate(f'Magnet Ø4×1,5, R{ob.MAG_R:.0f}, {a_}°',(x,y),((x*1.5,y*1.5) if a_!=90 else (14,30)),fontsize=7.5,ha='center',arrowprops=dict(arrowstyle='->',lw=.6))
for a_ in ob.INSERT_ANG:
    x,y=ob.polar(ob.INSERT_R,a_); ax.text(x*1.35,y*1.35,'M2,5-Mutter\n(Knauf)',ha='center',va='center',fontsize=7,color='#444')
ax.add_patch(Circle((0,0),36.2,fill=False,ec='#999',ls=':'))
ax.text(0,0,'MPU GY-521\n21,2×16,4\nin Tasche von oben,\nLitzen durch Stift Ø3,2',ha='center',va='center',fontsize=8,color='w')
ax.text(0,34.5,'HINTEN (USB-C)',ha='center',fontsize=10,weight='bold'); ax.text(0,-35,'VORNE',ha='center',fontsize=10,weight='bold')
ax.set_aspect('equal'); ax.set_xlim(-40,40); ax.set_ylim(-38,38); ax.grid(alpha=.2)
ax.set_title('Draufsicht Knopf-Gerüst Ø50 (1 mm unter Oberkante), Magnete rot, Sensoren unten gestrichelt, Gehäuse Ø72,4 punktiert',fontsize=10)
stamp(fig,'4  Knopf mit MPU und Magneten',f'Knopf-Gerüst Ø50×12 ab z {Z0+ob.Z_KNOB:.1f}. Magnete von oben eingeklebt (z {Z0+ob.MAG_ZC:.1f}), darauf der eigentliche Knauf mit 3× M2,5.')
plt.tight_layout(rect=(0,0.01,1,.93)); page(fig,'p4')
# ---- Seite: Explosion
fig,ax=plt.subplots(figsize=(8.27,11.69))
layers=[('Deckel',[U[0]]),('Eisenklotz Ø60×12',[U[1]]),('Akku',[U[2]]),('Unterteil + XIAO + Antenne',[U[3],U[4],U[5]]),
 ('Fußring',[O[0]]),('untere Spirale',[O[1]]),('Zwischenring unten',[O[2]]),('Sensorplatine + 3× GY-273',[O[3]]+S[:3]),('Zwischenring oben',[O[4]]),
 ('obere Spirale',[O[5]]),('Stift + Hülse',[O[6],O[7]]),('Knopf-Gerüst + MPU + Magnete',[O[8],S[3]]+S[4:])]+([('Puck (Knauf)',PK)] if PK else [])
pl,pr=vplane(90); top=-1e9; gap=5
for name,ps in layers:
    zmin=min(p[1].bounding_box().min.Z for p in ps); zmax=max(p[1].bounding_box().max.Z for p in ps)
    off=max(0,top+gap-zmin)
    for n,s,c in ps: fill(ax,s,c,pl,lambda p,o=off: (pr(p)[0],pr(p)[1]+o))
    ax.text(40,(zmin+zmax)/2+off,f'{name}\nz {zmin:.1f}–{zmax:.1f}',fontsize=7.5,va='center')
    top=zmax+off
ax.set_aspect('equal'); ax.set_xlim(-38,80); ax.set_ylim(-4,top+3); ax.axis('off')
ax.text(-37,-3,'← VORNE',fontsize=9,weight='bold'); ax.text(37,-3,'HINTEN →',ha='right',fontsize=9,weight='bold')
stamp(fig,'5  Stapel (Explosion)','Schnitt vorne/hinten, Ebenen mit je 5 mm Abstand auseinandergezogen. z = Höhe im montierten Zustand ab Unterkante Deckel.')
plt.tight_layout(rect=(0,0.01,1,.94)); page(fig,'p5')
# ---- Seite: Ebenen-Draufsichten
fig,axs=plt.subplots(3,5,figsize=(11.69,9.5))
for _a in axs.flat: _a.axis('off')
for ax_,(name,ps) in zip(axs.flat,layers):
    ax_.axis('on')
    zmin=min(p[1].bounding_box().min.Z for p in ps); zmax=max(p[1].bounding_box().max.Z for p in ps)
    for n,s,c in ps:
        bb=s.bounding_box(); z=(bb.min.Z+bb.max.Z)/2 if n not in ('Unterteil','XIAO','Antenne') else ut.Z_XIAO+1.5
        if n=='Fußring': z=bb.min.Z+1.5
        fill(ax_,s,c,*hplane(z),lw=.25)
    ax_.set_aspect('equal'); ax_.set_xlim(-37,37); ax_.set_ylim(-37,37); ax_.set_xticks([]); ax_.set_yticks([])
    ax_.set_title(f'{name}\nz {zmin:.1f}–{zmax:.1f}',fontsize=7.5); ax_.text(0,-35,'vorne',ha='center',fontsize=6); ax_.text(0,32,'hinten',ha='center',fontsize=6)
stamp(fig,'6  Alle Ebenen von oben','Jeweils Schnitt in Ebenenmitte, Blick von oben, hinten (USB-C) oben im Bild.')
plt.tight_layout(rect=(0,0.01,1,.93)); page(fig,'p6')
print('ok')

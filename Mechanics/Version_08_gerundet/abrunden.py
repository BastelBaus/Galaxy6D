# Abrunden der Version_08-Teile per Rotations-Hüllkörper (robuster als Kanten-Fillets
# an den FreeCAD-BREPs). Profil in (r,z), um Z rotiert, dann geschnitten.
from build123d import *
import sys, zipfile, tempfile, os
FCSTD = sys.argv[1] if len(sys.argv) > 1 else '../Version_08.FCStd'
out = (sys.argv[2] if len(sys.argv) > 2 else '.') + '/'
src = tempfile.mkdtemp() + '/'
zipfile.ZipFile(FCSTD).extractall(src)   # BREPs: Top=PartShape, Mount_Front=PartShape30, Mount_Back=PartShape79

def revolve_profile(pts_and_arcs):
    """pts_and_arcs: list of ('l',(r,z)) or ('a',(r,z),(r,z)) [arc via mid,end] starting at first point"""
    with BuildSketch(Plane.XZ) as sk:
        with BuildLine():
            p0=pts_and_arcs[0][1]; cur=p0
            for it in pts_and_arcs[1:]:
                if it[0]=='l': Line(cur,it[1]); cur=it[1]
                else: ThreePointArc(cur,it[1],it[2]); cur=it[2]
            Line(cur,p0)
        make_face()
    return revolve(sk.sketch, Axis.Z, 360)

import math
def corner(cx,cz,R,a0,a1):
    am=(a0+a1)/2
    return ('a',(cx+R*math.cos(math.radians(am)),cz+R*math.sin(math.radians(am))),(cx+R*math.cos(math.radians(a1)),cz+R*math.sin(math.radians(a1))))

# Hülle Gehäuse: Boden z=-2 außen R2 (schon per Fillet ok, hier mit drin), oben außen R3
Rb, Rt = 2.0, 3.0
env = revolve_profile([
    ('l',(0,-2)), ('l',(33-Rb,-2)), corner(33-Rb,-2+Rb,Rb,-90,0),
    ('l',(33,34.2-Rt)), corner(33-Rt,34.2-Rt,Rt,0,90), ('l',(0,34.2))])
# Innenkante Öffnung r=27.5, z=34.2: R1 abtragen
Ri=1.0
with BuildSketch(Plane.XZ) as cs:
    with Locations((27.5+Ri/2,34.2-Ri/2)): Rectangle(Ri,Ri)
    with Locations((27.5+Ri,34.2-Ri)): Circle(Ri,mode=Mode.SUBTRACT)
cut_in = revolve(cs.sketch, Axis.Z, 360)

for n,f in [('Mount_Front','PartShape30.brp'),('Mount_Back','PartShape79.brp')]:
    s=import_brep(src+f); v0=s.volume
    r=(s & env) - cut_in
    r=r.solids()[0] if len(r.solids())==1 else r
    print(n, round(v0),'->',round(r.volume), r.is_valid, len(r.solids()))
    export_stl(r,out+n+'_rund.stl',tolerance=0.02,angular_tolerance=0.1); export_step(r,out+n+'_rund.step')

# Knopf-Träger "Top": Boden außen R1.2, Rand oben außen+innen halbrund
s=import_brep(src+'PartShape.brp'); v0=s.volume
Rk=1.1
envt = revolve_profile([('l',(0,58.8)),('l',(25-Rk,58.8)),corner(25-Rk,58.8+Rk,Rk,-90,0),
        ('l',(25,67.7)),corner(24.7,67.7,0.3,0,90),('l',(0,68))])
with BuildSketch(Plane.XZ) as cs:
    with Locations((24.4+0.15,68-0.15)): Rectangle(0.3,0.3)
    with Locations((24.4+0.3,68-0.3)): Circle(0.3,mode=Mode.SUBTRACT)
cut_t=revolve(cs.sketch,Axis.Z,360)
r=(s & envt) - cut_t
print('Top', round(v0),'->',round(r.volume), r.is_valid, len(r.solids()))
export_stl(r,out+'Top_rund.stl',tolerance=0.02,angular_tolerance=0.1); export_step(r,out+'Top_rund.step')

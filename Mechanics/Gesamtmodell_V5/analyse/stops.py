import sys, json, math, numpy as np, trimesh, pickle
sys.path.insert(0,'/home/user/galaxy6d/Mechanics/Gesamtmodell_V5'); import gehaeuse_v5 as v
from build123d import Pos
P = v.parts()
sp = P['Z12_Spirale_oben']; sl = P['Z8_Kegelfeder_unten']
# feste Ränder der Federn, bewegte Naben
fixed_extra = {'Z12_Rand_oben': sp & v.ring(v.R_RIM - 0.3, v.R_PART, 20, v.Z_SPR1 - 1),
               'Z8_Rand_unten': sl & v.ring(v.R_RIM - 0.3, v.R_PART, 20, v.Z_BTOP - 1)}
mov_extra = {'Z12_Nabe_oben': sp & v.cyl(v.R_HUB, 20, v.Z_UHUB0 - 1),
             'Z8_Nabe_unten': sl & v.cyl(v.HUB_COLLAR_R + 0.01, 20, v.Z_HUB0 - 0.5)}
MOV = {n: P[n] for n in ('Z13_Stift', 'Z15_Knopf', 'Z20_Puck')} | mov_extra
FIX = {n: P[n] for n in ('Z1_Roehre', 'Z4_Einsatz', 'Z5_Akku', 'Z6_XIAO', 'Z7_Antenne', 'Z10_Sensorplatine', 'Z11_Ring_oben',
                         'Z18_GY273_1', 'Z18_GY273_2', 'Z18_GY273_3', 'Z3_Eisenklotz')} | fixed_extra
def tm(s):
    vt, tr = s.tessellate(0.03, 0.2); return trimesh.Trimesh(np.array([[p.X, p.Y, p.Z] for p in vt]), np.array(tr))
M = {n: tm(s) for n, s in MOV.items()}; F = {n: tm(s) for n, s in FIX.items()}
pickle.dump((M, F), open('/tmp/w/stops_mesh.pkl', 'wb'))
print('Meshes ok', {n: len(m.faces) for n, m in (M | F).items()})

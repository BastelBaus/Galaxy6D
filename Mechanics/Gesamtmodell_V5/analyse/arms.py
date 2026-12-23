import sys, math, pickle, json, numpy as np, trimesh
sys.path.insert(0,'/home/user/galaxy6d/Mechanics/Gesamtmodell_V5'); import gehaeuse_v5 as v
sys.path.insert(0,'/tmp/w'); 
M, F = pickle.load(open('/tmp/w/stops_mesh.pkl', 'rb'))
ZC = (v.Z_SPR0 + v.Z_SPR1) / 2
obs = trimesh.util.concatenate([m for n, m in F.items() if not n.startswith(('Z12', 'Z8', 'Z1_'))])
rr = np.linspace(7, 24.5, 36); ph = np.radians(np.arange(0, 360, 5))
R_, P_ = np.meshgrid(rr, ph); X, Y = R_ * np.cos(P_), R_ * np.sin(P_)
prof = (lambda r: (lambda xi: 3 * xi**2 - 2 * xi**3)(np.clip((v.R_RIM - r) / (v.R_RIM - v.R_HUB), 0, 1)))(R_)
def below(zs):  # höchste Hindernisoberkante unter zs je Punkt, Strahl nach unten
    o = np.c_[X.ravel(), Y.ravel(), np.full(X.size, zs)]; d = np.tile([0, 0, -1.0], (X.size, 1))
    loc, ir, _ = obs.ray.intersects_location(o, d, multiple_hits=False)
    z = np.full(X.size, -1e9); z[ir] = loc[:, 2]; return z.reshape(X.shape)
def above(zs):
    o = np.c_[X.ravel(), Y.ravel(), np.full(X.size, zs)]; d = np.tile([0, 0, 1.0], (X.size, 1))
    loc, ir, _ = obs.ray.intersects_location(o, d, multiple_hits=False)
    z = np.full(X.size, 1e9); z[ir] = loc[:, 2]; return z.reshape(X.shape)
up_bot = v.Z_SPR1 + v.UP_D * prof                    # Unterseite obere Feder in Ruhe
lo_top = v.Z_SPR0 + v.CONE_D * prof + v.SPR_T        # Oberseite untere Feder in Ruhe
OB_up = below(v.Z_SPR1 - 0.01); OB_lo = above(v.Z_SPR0 + v.SPR_T + 0.01)
def hubdz(zh, tz, rx, ry):   # Hub der Nabenkante je Winkel bei Starrkörperbewegung um ZC
    px, py = v.R_HUB * np.cos(P_), v.R_HUB * np.sin(P_); pz = zh - ZC
    a, b = math.radians(rx), math.radians(ry)
    # kleine Winkel: dz = y*rx - x*ry
    return tz + py * math.sin(a) - px * math.sin(b)
def clear(tz=0, rx=0, ry=0):
    du = prof * hubdz(v.Z_UHUB0, tz, rx, ry); dl = prof * hubdz(v.Z_HUB0, tz, rx, ry)
    cu = (up_bot + du) - OB_up; cl = OB_lo - (lo_top + dl)
    iu, il = np.unravel_index(cu.argmin(), cu.shape), np.unravel_index(cl.argmin(), cl.shape)
    return round(float(cu.min()), 2), (round(float(R_[iu]), 1), round(math.degrees(P_[iu]))), round(float(cl.min()), 2)
for name, pose in [('kippen -16.7 rx', dict(rx=-16.7)), ('kippen 16.7 rx', dict(rx=16.7)), ('kippen 16.7 ry', dict(ry=16.7)), ('kippen -16.7 ry', dict(ry=-16.7)), ('drücken 6', dict(tz=-6))]:
    print(name, 'obere Feder Luft min', *clear(**pose)[:2], '| untere Feder Luft (oben) min', clear(**pose)[2])
du = prof * hubdz(v.Z_HUB0, 0, -16.7, 0); cl = OB_lo - (lo_top + du); i = np.unravel_index(cl.argmin(), cl.shape)
x, y = float(X[i]), float(Y[i]); print('min bei r', round(float(R_[i]), 1), 'phi', round(math.degrees(P_[i])), 'x,y', round(x, 1), round(y, 1), 'Hindernis z', round(float(OB_lo[i]), 2))
for n, m in F.items():
    if n.startswith(('Z12', 'Z8', 'Z1_')): continue
    loc, ir, _ = m.ray.intersects_location([[x, y, v.Z_SPR0 + v.SPR_T + 0.01]], [[0, 0, 1.0]], multiple_hits=False)
    if len(loc): print(n, round(float(loc[0][2]), 2))

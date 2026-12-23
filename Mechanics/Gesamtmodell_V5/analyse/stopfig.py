import sys, math, pickle, json, numpy as np, trimesh, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP
import shapely.geometry as sg
sys.path.insert(0,'/home/user/galaxy6d/Mechanics/Gesamtmodell_V5'); import gehaeuse_v5 as v
exec(open('/tmp/w/stops2.py').read().split("print('Ruhe'")[0].split('M, F = pickle')[0])
M, F = pickle.load(open('/tmp/w/stops_mesh.pkl', 'rb'))
ZC = (v.Z_SPR0 + v.Z_SPR1) / 2
def T(tx=0, ty=0, tz=0, rx=0, ry=0, rz=0):
    R = trimesh.transformations.euler_matrix(math.radians(rx), math.radians(ry), math.radians(rz), 'sxyz')
    A = trimesh.transformations.translation_matrix([0, 0, ZC]) @ R @ trimesh.transformations.translation_matrix([0, 0, -ZC])
    return trimesh.transformations.translation_matrix([tx, ty, tz]) @ A
COL = {'Z1':'#b0bec5','Z3':'#424242','Z4':'#ffcc80','Z5':'#66bb6a','Z6':'#42a5f5','Z7':'#ab47bc','Z8':'#ef5350','Z10':'#8d6e63',
       'Z11':'#ffb74d','Z12':'#e57373','Z13':'#5c6bc0','Z15':'#fff176','Z18':'#2e7d32','Z20':'#bdbdbd'}
def draw(ax, meshes, plane, title, mark=None, lim=None):
    o, n, u = plane   # Ursprung, Normale, Achse für horizontale Bildkoordinate
    u = np.array(u, float); w = np.array([0, 0, 1.0])
    for name, m in meshes:
        s = m.section(plane_origin=o, plane_normal=n)
        if s is None: continue
        polys = [sg.Polygon(np.c_[(d - o) @ u, d[:, 2]]).buffer(0) for d in s.discrete if len(d) > 2]
        geo = None
        for p in sorted(polys, key=lambda p: -p.area):
            geo = p if geo is None else (geo.difference(p) if geo.contains(p) else geo.union(p))
        if geo is None: continue
        for g in getattr(geo, 'geoms', [geo]):
            if g.geom_type != 'Polygon' or g.is_empty: continue
            ax.add_patch(MP(np.array(g.exterior.coords), closed=True, fc=COL.get(name.split('_')[0], '#999'), ec='k', lw=.4))
            for i in g.interiors: ax.add_patch(MP(np.array(i.coords), closed=True, fc='white', ec='k', lw=.4))
    if mark is not None:
        p = np.array(mark); x = (p - o) @ u
        ax.plot(x, p[2], 'o', ms=22, mfc='none', mec='red', mew=2.5)
    ax.set_title(title, fontsize=11); ax.set_aspect('equal'); ax.grid(alpha=.2)
    ax.set_xlim(*(lim or (-36, 36))); ax.set_ylim(0, 72)
def scene(pose):
    Tm = T(**pose); return [(n, m.copy().apply_transform(Tm)) for n, m in M.items()] + list(F.items())
J = json.load(open('/mnt/project-files/mechanik/v5b/anschlaege.json'))
pt = lambda k, d='main': J[d][k][1]['point']
g = lambda k, d='main': J[d][k][0]
hp = lambda k, d='main': J[d][k][1]['pairs'][0]
NM = {'Z13_Stift':'Stift','Z15_Knopf':'Knopf','Z10_Sensorplatine':'Platine','Z3_Eisenklotz':'Eisenklotz','Z1_Roehre':'Röhrenkragen','Z12_Rand_oben':'Federrand oben','Z8_Nabe_unten':'untere Nabe'}
pn = lambda k, d='main': ' an '.join(NM.get(x, x) for x in hp(k, d))
f1 = lambda x: f'{x:.1f}'.replace('.', ',')
cases = [
 (f'Schieben {f1(g("schieben 0.0°"))} mm (alle Richtungen): {pn("schieben 0.0°")}', dict(tx=g('schieben 0.0°')), ((0,0,0),(0,1,0),(1,0,0)), pt('schieben 0.0°')),
 (f'Drücken {f1(g("drücken"))} mm: {pn("drücken")}', dict(tz=-g('drücken')), ((0,0,0),(0,1,0),(1,0,0)), pt('drücken')),
 (f'Kippen {f1(g("kippen Achse 0°"))}° (alle Richtungen): {pn("kippen Achse 0°")}', dict(rx=g('kippen Achse 0°')), ((0,0,0),(1,0,0),(0,1,0)), pt('kippen Achse 0°')),
 (f'Drücken 6 + Kippen {f1(g("z-6 rx+","comb"))}°: {pn("z-6 rx+","comb")}', dict(tz=-6, rx=g('z-6 rx+','comb')), ((0,0,0),(1,0,0),(0,1,0)), J['comb']['z-6 rx+'][1]['point']),
 (f'Schieben 6 + Kippen {f1(g("x6 ry+","comb"))}° (ry): {pn("x6 ry+","comb")}', dict(tx=6, ry=g('x6 ry+','comb')), ((0,0,0),(0,1,0),(1,0,0)), J['comb']['x6 ry+'][1]['point']),
]
fig, axs = plt.subplots(2, 3, figsize=(21, 14))
for ax, (t, pose, pl, mk) in zip(axs.ravel(), cases): draw(ax, scene(pose), pl, t, mk)
# Diagramm: Kippgrenze abhängig von Verschiebung und Drücken
ax = axs[1, 2]
xs = [0, 2, 4, 6, 7]
for key, lab, c in (('rx+', 'Kippen quer zur Verschiebung (rx)', '#1565c0'), ('ry+', 'Kippen in Richtung Verschiebung (ry+)', '#c62828'), ('ry-', 'Kippen gegen Verschiebung (ry−)', '#2e7d32')):
    ax.plot(xs, [J['comb'][f'x{s} {key}'][0] for s in xs], 'o-', color=c, label=lab)
zs = [-6, -4, -2, 0, 2, 4]; tz = {0: J['main']['kippen Achse 0°'][0]} | {z: J['comb'][f'z{z:+d} rx+'][0] for z in zs if z}
ax.plot([abs(z) if z < 0 else None for z in zs], [tz[z] if z < 0 else None for z in zs], 's--', color='#6a1b9a', label='Kippen bei Drücken (x = Druckweg)')
ax.axhline(9, color='k', lw=.8, ls=':'); ax.text(0.1, 9.3, 'Soll 9°', fontsize=9)
ax.set_xlabel('Verschiebung bzw. Druckweg [mm]'); ax.set_ylabel('max. Kippwinkel bis Anschlag [°]'); ax.set_ylim(0, 20); ax.grid(alpha=.3); ax.legend(fontsize=9)
ax.set_title('Kippgrenze abhängig von Verschiebung und Drücken', fontsize=11)
fig.suptitle('V5b (Knopf unten ab R12 angeschrägt) Anschläge aus dem CAD (Starrkörper Stift+Knopf+Puck+Naben gegen feste Teile), roter Kreis = erste Berührung', fontsize=14)
plt.tight_layout(rect=(0, 0, 1, .96)); fig.savefig('/mnt/project-files/mechanik/v5b/V5b_Anschlaege.png', dpi=75)

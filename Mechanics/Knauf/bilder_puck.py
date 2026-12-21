"""python bilder_puck.py <ordner puck.py> <stl gedruckte_Federn> <U4_Unterteil.stl> <stift S29 stl> <ausgabe.png>"""
import math, sys
import numpy as np, trimesh, pyvista as pv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
pd, fd, u4, s29, out = sys.argv[1:6]
C = dict(p='#2b4a6f', f='#8fc4f0', s='#d4af37', i='#b5651d', g='#c9c9c9', st='#555555', h='#8a8a8a')


def L(f, dz=0):
    m = trimesh.load(f); m.apply_translation((0, 0, dz)); return m


def up(m, dz): m = m.copy(); m.apply_translation((0, 0, dz)); return m
def tube(ro, ri, z0, z1, x=0, y=0): m = trimesh.creation.annulus(ri, ro, z1 - z0, sections=60); m.apply_translation((x, y, (z0 + z1) / 2)); return m
def cyl(r, z0, z1, x=0, y=0): m = trimesh.creation.cylinder(r, z1 - z0, sections=60); m.apply_translation((x, y, (z0 + z1) / 2)); return m


P, F, flat = L(f'{pd}/P1_Puck_Lage.stl'), L(f'{pd}/O4_Vorschlag_Loecher.stl'), L(f'{pd}/P1_Puck.stl')
S32 = f'{fd}/S32_Spirale_360_W1,7_T3_D72.stl'
spr, pin, hue = L(S32, 30), L(s29, 6), tube(5.75, 4.3, 33, 39)
base = [(L(f'{fd}/S31_Fussring_D72.stl'), '#9a9a9a'), (L(S32, 6), C['g']), (L(f'{fd}/S33_Zwischenring_H24_T3_D72.stl', 9), '#9a9a9a'), (spr, C['g']), (L(u4, -31.5), '#7d7d7d')]
pos = [(21 * math.cos(math.radians(a)), 21 * math.sin(math.radians(a))) for a in (30, 150, 270)]
screws = [trimesh.util.concatenate([cyl(2.25, 40.5, 43, x, y), cyl(1.25, 43, 55, x, y)]) for x, y in pos]
inserts = [tube(1.8, 1.25, 51, 56, x, y) for x, y in pos]


def render(items, cam, focus, zoom, size):
    p = pv.Plotter(off_screen=True, window_size=size); p.set_background('white')
    for m, c in items:
        p.add_mesh(pv.wrap(m).compute_normals(feature_angle=25, split_vertices=True), color=c, smooth_shading=True, specular=.25, specular_power=15, ambient=.2)
    p.camera_position = [cam, focus, (0, 0, 1)]; p.camera.zoom(zoom); p.enable_anti_aliasing('ssaa'); im = p.screenshot(return_img=True); p.close(); return im


fig = plt.figure(figsize=(15, 13)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.0], wspace=.04, hspace=.1, left=.01, right=.99, top=.93, bottom=.02)
fig.suptitle('Puck Ø61 × 16, einteilig, von unten verschraubt', fontsize=18, fontweight='bold')
ax = fig.add_subplot(gs[0, 0]); ax.axis('off'); ax.set_title('Auf dem Sockel', fontsize=13)
ax.imshow(render(base + [(pin, C['st']), (hue, C['h']), (F, C['f']), (P, C['p'])], (70, -190, 130), (0, 0, 12), 1.0, (800, 880)))
ax = fig.add_subplot(gs[0, 1]); ax.axis('off'); ax.set_title('1. Puck und Gerüst verschrauben (von unten gesehen)', fontsize=13)
ax.imshow(render([(up(P, 26), C['p']), (F, C['f'])] + [(up(s, -20), C['s']) for s in screws] + [(up(i, 26), C['i']) for i in inserts], (60, -190, -75), (0, 0, 52), 1.15, (800, 880)))
ax = fig.add_subplot(gs[0, 2]); ax.axis('off'); ax.set_title('2. Zusammen auf den Stift stecken', fontsize=13)
ax.imshow(render([(spr, C['g']), (pin, C['st']), (hue, C['h']), (up(F, 22), C['f']), (up(P, 22), C['p'])], (60, -190, 105), (0, 0, 48), 1.15, (800, 880)))
ax = fig.add_subplot(gs[1, :]); ax.set_aspect('equal'); ax.axis('off'); ax.set_title('Schnitt durch eine Schraube, Maße in mm', fontsize=13, y=.97)
t = math.radians(30); u = np.array([math.cos(t), math.sin(t), 0]); n = np.array([-math.sin(t), math.cos(t), 0])
T = np.eye(4); T[0, :3] = u; T[1, :3] = (0, 0, 1); T[2, :3] = -n
for m, c in [(spr, C['g']), (pin, C['st']), (hue, C['h']), (F, C['f']), (P, C['p']), (inserts[0], C['i']), (cyl(1.25, 43, 55, *pos[0]), C['s']), (cyl(2.25, 40.5, 43, *pos[0]), C['s'])]:
    s = m.section(plane_origin=(0, 0, 0), plane_normal=n)
    if s is None: continue
    for q in s.to_2D(to_2D=T)[0].polygons_full:
        ax.fill(*q.exterior.xy, fc=c, ec='k', lw=.6)
        for h in q.interiors: ax.fill(*h.xy, fc='w', ec='k', lw=.6)
ax.add_patch(plt.Rectangle((-1.6, 27), 3.2, 18, fc='w', ec='k', lw=.6))    # Kabelbohrung Ø3,2 (fehlt im STL S29)
ax.add_patch(plt.Rectangle((-10.6, 47.3), 21.2, 1.6, fc='#6a1b9a', ec='k', lw=.6)); ax.add_patch(plt.Rectangle((-24, 43.25), 4, 1.5, fc='#c62828', ec='k', lw=.6))
a = dict(arrowstyle='<->', lw=1)
def dim(p0, p1, txt, tx, **k): ax.annotate('', p0, p1, arrowprops=a); ax.text(*tx, txt, fontsize=11, **k)
dim((-30.5, 61), (30.5, 61), 'Ø 61', (0, 61.5), ha='center'); dim((-34, 41.8), (-34, 58), '16', (-34.7, 49.9), ha='right', va='center')
dim((-28, 33), (-28, 39), '6 Weg', (-28.7, 36), ha='right', va='center')
def lab(txt, xy, tx, **k): ax.annotate(txt, xy, tx, fontsize=11, va='center', arrowprops=dict(arrowstyle='-', lw=.8), **k)
lab('Einschmelzmutter M2,5 im Puck, 4 mm Gewinde', (22.6, 54), (37, 56)); lab('M2,5×12 Messing', (21.5, 47), (37, 49)); lab('Kopf 1,5 mm versenkt', (22.5, 41), (37, 42)); lab('obere Spirale (Anschlag)', (30, 31.5), (39, 34))
lab('MPU', (-8, 48.1), (-46, 57), ha='right'); lab('Magnet', (-22, 44), (-46, 45), ha='right'); lab('Stift, Kabel innen', (0, 36), (-46, 32), ha='right')
ax.set_xlim(-66, 80); ax.set_ylim(27, 64)
plt.savefig(out, dpi=100)

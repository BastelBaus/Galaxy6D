"""python bilder_puck.py <ordner puck.py> <ordner roehre-STL> <Gerüst.stl> <ausgabe.png>   (Röhre: Gesamtmodell_V4/gehaeuse_zylinder.py)"""
import sys
import numpy as np, trimesh, pyvista as pv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
pd, rd, fr, out = sys.argv[1:5]
C = dict(p='#2b4a6f', f='#8fc4f0', s='#d4af37', i='#b5651d', g='#ff9800', st='#555555', h='#8a8a8a', t='#c9c9c9')


def L(f, dz=0):
    m = trimesh.load(f); m.apply_translation((0, 0, dz)); return m


def up(m, dz): m = m.copy(); m.apply_translation((0, 0, dz)); return m
def cyl(r, z0, z1, x=0, y=0): m = trimesh.creation.cylinder(r, z1 - z0, sections=60); m.apply_translation((x, y, (z0 + z1) / 2)); return m
def rad(r, y0, y1, z): m = trimesh.creation.cylinder(r, y1 - y0, sections=40); m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0))); m.apply_translation((0, (y0 + y1) / 2, z)); return m


P, F = L(f'{pd}/P1_Puck_Lage.stl'), L(fr)
spr0 = trimesh.load(f'{rd}/Z12_Spirale_oben.stl'); DZ = spr0.bounds[1, 2] - 33.0            # Röhre global -> Stapelkoordinaten
spr, pin, hue, tube, lid = (L(f'{rd}/{n}.stl', -DZ) for n in ('Z12_Spirale_oben', 'Z13_Stift', 'Z14_Huelse', 'Z1_Roehre', 'Z2_Deckel_Gewinde'))
head, shaft = cyl(2.75, 40.5, 43.5, 0, -12), cyl(1.5, 43.5, 55.5, 0, -12)
ins = trimesh.creation.annulus(1.5, 2.0, 5, sections=60); ins.apply_translation((0, -12, 53.5))
grub = rad(1.0, 3.6, 7.6, 41)


def render(items, cam, focus, zoom, size=(800, 880)):
    p = pv.Plotter(off_screen=True, window_size=size); p.set_background('white')
    for m, c in items:
        p.add_mesh(pv.wrap(m).compute_normals(feature_angle=25, split_vertices=True), color=c, smooth_shading=True, specular=.25, specular_power=15, ambient=.2)
    p.camera_position = [cam, focus, (0, 0, 1)]; p.camera.zoom(zoom); p.enable_anti_aliasing('ssaa'); im = p.screenshot(return_img=True); p.close(); return im


fig = plt.figure(figsize=(15, 13)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.0], wspace=.04, hspace=.06, left=.01, right=.99, top=.93, bottom=.02)
fig.suptitle('Puck Ø61 × 15, eine Schraube von unten, Passung mit Nase', fontsize=18, fontweight='bold')
for k, (t, im) in enumerate([
    ('Auf der Röhre', render([(tube, C['t']), (lid, C['h']), (spr, C['g']), (pin, C['st']), (hue, C['h']), (F, C['f']), (P, C['p'])], (70, -190, 130), (0, 0, 14), 1.0)),
    ('Puck innen: Nase, Quetschrippen, Mutter', render([(P, C['p']), (ins, C['i'])], (25, 110, -90), (0, 0, 49), 1.25)),
    ('Gerüst: Nut vorne, ein Schraubenloch', render([(up(F, 6), C['f']), (up(head, -14), C['s']), (up(shaft, -14), C['s'])], (45, -190, -70), (0, 0, 44), 1.7))]):
    ax = fig.add_subplot(gs[0, k]); ax.axis('off'); ax.set_title(t, fontsize=13); ax.imshow(im)
ax = fig.add_subplot(gs[1, :]); ax.set_aspect('equal'); ax.axis('off'); ax.set_title('Schnitt vorne/hinten durch Schraube, Nase und Madenschraube, Maße in mm', fontsize=13, y=.97)
T = np.array([[0, 1., 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
for m, c in [(tube, C['t']), (spr, C['g']), (pin, C['st']), (hue, C['h']), (F, C['f']), (P, C['p']), (ins, C['i']), (shaft, C['s']), (head, C['s']), (grub, C['s'])]:
    s = m.section(plane_origin=(0.013, 0, 0), plane_normal=(1, 0, 0))
    if s is None: continue
    for q in s.to_2D(to_2D=T)[0].polygons_full:
        ax.fill(*q.exterior.xy, fc=c, ec='k', lw=.6)
        for h in q.interiors: ax.fill(*h.xy, fc='w', ec='k', lw=.6)
ax.add_patch(plt.Rectangle((-8.2, 47.3), 16.4, 1.6, fc='#6a1b9a', ec='k', lw=.6)); ax.add_patch(plt.Rectangle((20, 43.25), 4, 1.5, fc='#c62828', ec='k', lw=.6))
a = dict(arrowstyle='<->', lw=1)
def dim(p0, p1, txt, tx, **k): ax.annotate('', p0, p1, arrowprops=a); ax.text(*tx, txt, fontsize=11, **k)
dim((-30.5, 60.5), (30.5, 60.5), 'Ø 61', (0, 61), ha='center'); dim((36, 42.8), (36, 58), '15', (36.7, 50.4), ha='left', va='center')
def lab(txt, xy, tx, **k): ax.annotate(txt, xy, tx, fontsize=11, va='center', arrowprops=dict(arrowstyle='-', lw=.8), **k)
l = dict(ha='right')
lab('Einschmelzmutter M3 im Puck', (-13.7, 54.5), (-40, 57), **l); lab('Nase in der Nut (gegen Verdrehen)', (-24, 48), (-40, 52), **l); lab('M3×12 Messing, Kopf 1,5 mm versenkt', (-13.5, 42), (-40, 45), **l); lab('Röhren-Kragen', (-31, 34.2), (-40, 38), **l)
lab('MPU', (6, 48.1), (44, 57)); lab('Magnet', (23, 44), (44, 46.5)); lab('Madenschraube M2×4, Inbus von hinten', (6.5, 41), (44, 41)); lab('Stift, Kabel innen', (0, 35.5), (44, 36))
ax.text(-32, 27.3, 'VORNE', fontsize=10, ha='center'); ax.text(32, 27.3, 'HINTEN', fontsize=10, ha='center')
ax.set_xlim(-85, 88); ax.set_ylim(26.5, 63.5)
plt.savefig(out, dpi=100)

"""Bilder der Knauf-Formen.  python bilder.py <stl Knauf> <O4.stl> <stl gedruckte_Federn> <U4_Unterteil.stl> <ausgabe>"""
import math, os, sys
import numpy as np, trimesh, pyvista as pv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

kd, o4, fd, u4, out = sys.argv[1:6]
FORMS = [('A_Puck', 'A  Puck', 'Taille zum Greifen, flach'), ('B_Mulden', 'B  Mulden', '3 Fingermulden, Lage blind fühlbar'),
         ('C_Pilz', 'C  Pilz', 'Kuppel, geriffelt, untergreifbar')]
GC, LC = '#2b4a6f', '#f28c28'
L = lambda f, dz=0: (lambda m: (m.apply_translation((0, 0, dz)), m)[1])(trimesh.load(f))
frame = L(o4)
S32 = f'{fd}/S32_Spirale_360_W1,7_T3_D72.stl'
base = [(L(f'{fd}/S31_Fussring_D72.stl'), '#9a9a9a'), (L(S32, 6), '#c9c9c9'), (L(f'{fd}/S33_Zwischenring_H24_T3_D72.stl', 9), '#9a9a9a'),
        (L(S32, 30), '#c9c9c9'), (L(u4, -31.5), '#7d7d7d')]


def render(items, cam, size=(900, 900), zoom=1.0, focus=(0, 0, 40)):
    p = pv.Plotter(off_screen=True, window_size=size); p.set_background('white')
    for m, c in items:
        p.add_mesh(pv.wrap(m).compute_normals(feature_angle=25, split_vertices=True), color=c, smooth_shading=True, specular=0.25, specular_power=15, ambient=0.18)
    p.camera_position = [cam, focus, (0, 0, 1)]; p.camera.zoom(zoom); p.enable_anti_aliasing('ssaa')
    im = p.screenshot(return_img=True); p.close(); return im


def moved(m, dz):
    m = m.copy(); m.apply_translation((0, 0, dz)); return m


parts = {k: (L(f'{kd}/{k}_Griff.stl'), L(f'{kd}/{k}_Deckel.stl')) for k, _, _ in FORMS}

fig, axs = plt.subplots(3, 3, figsize=(15, 14.5), gridspec_kw=dict(height_ratios=[1.15, 1, 0.8]))
for j, (k, t, sub) in enumerate(FORMS):
    g, l = parts[k]
    axs[0, j].imshow(render(base + [(frame, '#8fc4f0'), (g, GC), (l, LC)], (70, -190, 130), focus=(0, 0, 12), zoom=0.95)); axs[0, j].axis('off')
    axs[0, j].set_title(t, fontsize=17, fontweight='bold'); axs[0, j].text(.5, -0.04, sub, transform=axs[0, j].transAxes, ha='center', fontsize=12)
    axs[1, j].imshow(render([(g, GC), (l, LC)], (25, -150, 175), focus=(0, 0, 50), zoom=1.6, size=(900, 700))); axs[1, j].axis('off')
    ax = axs[2, j]; ax.set_aspect('equal')
    n = np.array([-math.sin(math.radians(30)), math.cos(math.radians(30)), 0])       # Schnitt 30°/210° (Schraube rechts)
    u = np.array([math.cos(math.radians(30)), math.sin(math.radians(30)), 0])
    for m, c in [(base[3][0], '#c9c9c9'), (frame, '#8fc4f0'), (g, GC), (l, LC)]:
        s = m.section(plane_origin=(0, 0, 0), plane_normal=n)
        T = np.eye(4); T[0, :3] = u; T[1, :3] = (0, 0, 1); T[2, :3] = -n
        for poly in s.to_2D(to_2D=T)[0].polygons_full:
            x, y = poly.exterior.xy; ax.fill(x, y, fc=c, ec='k', lw=.5)
            for h in poly.interiors: ax.fill(*h.xy, fc='w', ec='k', lw=.5)
    ax.fill([19.8, 22.2, 22.2, 19.8], [47.5, 47.5, 53.5, 53.5], fc='#d4af37', ec='k', lw=.5); ax.fill([18.75, 23.25, 23.25, 18.75], [53.5, 53.5, 56, 56], fc='#d4af37', ec='k', lw=.5)
    r = np.hypot(*g.vertices[:, :2].T).max(); zt = l.bounds[1, 2]; zr = g.bounds[0, 2]
    a = dict(arrowstyle='<->', lw=.9)
    ax.annotate('', (-r, 67), (r, 67), arrowprops=a); ax.text(0, 67.6, f'Ø {2*r:.0f}', ha='center', fontsize=11)
    ax.annotate('', (-37, zr), (-37, zt), arrowprops=a); ax.text(-38, (zr+zt)/2, f'{zt-zr:.0f}', ha='right', va='center', fontsize=11)
    ax.annotate('', (37, 33), (37, zr), arrowprops=a); ax.text(38, (33+zr)/2, f'{zr-33:.0f}', ha='left', va='center', fontsize=11)
    ax.set_xlim(-46, 46); ax.set_ylim(28, 71); ax.axis('off')
    if j == 0: ax.text(-46, 24, 'Schnitt durch eine Schraube (gold). Hellblau: Knopf-Gerüst, grau: obere Spirale. Maße in mm', fontsize=10, ha='left')
plt.subplots_adjust(wspace=.03, hspace=.08, left=.01, right=.99, top=.96, bottom=.03)
plt.savefig(f'{out}/knauf_varianten.png', dpi=100); plt.close()

g, l = parts['B_Mulden']
scr = []
for a in (30, 150, 270):
    x, y = 21 * math.cos(math.radians(a)), 21 * math.sin(math.radians(a))
    h = trimesh.creation.cylinder(2.25, 2.5, sections=40); h.apply_translation((x, y, 88 + 7.25)); s = trimesh.creation.cylinder(1.25, 6, sections=30); s.apply_translation((x, y, 88 + 3))
    scr += [(h, '#d4af37'), (s, '#d4af37')]
im = render([base[3], (frame, '#8fc4f0'), (moved(g, 18), GC), (moved(l, 58), LC)] + scr, (90, -230, 175), size=(1000, 1100), focus=(0, 0, 71), zoom=1.35)
fig, ax = plt.subplots(figsize=(10, 9.5)); ax.imshow(im); ax.axis('off')
for y, t in ((130, 'Deckel, eingedrückt'), (365, '3 × M2,5×6 Messing'), (560, 'Griff'), (770, 'Knopf-Gerüst\n(MPU, Magnete)'), (930, 'obere Spirale')):
    ax.text(1010, y, t, fontsize=13, va='center')
ax.set_title('Aufbau am Beispiel B', fontsize=15); plt.savefig(f'{out}/knauf_aufbau.png', dpi=90, bbox_inches='tight')

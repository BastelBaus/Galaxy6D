"""python pruefung_puck.py <ordner aus puck.py>: Überschneidung, Schrauben, Anschlag, Überhänge."""
import math, sys
import numpy as np, trimesh
d = sys.argv[1]
p, f, flat = (trimesh.load(f'{d}/{n}.stl') for n in ('P1_Puck_Lage', 'O4_Vorschlag_Loecher', 'P1_Puck'))
vol = lambda a, b: trimesh.boolean.intersection([a, b]).volume
print('dicht', p.is_watertight, f.is_watertight, '| Puck∩Gerüst %.3f mm3' % vol(p, f))
for a in (30, 150, 270):
    x, y = 21 * math.cos(math.radians(a)), 21 * math.sin(math.radians(a))
    h = trimesh.creation.cylinder(2.25, 2.5, sections=48); h.apply_translation((x, y, 41.75))
    s = trimesh.creation.cylinder(1.25, 12, sections=48); s.apply_translation((x, y, 49))
    print(f'Schraube {a}°: ∩Gerüst {vol(h, f) + vol(s, f):.3f}, ∩Puck {vol(h, p) + vol(s, p):.3f} mm3, Kopf {40.5 - 39:.1f} mm versenkt')
worst = {}
for t in np.arange(0, 25.01, 0.5):
    s, c = np.sin(np.radians(t)), np.cos(np.radians(t))
    worst[t] = min((p.vertices @ (-np.cos(a) * s, -np.sin(a) * s, c)).min() - (f.vertices @ (-np.cos(a) * s, -np.sin(a) * s, c)).min()
                   for a in np.radians(np.arange(0, 360, 5)))
print('Reserve Puck über Gerüst-Anschlag [mm]', {k: round(float(worst[k]), 2) for k in (0, 5, 10, 13.5, 18, 25)}, 'Minimum %.2f' % min(worst.values()))
n, z = flat.face_normals, flat.triangles_center[:, 2]
ang = np.degrees(np.arcsin(np.clip(-n[:, 2], -1, 1)))            # 0 = senkrecht, 90 = waagerechte Unterseite
m = (z > 0.05) & (ang > 0)
print('Druck auf der Oberseite: Auflage %.0f mm2, größter Überhang %.0f° gegen die Senkrechte' % (flat.area_faces[(z < 0.01)].sum(), ang[m].max()))

"""python pruefung_puck.py <ordner aus puck.py> [Gerüst.stl]: Passung, Schraube, Anschläge (Spirale z 33, Röhren-Kragen z 35 ab R27), Überhänge."""
import sys
import numpy as np, trimesh
d = sys.argv[1]
p, bare, flat = (trimesh.load(f'{d}/{n}.stl') for n in ('P1_Puck_Lage', 'pruef_Puck_ohne_Rippen', 'P1_Puck'))
f = trimesh.load(sys.argv[2] if len(sys.argv) > 2 else f'{d}/pruef_Geruest.stl')
vol = lambda a, b: trimesh.boolean.intersection([a, b]).volume


def cyl(r, z0, z1, x=0, y=0):
    m = trimesh.creation.cylinder(r, z1 - z0, sections=64); m.apply_translation((x, y, (z0 + z1) / 2)); return m


print('dicht', p.is_watertight, f.is_watertight, '| ohne Rippen ∩ Gerüst %.3f mm3, Rippen quetschen %.2f mm3' % (vol(bare, f), vol(p, f)))
ZK = 43.0                                                  # Auflage Schraubenkopf (Senkung 4,0)
s, h = cyl(1.5, ZK, ZK + 8, 0, -12), cyl(2.75, ZK - 3, ZK, 0, -12)
mpu = trimesh.creation.box((21.2, 16.4, 3.2)); mpu.apply_translation((0, 0, 44.9))
print('Schraube+Kopf ∩ Gerüst %.3f, ∩ Puck %.3f, MPU ∩ Puck %.3f' % (vol(s, f) + vol(h, f), vol(s, p) + vol(h, p), vol(mpu, p)))
key = trimesh.creation.cylinder(0.52, 50, sections=32); key.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0))); key.apply_translation((0, 32, 36))
print('Inbus Madenschraube 90° z36 ∩ Puck %.3f' % vol(key, p))
for g in (0.5, 1, 2, 3):                                   # Verdrehspiel ohne Rippen (Nase in Nut)
    r = bare.copy(); r.apply_transform(trimesh.transformations.rotation_matrix(np.radians(g), (0, 0, 1)))
    print(f'  Verdrehung {g}° ohne Rippen: Kollision {vol(r, f):.2f} mm3')

V = f.vertices[f.vertices[:, 2] > 38.9]                       # ohne Nabe, die sitzt auf der mitbewegten Federnabe
# 1. nur relative Höhe: Gerüst liegt auf z 33, Puck außerhalb R27 muss über dem 2 mm höheren Kragen bleiben -> Reserve > 2
res = {}
for t in np.arange(0, 18.01, 0.5):
    c, q = np.cos(np.radians(t)), np.sin(np.radians(t))
    res[t] = min((p.vertices @ (-np.cos(a) * q, -np.sin(a) * q, c)).min() - (V @ (-np.cos(a) * q, -np.sin(a) * q, c)).min() for a in np.radians(np.arange(0, 360, 5)))
print('Puckrand über tiefstem Gerüstpunkt [mm]', {k: round(float(res[k]), 2) for k in (0, 5, 10, 13.5, 18)}, '(Kragen braucht > 2)')


# 1b. gerade gedrückt mit seitlichem Schub: Kragen berührt?
print('Gedrückt 6 mm: Puckrand %.1f mm über dem Kragen' % (p.bounds[0, 2] - 6 - 35))


# 2. Kippanschlag bei reinem Kippen um die Mitte der beiden Federn (z 19,5, Näherung)
def stop(vert, collar, zp=19.5):
    v = vert - (0, 0, zp)
    for t in np.arange(0, 25, 0.1):
        c, q = np.cos(np.radians(t)), np.sin(np.radians(t))
        x, z = v[:, 0] * c + v[:, 2] * q, -v[:, 0] * q + v[:, 2] * c + zp
        r = np.hypot(x, v[:, 1])
        if (z < 33).any() or (collar and ((z < 35) & (r > 27) & (r < 35)).any()): return round(float(t), 1)


print('Kippen bis Anschlag: Gerüst auf Spirale %s°, mit Röhren-Kragen Gerüst %s°, Puck %s°' % (stop(V, False), stop(V, True), stop(p.vertices, True)))
n, z = flat.face_normals, flat.triangles_center[:, 2]
ang = np.degrees(np.arcsin(np.clip(-n[:, 2], -1, 1))); m = (z > 0.05) & (ang > 1)
print('Druck auf der Oberseite: größter Überhang %.0f° gegen die Senkrechte, Fläche über 50°: %.1f mm2' % (ang[m].max(), flat.area_faces[m & (ang > 50)].sum()))

"""Prüft die Knauf-Formen gegen das Knopf-Gerüst und den Sockel.

python pruefung.py <stl-ordner Knauf> <O4_Knopf_Geruest.stl>
1. Überschneidung Knauf/Gerüst, Griff/Deckel (nur Quetschrippen erlaubt)
2. Für jede Kippung/Richtung: Wer erreicht beim Drücken zuerst die Ebene z 33 (Oberseite der oberen Spirale)?
   Das muss immer das Gerüst sein. x/y-Schub und Yaw ändern an einer ebenen Anschlagfläche nichts;
   der Drehpunkt ist egal, weil nur die relative Höhe zählt.
3. Masse und dünnste Wand der Schürze
"""
import glob, os, sys
import numpy as np, trimesh

d, frame_f = sys.argv[1:3]
frame = trimesh.load(frame_f)
print('Gerüst', frame.bounds.round(2).tolist())
fv = frame.vertices
TILT = np.arange(0, 25.01, 0.5); AZ = np.radians(np.arange(0, 360, 5))
for g_f in sorted(glob.glob(f'{d}/*_Griff.stl')):
    n = os.path.basename(g_f)[:-10]
    g, l = trimesh.load(g_f), trimesh.load(g_f.replace('Griff', 'Deckel'))
    vol = lambda a, b: trimesh.boolean.intersection([a, b]).volume
    print(f'{n}: dicht {g.is_watertight and l.is_watertight}, Griff∩Gerüst {vol(g, frame):.2f} mm3, '
          f'Deckel∩Gerüst {vol(l, frame):.2f}, Griff∩Deckel (Rippen) {vol(g, l):.2f}')
    kv = np.vstack([g.vertices, l.vertices])
    first, worst = None, {}
    for t in TILT:
        s, c = np.sin(np.radians(t)), np.cos(np.radians(t))
        m = min((kv[:, 2] * c - (kv[:, 0] * np.cos(a) + kv[:, 1] * np.sin(a)) * s).min()
                - (fv[:, 2] * c - (fv[:, 0] * np.cos(a) + fv[:, 1] * np.sin(a)) * s).min() for a in AZ)
        worst[t] = m
        if m < 0 and first is None: first = t
    print('   Reserve Knauf über Gerüst-Anschlag [mm]:', {k: round(float(worst[k]), 2) for k in (0, 5, 10, 13.5, 15, 18)},
          'Knauf zuerst ab', first, '°')
    r = np.hypot(*g.vertices[:, :2].T); z = g.vertices[:, 2]
    a = np.radians(np.arange(0, 360, 2)); w = []
    for h in np.arange(g.bounds[0, 2] + 1.5, 51, 1.0):
        o = np.c_[60 * np.cos(a), 60 * np.sin(a), np.full(len(a), h)]
        dirs = np.c_[-np.cos(a), -np.sin(a), 0 * a]
        loc, _, _ = g.ray.intersects_location(o, dirs, multiple_hits=False)
        w.append((np.hypot(loc[:, 0], loc[:, 1]).min() - 25.3, h))
    print('   dünnste Schürzenwand %.2f mm bei z %.1f' % min(w), '| Volumen Griff+Deckel %.1f cm3' % ((g.volume + l.volume) / 1000), '| Ø max %.1f' % (2 * r.max()))

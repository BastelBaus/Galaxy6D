"""Bilder zum Röhren-Konzept: Schnitte, Draufsichten, Explosion.  python bilder_roehre.py <ausgabe.png-Präfix>"""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import gehaeuse_zylinder as gz
from build123d import *
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
PRE = sys.argv[1] if len(sys.argv) > 1 else '/tmp/roehre'
P = gz.parts()
COL = {'Z1': '#90a4ae', 'Z2': '#546e7a', 'Z3': '#616161', 'Z4': '#e0e0e0', 'Z5': '#fdd835', 'Z6': '#00897b', 'Z7': '#ef6c00', 'Z8': '#ff9800',
       'Z9': '#cfcfcf', 'Z10': '#2e7d32', 'Z11': '#cfcfcf', 'Z12': '#ff9800', 'Z13': '#555555', 'Z14': '#777777', 'Z15': '#90caf9',
       'Z16': '#6a1b9a', 'Z17': '#e91e63', 'Z18': '#283593', 'Z19': '#c62828', 'Z20': '#b39ddb'}
def col(n): return COL[n.split('_')[0]]
def fill(ax, s, c, pl, pr, lw=.35):
    try: sec = section(s, pl)
    except Exception: return
    for f in sec.faces():
        p = [pr(tuple(v)) for v in f.outer_wire().positions(np.linspace(0, 1, 240))]; ax.fill([q[0] for q in p], [q[1] for q in p], color=c, ec='k', lw=lw)
        for w in f.inner_wires():
            p = [pr(tuple(v)) for v in w.positions(np.linspace(0, 1, 120))]; ax.fill([q[0] for q in p], [q[1] for q in p], color='w', ec='k', lw=.3)
def vplane(deg):
    t = math.radians(deg); ux = (math.cos(t), math.sin(t))
    return Plane(origin=(0, 0, 0), x_dir=(ux[0], ux[1], 0), z_dir=(-ux[1], ux[0], 0)), (lambda p: (p[0]*ux[0] + p[1]*ux[1], p[2]))
def hplane(z): return Plane.XY.offset(z), (lambda p: (p[0], p[1]))
def name(a): return {90: 'HINTEN (USB-C)', 270: 'VORNE'}.get(round(a) % 360, f'{round(a) % 360}°')
def sect(ax, deg, title):
    pl, pr = vplane(deg)
    for n, s in P.items(): fill(ax, s, col(n), pl, pr)
    ax.set_aspect('equal'); ax.set_xlim(-39, 39); ax.set_ylim(-3, 92); ax.grid(alpha=.2); ax.set_title(title, fontsize=10)
    ax.text(-38, -2, '← ' + name(deg + 180), fontsize=8.5, weight='bold'); ax.text(38, -2, name(deg) + ' →', fontsize=8.5, weight='bold', ha='right')
A4 = (11.69, 8.27)
# Seite 1: Schnitte
fig, (a, b) = plt.subplots(1, 2, figsize=A4)
sect(a, 90, 'Schnitt vorne/hinten (270°/90°)')
sect(b, 0, 'Schnitt 180°/0°: Führungsrippe bei 0°')
for t, z in [('Gewindedeckel', 1.5), ('Eisenklotz', 8.5), ('Akku + XIAO', 20), ('untere Spirale', gz.Z_SPR0 + 1.5), ('Sensorplatine', gz.DZ + 13.7),
             ('Ring oben', gz.DZ + 22), ('obere Spirale + Kragen', gz.Z_SPR1_TOP - 1), ('Knopf + MPU', gz.DZ + 46), ('Puck (Knauf)', gz.DZ + 55)]:
    a.text(-38.5, z, t, fontsize=6.5, va='center', bbox=dict(fc='w', ec='none', alpha=.75, pad=.4))
a.annotate('USB-C', (35, 18.5), (24, 10), fontsize=7, arrowprops=dict(arrowstyle='->', lw=.6))
b.annotate('Rippe', (33.5, 40), (20, 30), fontsize=7, arrowprops=dict(arrowstyle='->', lw=.6))
fig.suptitle(f'Röhren-Konzept: Schnitte (Oberkante Knopf-Gerüst z {gz.DZ + 51:.1f} statt 82,5, mit Puck z {gz.DZ + 58:.1f}; Röhre bis z {gz.Z_TOP:.1f})', fontsize=12, weight='bold', x=.02, ha='left')
plt.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(PRE + '_schnitte.png', dpi=110); plt.close(fig)
# Seite 2: Draufsichten
fig, axs = plt.subplots(1, 3, figsize=A4)
views = [(gz.Z_BTOP + 3, 'Akku/XIAO-Ebene (z %.1f)' % (gz.Z_BTOP + 3)), (gz.Z_SPR0 + 1.5, 'untere Spirale (z %.1f)' % (gz.Z_SPR0 + 1.5)), (1.0, 'Deckel von unten (z 1)')]
for ax, (z, t) in zip(axs, views):
    for n, s in P.items():
        if n.startswith('Z17') and z > gz.Z_SPR0: continue
        fill(ax, s, col(n), *hplane(z))
    ax.set_aspect('equal'); ax.set_xlim(-38, 38); ax.set_ylim(-40, 38); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=10)
    ax.text(0, 35.5, 'HINTEN (USB-C)', ha='center', fontsize=7.5, weight='bold'); ax.text(0, -39.5, 'VORNE', ha='center', fontsize=7.5, weight='bold')
axs[0].text(-30, -33, 'Antenne (orange) hinten links\n117–191°, Akku ≥ 4,4 mm weg', fontsize=7)
axs[1].text(-30, -33, 'Rippen bei 0° und 270°,\nNuten in allen Einlegeteilen', fontsize=7)
fig.suptitle('Röhren-Konzept: Draufsichten', fontsize=12, weight='bold', x=.02, ha='left')
plt.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(PRE + '_draufsichten.png', dpi=110); plt.close(fig)
# Seite 3: Explosion in Montagereihenfolge
order = [('1 Röhre (kopfüber)', ['Z1']), ('2 obere Spirale', ['Z12']), ('3 Ring oben', ['Z11']), ('4 Sensorplatine + GY-273', ['Z10', 'Z18']), ('5 Ring unten', ['Z9']),
         ('6 Stift (von unten)', ['Z13']), ('7 untere Spirale', ['Z8']), ('8 Einsatz + XIAO + Antenne', ['Z4', 'Z6', 'Z7']), ('9 Akku', ['Z5']), ('10 Eisenklotz', ['Z3']),
         ('11 Gewindedeckel', ['Z2']), ('12 Hülse, Knopf, MPU, Magnete, Puck (von oben)', ['Z14', 'Z15', 'Z16', 'Z19', 'Z20'])]
fig, ax = plt.subplots(figsize=(8.27, 11.69)); pl, pr = vplane(90); top = -1e9; gap = 4
for lab, keys in reversed(order[:-1]):
    ps = [(n, s) for n, s in P.items() if n.split('_')[0] in keys]
    zmin = min(s.bounding_box().min.Z for n, s in ps); zmax = max(s.bounding_box().max.Z for n, s in ps)
    if lab.startswith('1 '): zmin, zmax = 0, gz.Z_TOP
    off = max(0, top + gap - zmin)
    for n, s in ps: fill(ax, s, col(n), pl, lambda p, o=off: (pr(p)[0], pr(p)[1] + o))
    ax.text(40, (zmin + zmax) / 2 + off, lab, fontsize=8, va='center'); top = zmax + off
lab, keys = order[-1]; ps = [(n, s) for n, s in P.items() if n.split('_')[0] in keys]
off = top + gap - min(s.bounding_box().min.Z for n, s in ps)
for n, s in ps: fill(ax, s, col(n), pl, lambda p, o=off: (pr(p)[0], pr(p)[1] + o))
ax.text(40, gz.DZ + 40 + off, lab, fontsize=8, va='center')
ax.set_aspect('equal'); ax.set_xlim(-38, 95); ax.axis('off'); ax.autoscale(axis='y')
ax.set_title('Teile in Einbaulage auseinandergezogen. Montage: Röhre (1) kopfüber hinlegen, 2–11 der Reihe nach\nvon unten einschieben (Rippen in die Nuten), Deckel zuschrauben, umdrehen, 12 von oben aufsetzen.', fontsize=9)
fig.suptitle('Röhren-Konzept: Montagereihenfolge', fontsize=12, weight='bold', x=.02, ha='left')
plt.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(PRE + '_montage.png', dpi=100); plt.close(fig)
print('ok')

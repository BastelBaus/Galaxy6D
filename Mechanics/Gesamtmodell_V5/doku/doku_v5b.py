"""Galaxy6D V5b Doku: alle Bilder, Schnitte, Anschläge, Teile aus EINER Quelle (gehaeuse_v5.py).
    python doku_v5b.py [pdf]        Standard: /mnt/project-files/mechanik/v5b/Galaxy6D_V5b_Doku.pdf
Erwartet anschlaege.json und die Bilder aus analyse/ (stops*.py, stopfig.py) im Ausgabeordner."""
import os, sys, math, json, subprocess, datetime, textwrap
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
for p in (ROOT, os.path.join(ROOT, '..', 'Steifigkeit_6D'), '/mnt/project-files/elektronik/magnetsim'):
    sys.path.insert(0, p)
import gehaeuse_v5 as v
from build123d import *
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUT = sys.argv[1] if len(sys.argv) > 1 else '/mnt/project-files/mechanik/v5b/Galaxy6D_V5b_Doku.pdf'
D = os.path.dirname(OUT)
try: GIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
except Exception: GIT = '?'
STAND = f'Galaxy6D V5b · Stand {datetime.date.today():%d.%m.%Y} · git {GIT}'
f1 = lambda x: f'{x:.1f}'.replace('.', ',')
f0 = lambda x: f'{x:.0f}'

P = v.parts()
COL = {'Z1': '#90a4ae', 'Z2': '#546e7a', 'Z3': '#616161', 'Z4': '#ffe0b2', 'Z5': '#81c784', 'Z6': '#42a5f5', 'Z7': '#ab47bc', 'Z8': '#ef5350',
       'Z10': '#8d6e63', 'Z11': '#ffb74d', 'Z12': '#e57373', 'Z13': '#5c6bc0', 'Z15': '#fff176', 'Z16': '#d32f2f', 'Z18': '#2e7d32', 'Z19': '#0d47a1', 'Z20': '#bdbdbd'}
LABEL = {'Z1': 'Röhre', 'Z2': 'Gewindeplatte', 'Z3': 'Eisenklotz', 'Z4': 'Einsatz', 'Z5': 'Akku', 'Z6': 'XIAO', 'Z7': 'Antenne', 'Z8': 'Kegelfeder unten',
         'Z10': 'Sensorplatine', 'Z11': 'Ring oben', 'Z12': 'Kegelfeder oben', 'Z13': 'Stift', 'Z15': 'Knopf', 'Z16': 'MPU', 'Z18': 'GY-273', 'Z19': 'Magnet', 'Z20': 'Puck'}
key = lambda n: n.split('_')[0]
col = lambda n: COL.get(key(n), '#9e9e9e')
bb = {n: s.bounding_box() for n, s in P.items()}
ZMAX = max(b.max.Z for b in bb.values())
coll = v.collisions(P)
print('Kollisionen', coll, flush=True)
J = json.load(open(f'{D}/anschlaege.json'))
g = lambda k, d='main': J[d][k][0]

def fill(ax, s, c, pl, pr, lw=.35):
    try: sec = section(s, pl)
    except Exception: return
    for f in sec.faces():
        verts, codes = [], []
        for w, n in [(f.outer_wire(), 240)] + [(w, 120) for w in f.inner_wires()]:
            p = [pr(tuple(q)) for q in w.positions(np.linspace(0, 1, n))]
            verts += p + [p[0]]; codes += [MPath.MOVETO] + [MPath.LINETO] * (len(p) - 1) + [MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), fc=c, ec='k', lw=lw))
def vplane(deg):
    t = math.radians(deg); ux = (math.cos(t), math.sin(t))
    return Plane(origin=(0, 0, 0), x_dir=(ux[0], ux[1], 0), z_dir=(-ux[1], ux[0], 0)), (lambda p: (p[0] * ux[0] + p[1] * ux[1], p[2]))
def hplane(z): return Plane.XY.offset(z), (lambda p: (p[0], p[1]))
def dname(a): return {90: 'HINTEN (USB-C)', 270: 'VORNE (Akku)'}.get(round(a) % 360, f'{round(a) % 360}°')
def sect(ax, deg, title, keys=None, ylim=None):
    pl, pr = vplane(deg)
    for n, s in P.items():
        if keys is None or key(n) in keys: fill(ax, s, col(n), pl, pr)
    ax.set_aspect('equal'); ax.set_xlim(-39, 39); ax.set_ylim(*(ylim or (-3, ZMAX + 3))); ax.grid(alpha=.2); ax.set_title(title, fontsize=10)
    y0 = ax.get_ylim()[0] + 1
    ax.text(-38, y0, '← ' + dname(deg + 180), fontsize=8.5, weight='bold'); ax.text(38, y0, dname(deg) + ' →', fontsize=8.5, weight='bold', ha='right')
def plan(ax, z, keys=None, lim=38):
    order = list(P) if keys is None else [n for k in keys for n in P if key(n) == k]
    for n in order:
        if bb[n].min.Z <= z <= bb[n].max.Z: fill(ax, P[n], col(n), *hplane(z))
    ax.set_aspect('equal'); ax.set_xlim(-lim, lim); ax.set_ylim(-lim - 3, lim); ax.grid(alpha=.15)
A4 = (11.69, 8.27); PAGES = []
def new(title, sub='', size=A4):
    fig = plt.figure(figsize=size)
    fig.suptitle(title, fontsize=14, weight='bold', x=.02, ha='left', y=.985)
    if sub: sub = '\n'.join(textwrap.fill(p, int(172 * size[0] / 11.69)) for p in sub.split('\n')); fig.text(.02, .945, sub, fontsize=9, ha='left', va='top', color='#222', linespacing=1.45)
    fig.text(.98, .008, STAND, ha='right', fontsize=7, color='#777')
    PAGES.append(fig); return fig
def img(fig, path, rect):
    if not os.path.exists(path): fig.text(rect[0], rect[1] + rect[3] / 2, f'(Bild fehlt: {os.path.basename(path)})'); return
    ax = fig.add_axes(rect); ax.imshow(mpimg.imread(path)); ax.axis('off')
def legend(fig, y=.015):
    ks = sorted({key(n) for n in P}, key=lambda k: int(k[1:]))
    for i, k in enumerate(ks):
        fig.patches.append(matplotlib.patches.Rectangle((.02 + i * .057, y), .008, .012, transform=fig.transFigure, fc=COL.get(k, '#999'), ec='k', lw=.3))
        fig.text(.032 + i * .057, y + .002, LABEL.get(k, k), fontsize=6.5)

# ---------------- Kennzahlen
mz = v.mag_zc()
EC = [
    ('Idee', 'Akku und XIAO stehen hochkant an der Wand zwischen den Federn, beide Federn sind Kegel (außen tief eingespannt, Nabe 6 mm höher). '
             'Ganz gedrückt liegen sie flach, deshalb reicht wenig Luft über Akku und Sensoren.'),
    ('Höhe', f'Gesamthöhe {f1(v.Z_TOP)} mm (V4/R8: 83,3; V5 mit flacher oberer Feder: 72,7). Röhre Ø{f1(2 * v.R_OUT)}, innen Ø{f1(2 * v.R_IN)}.'),
    ('Federn', f'Unten {f0(v.SPR_LO[0])}° / {f1(v.SPR_LO[1])}×{f0(v.SPR_T)}, Rand z {f1(v.Z_SPR0)}; oben {f1(v.SPR_UP[0])}° / {f1(v.SPR_UP[1])}×{f0(v.SPR_T)}, Rand z {f1(v.Z_SPR1)}. '
               f'Abstand Ränder {f1(v.Z_SPR1 - v.Z_SPR0)}, Naben {f1(v.Z_UHUB0 - v.Z_HUB0)} mm. Kegelhöhe {f0(v.CONE_D)} mm.'),
    ('Steifigkeit', 'gegenüber R6 gedruckt (Balkenmodell, Kegel als flache Feder genähert): Schieben 0,45, Drücken 0,69, Ziehen 0,45, Kippen 0,85–0,93, Drehen 0,65.'),
    ('Akku/XIAO', f'Akku {f0(v.BAT[0])}×{f0(v.BAT[1])}×{f0(v.BAT[2])} hochkant vorne (z {f1(v.Z_BAT0)}–{f1(v.Z_BAT1)}), Ecken in Wandtaschen. '
                  f'XIAO hochkant hinten, USB-C schräg durch die Wand.'),
    ('Sensoren', f'3× GY-273 bei {"/".join(f0(a) for a in v.SENS_ANG)}° auf R{f1(v.SENS_R)}, Chip z {f1(v.Z_SENS)}. Platine vorne offen (Akku ragt durch), Loch R{f1(v.PCB_HOLE_R)} = Seitenanschlag.'),
    ('Magnete', f'3× Ø{f0(v.MAG_D)}×{f1(v.MAG_H)} tangential bei {"/".join(f0(a) for a in v.MAG_ANG)}° auf R{f0(v.MAG_R)}, oben im Knopf, halb im Puck. '
                f'Mitte z {f1(mz)}, {f1(mz - v.Z_SENS)} mm über den Sensoren. Feld max. 6,3 G (Grenze 8 G), Auflösung ca. 85 µm.'),
    ('Knopf', f'Ø{f0(v.KNOB_D)}, {f0(v.KNOB_H)} mm dick, Unterseite ab R{f0(v.KNOB_UC_R0)} kegelig bis {f0(v.KNOB_UC_H)} mm am Rand (mehr Kippen). '
              f'MPU-Tasche {f0(v.MPU_POCKET)} mm, Madenschraube M2 im 3-mm-Boden. Puck Ø{f0(v.PUCK_D)}×{f0(v.PUCK_H)}.'),
    ('Anschläge', f'Schieben {f1(g("schieben 0.0°"))} mm (Stift an Platine), Drücken {f1(g("drücken"))} mm (Nabe auf Klotz), Kippen {f1(g("kippen Achse 0°"))}° (Knopf auf Röhrenkragen). '
                  'Ziehen und Drehen: kein fester Anschlag (gewollt). Stift steckt 13 mm im Nabenhals der unteren Feder, ganz gezogen noch 9 mm.'),
    ('', f'Kippen bei Drücken 2/4/6 mm: {f1(g("z-2 rx+", "comb"))}/{f1(g("z-4 rx+", "comb"))}/{f1(g("z-6 rx+", "comb"))}°. '
         f'Kippen bei 6 mm Schieben in Schieberichtung {f1(g("x6 ry+", "comb"))}° (Stift an Platine), quer {f1(g("x6 rx+", "comb"))}°.'),
    ('Knapp', 'Federarme (aus der Biegelinie geschätzt, im Kollisionstest starr): obere Feder über den Sensoren beim vollen Drücken 0,3–0,5 mm Luft. '
              'Untere Feder beim vollen Kippen nach vorne (16,7°): Akkuauflage dort 0,6 mm zurückgenommen, jetzt frei; Grenze ist die Akku-Unterkante mit knapp 0,1 mm Luft.'),
    ('Prüfung', 'Kollisionsprüfung aller Teile in Ruhe: ' + ('keine Überschneidung.' if not coll else f'KOLLISIONEN {coll}')),
    ('Rückweg', 'Der V5-Stand mit flacher oberer Feder bleibt im Modell: G6D_V5_OBEN=flach (Ordner mechanik/v5).'),
]
fig = new('Galaxy6D – V5b Gesamtdoku', 'Alle Bilder und Zahlen aus gehaeuse_v5.py (Stand dieses Laufs). z = Höhe ab Unterkante Röhre. Draufsicht: hinten (USB-C) oben, vorne (Akku) unten.')
y = .86
for t, txt in EC:
    lines = textwrap.wrap(txt, 150)
    fig.text(.03, y, t, fontsize=9.5, weight='bold')
    for l in lines: fig.text(.13, y, l, fontsize=9); y -= .026
    y -= .008
TOC = ['2 Gesamtschnitte', '3 Draufsichten', '4 Alle Ebenen', '5 Explosion', '6 Federn: Kegel oben, Varianten', '7 Anschläge mit Schnitten', '8 Federkennlinien',
       '9 Magnetfeld und Genauigkeit', '10 Außenansichten', f'11–{10 + len(v.PRINT)} Teileansichten']
fig.text(.03, y - .01, 'Inhalt', fontsize=10, weight='bold')
for i, t in enumerate(TOC): fig.text(.13 + (i // 4) * .27, y - .01 - (i % 4) * .025, t, fontsize=9)

# ---------------- 2 Gesamtschnitte
fig = new('2  Gesamtschnitte', 'Links vorne/hinten (Akku vorne, XIAO hinten), rechts quer. Beide Federn als Kegel, Knopf unten ab R12 angeschrägt.')
a = fig.add_axes([.03, .07, .46, .83]); b = fig.add_axes([.52, .07, .46, .83])
sect(a, 90, 'Schnitt vorne/hinten (270°/90°)'); sect(b, 0, 'Schnitt 180°/0°')
for n, z in [('Z2', 2), ('Z3', 10), ('Z8', v.Z_SPR0 + 1.5), ('Z5', 36), ('Z10', v.Z_PCB + .8), ('Z12', v.Z_SPR1 + 1.5), ('Z15', v.Z_KNOB + 3), ('Z20', v.Z_TOP - 2)]:
    a.text(-38.5, z, LABEL[n], fontsize=6.5, va='center', bbox=dict(fc='w', ec='none', alpha=.75, pad=.4))
legend(fig)

# ---------------- 3 Draufsichten
fig = new('3  Draufsichten', 'Waagerechte Schnitte an den wichtigen Höhen.')
for i, (z, t) in enumerate([(v.Z_BAT0 + 10, 'Akku/XIAO/Antenne'), (v.Z_PCB + .8, 'Sensorplatine'), (v.Z_PCB + 2.6, 'GY-273 + Ring oben'), (v.Z_SPR1 + 1.5, 'Rand obere Feder'),
                            (v.Z_KNOB + 4.5, 'Knopf, MPU'), (mz, 'Magnete (Knopf/Puck)')]):
    ax = fig.add_axes([.01 + (i % 3) * .33, .49 - (i // 3) * .44, .31, .37]); plan(ax, z)
    ax.set_title(f'{t}  z {f1(z)}', fontsize=9); ax.text(0, -40, 'vorne', ha='center', fontsize=7); ax.text(0, 35, 'hinten', ha='center', fontsize=7)
legend(fig)

# ---------------- 4 Alle Ebenen
LAY = [('Gewindeplatte', 1.0), ('Eisenklotz', 10), ('Kegelfeder unten Rand', v.Z_SPR0 + 1.5), ('Kegelfeder unten Mitte', v.Z_HUB0 + 1.5), ('Akkuauflage', v.Z_BAT0 - .5),
       ('Akku/XIAO unten', v.Z_BAT0 + 4), ('Akku/XIAO Mitte', v.Z_BAT0 + 12), ('Akku/XIAO oben', v.Z_BAT0 + 20), ('Sensorplatine', v.Z_PCB + .8), ('GY-273', v.Z_PCB + 2.6),
       ('Federrand oben', v.Z_SPR1 + 1.5), ('Kegel oben Mitte', v.Z_SPR1 + 4), ('obere Nabe', v.Z_UHUB0 + 1.5), ('Knopf', v.Z_KNOB + 1.5), ('Puck', v.Z_TOP - 1)]
fig = new('4  Alle Ebenen von oben', 'Von unten nach oben, hinten (USB-C) oben im Bild.', size=(11.69, 9.5))
for i, (t, z) in enumerate(LAY):
    ax = fig.add_axes([.01 + (i % 5) * .198, .64 - (i // 5) * .305, .19, .25]); plan(ax, z, lim=37)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'{t}\nz {f1(z)}', fontsize=7.5)

# ---------------- 5 Explosion
ORDER = [('Gewindeplatte', ['Z2']), ('Eisenklotz', ['Z3']), ('Kegelfeder unten + Stift', ['Z8', 'Z13']), ('Einsatz + XIAO + Antenne', ['Z4', 'Z6', 'Z7']), ('Akku', ['Z5']),
         ('Sensorplatine + GY-273', ['Z10', 'Z18']), ('Ring oben', ['Z11']), ('Kegelfeder oben', ['Z12']), ('Röhre', ['Z1']), ('Knopf + MPU', ['Z15', 'Z16']), ('Magnete + Puck', ['Z19', 'Z20'])]
fig = new('5  Explosion', 'Von unten nach oben auseinandergezogen (Schnitt vorne/hinten). Montage wie bisher: Röhre kopfüber, Innenteile von unten einschieben, Platte einschrauben; '
          'dann Knopf aufstecken (Madenschraube M2), Magnete in die Taschen, Puck auf.', size=(8.27, 11.69))
ax = fig.add_axes([.02, .02, .96, .86]); pl, pr = vplane(90); top = -1e9
for lab, keys in ORDER:
    z0 = min(bb[n].min.Z for n in P if key(n) in keys); z1 = max(bb[n].max.Z for n in P if key(n) in keys)
    off = max(0, top + 4 - z0) if keys != ['Z1'] else max(0, top + 4 - z0)
    for n, s in P.items():
        if key(n) in keys: fill(ax, s, col(n), pl, lambda p, o=off: (pr(p)[0], pr(p)[1] + o))
    ax.text(40, (z0 + z1) / 2 + off, f'{lab}\nz {f1(z0)}–{f1(z1)}', fontsize=7.5, va='center'); top = z1 + off
ax.set_aspect('equal'); ax.set_xlim(-38, 100); ax.set_ylim(-3, top + 3); ax.axis('off')

# ---------------- 6 Federn
fig = new('6  Federn: obere Feder als Kegel', 'Oben: Varianten der oberen Feder im Vergleich (schematisch). Unten: Kegelform beider Federn nach der Biegelinie, ganz gedrückt liegen sie flach.')
img(fig, f'{D}/V5_obere_Feder_Varianten.png' if os.path.exists(f'{D}/V5_obere_Feder_Varianten.png') else '/mnt/project-files/mechanik/v5/V5_obere_Feder_Varianten.png', [.02, .42, .96, .48])
a = fig.add_axes([.05, .06, .9, .33]); sect(a, 0, 'Beide Kegelfedern im Schnitt (0°)', keys=['Z8', 'Z12', 'Z13', 'Z3', 'Z10', 'Z18', 'Z11'], ylim=(v.Z_BTOP - 1, v.Z_UHUB1 + 2)); a.set_aspect('auto')

# ---------------- 7 Anschläge
fig = new('7  Anschläge aus dem CAD', 'Stift, Knopf, Puck und beide Naben als starre Gruppe bis zur ersten Berührung mit einem festen Teil gefahren (Kippen um die Mitte zwischen den Federn). '
          'Roter Kreis = erste Berührung. Federarme selbst im Test starr, ihre Luft aus der Biegelinie geschätzt (Seite 1).', size=(11.69, 8.27))
img(fig, f'{D}/V5b_Anschlaege.png', [.01, .02, .98, .87])

# ---------------- 8 Federkennlinien
fig = new('8  Federkennlinien', 'Kraft-Weg je Achse, Balkenmodell PLA. V5 (blau) gerechnet mit 36,2 mm Federabstand; bei V5b liegt der wirksame Abstand zwischen 33,3 (Ränder) und 36,3 (Naben), '
          'Kippen damit 0,85–0,93 statt 0,92 von R6, die anderen Achsen unverändert.')
img(fig, '/mnt/project-files/mechanik/v5/Federkennlinien_V5.png', [.01, .02, .98, .86])

# ---------------- 9 Magnetfeld
fig = new('9  Magnetfeld und Genauigkeit', f'Magnete Ø{f0(v.MAG_D)}×{f1(v.MAG_H)} tangential, {f1(mz - v.Z_SENS)} mm über den Sensoren. Rechnung über das Feldmodell (Gauss-Newton, Bibliothek Galaxy6DFieldModel): '
          '0,2–0,4 % je Achse, Kombinationen ≤ 0,5 %. Die bisherige lineare Rechnung (rot) käme auf 1,5–6 % je Achse und bis 18 % bei Kombinationen. Bild: Posetest dieser Magnetlage (Option „+3 mm“, hier ohne Mehrhöhe).')
img(fig, '/mnt/project-files/mechanik/v5/posetest_V5_plus3mm/posetest_rms.png', [.02, .45, .96, .42])
img(fig, '/mnt/project-files/mechanik/v5/posetest_V5_plus3mm/posetest_hauptachsen.png', [.25, .01, .5, .43])

# ---------------- 10 Außenansichten
OUTER = [n for n in P if key(n) in ('Z1', 'Z2', 'Z20', 'Z15')]
TRI = []
for n in OUTER:
    vs, fs = P[n].tessellate(0.15, 0.4); V = np.array([[q.X, q.Y, q.Z] for q in vs]); TRI.append((V[np.array(fs)], col(n)))
ALLT = np.concatenate([T for T, c in TRI]); ALLC = sum([[c] * len(T) for T, c in TRI], [])
fig = new('10  Außenansichten', f'Gerät komplett, Höhe {f1(v.Z_TOP)} mm, Ø{f1(2 * v.R_OUT)}. Hinten der USB-C-Durchbruch.', size=(11.69, 9.5))
for i, (t, el, az) in enumerate([('vorne', 0, 270), ('hinten', 0, 90), ('links', 0, 180), ('rechts', 0, 0), ('oben', 90, 270), ('iso', 25, 300)]):
    ax = fig.add_axes([.01 + (i % 3) * .33, .48 - (i // 3) * .45, .32, .42], projection='3d', proj_type='ortho')
    ax.add_collection3d(Poly3DCollection(ALLT, facecolors=ALLC, linewidths=0, shade=True, lightsource=matplotlib.colors.LightSource(az + 30, 40)))
    ax.set_xlim(-37, 37); ax.set_ylim(-37, 37); ax.set_zlim(ZMAX / 2 - 37, ZMAX / 2 + 37); ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=el, azim=az); ax.set_axis_off(); ax.set_title(t, fontsize=11, weight='bold')

# ---------------- ab 11: Teile
PV = [('oben', 90, 270), ('unten', -90, 270), ('vorne', 0, 270), ('hinten', 0, 90), ('links', 0, 180),
      ('rechts', 0, 0), ('iso vorne-rechts', 30, 315), ('iso hinten-links', 30, 135), ('iso unten vorne-links', -30, 225), ('iso unten hinten-rechts', -30, 45)]
for pg, n in enumerate(v.PRINT):
    shp = P[n]; b = shp.bounding_box()
    vs, fs = shp.tessellate(0.08, 0.3); V = np.array([[q.X, q.Y, q.Z] for q in vs]); T = V[np.array(fs)]
    c = [(b.min.X + b.max.X) / 2, (b.min.Y + b.max.Y) / 2, (b.min.Z + b.max.Z) / 2]; h = max(b.size.X, b.size.Y, b.size.Z) / 2 * 1.05
    fig = new(f'{11 + pg}  Teil {n.replace("_", " ")}', f'Außenmaße {f1(b.size.X)} × {f1(b.size.Y)} × {f1(b.size.Z)} mm, Einbaulage z {f1(b.min.Z)}–{f1(b.max.Z)}. '
              f'Datei: mechanik/v5b/{n}.stl (noch nicht zum Drucken freigegeben). Vorne = 270°, hinten (USB-C) = 90°.')
    for i, (t, el, az) in enumerate(PV[:8]):
        ax = fig.add_axes([.005 + (i % 4) * .2, .47 - (i // 4) * .44, .2, .42], projection='3d', proj_type='ortho')
        ax.add_collection3d(Poly3DCollection(T, facecolors=col(n), linewidths=0, shade=True, lightsource=matplotlib.colors.LightSource(az + 40, 35 if el >= 0 else -35)))
        ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h); ax.set_zlim(c[2] - h, c[2] + h); ax.set_box_aspect((1, 1, 1), zoom=1.4)
        ax.view_init(elev=el, azim=az); ax.set_axis_off(); ax.set_title(t, fontsize=9, weight='bold')
    ax = fig.add_axes([.81, .5, .18, .4]); pl, pr = vplane(90); fill(ax, shp, col(n), pl, pr); ax.set_aspect('equal'); ax.autoscale(); ax.set_title('Schnitt vorne/hinten', fontsize=9); ax.grid(alpha=.2)
    ax = fig.add_axes([.81, .05, .18, .4]); pl, pr = vplane(0); fill(ax, shp, col(n), pl, pr); ax.set_aspect('equal'); ax.autoscale(); ax.set_title('Schnitt quer', fontsize=9); ax.grid(alpha=.2)

with PdfPages(OUT) as pdf:
    for f in PAGES: pdf.savefig(f)
for i, f in enumerate(PAGES): f.savefig(f'/tmp/g6d_v5b_{i + 1:02d}.png', dpi=55)
print('ok', OUT, len(PAGES))

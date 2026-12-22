"""Galaxy6D Gesamtdoku Röhren-Konzept: alle Bilder, Anschläge, Feder- und Sensorkennlinien aus EINER Quelle
(gehaeuse_zylinder.py + oberteil.py + spiralfeder.py + Puck-STEP). Alle Maße im Text kommen aus den Parametern.

    python doku_roehre.py [pdf]        Standard: /mnt/project-files/mechanik/roehre/Galaxy6D_Roehre_Doku.pdf
"""
import os, sys, math, json, subprocess, datetime, textwrap
os.environ['G6D_VARIANT'] = 'V4e'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
for p in (ROOT, os.path.join(ROOT, '..', 'gedruckte_Federn'), os.path.join(ROOT, '..', 'Steifigkeit_6D'), '/mnt/project-files/elektronik/magnetsim'):
    sys.path.insert(0, p)
import gehaeuse_zylinder as gz, oberteil as ob
from build123d import *
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.patches import Circle, Polygon as MPoly, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.backends.backend_pdf import PdfPages
import flex, magnetsim as ms

OUT = sys.argv[1] if len(sys.argv) > 1 else '/mnt/project-files/mechanik/roehre/Galaxy6D_Roehre_Doku.pdf'
VERSION = gz.FEDER
try: GIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
except Exception: GIT = '?'
STAND = f'Galaxy6D Röhre {VERSION} · Stand {datetime.date.today():%d.%m.%Y} · git {GIT}'
f1 = lambda v: f'{v:.1f}'.replace('.', ',')
f0 = lambda v: f'{v:.0f}'

# ------------------------------------------------------------------ Modell
P = gz.parts()
DZ = gz.DZ
COL = {'Z1': '#90a4ae', 'Z2': '#546e7a', 'Z3': '#616161', 'Z4': '#e0e0e0', 'Z5': '#fdd835', 'Z6': '#00897b', 'Z7': '#ef6c00', 'Z8': '#ff9800',
       'Z9': '#cfcfcf', 'Z10': '#2e7d32', 'Z11': '#bdbdbd', 'Z12': '#ff9800', 'Z13': '#555555', 'Z14': '#777777', 'Z15': '#90caf9',
       'Z16': '#6a1b9a', 'Z17': '#e91e63', 'Z18': '#283593', 'Z19': '#c62828', 'Z20': '#b39ddb', 'Z21': '#212121', 'Z22': '#ff7043', 'Z23': '#e53935', 'Z24': '#b3e5fc'}
LABEL = {'Z1': 'Röhre', 'Z2': 'Gewindeplatte', 'Z3': 'Eisenklotz', 'Z4': 'Einsatz', 'Z5': 'Akku', 'Z6': 'XIAO', 'Z7': 'Antenne', 'Z8': 'untere Spirale',
         'Z9': 'Ring unten', 'Z10': 'Sensorplatine', 'Z11': 'Ring oben', 'Z12': 'obere Spirale', 'Z13': 'Stift', 'Z14': 'Hülse', 'Z15': 'Knopf-Gerüst + Nabe',
         'Z16': 'MPU', 'Z17': 'Litzen', 'Z18': 'GY-273', 'Z19': 'Magnet', 'Z20': 'Puck', 'Z21': 'Schalter', 'Z22': 'Schiebeknopf', 'Z23': 'LED', 'Z24': 'Lichtleiter'}
key = lambda n: n.split('_')[0]
col = lambda n: COL[key(n)]
bb = {n: s.bounding_box() for n, s in P.items()}
zr = lambda keys: (min(bb[n].min.Z for n in P if key(n) in keys), max(bb[n].max.Z for n in P if key(n) in keys))

# Kollisionen (gewollt: Quetschrippen Puck/Gerüst)
EXPECTED = {('Z15', 'Z20')}
coll, expected = [], []
names = list(P)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = bb[names[i]], bb[names[j]]
        if a.max.X < b.min.X or b.max.X < a.min.X or a.max.Y < b.min.Y or b.max.Y < a.min.Y or a.max.Z < b.min.Z or b.max.Z < a.min.Z: continue
        try: v = (P[names[i]] & P[names[j]]).volume
        except Exception: v = 0
        if v > 0.01:
            (expected if (key(names[i]), key(names[j])) in EXPECTED else coll).append((names[i], names[j], round(v, 2)))
print('Kollisionen', coll, 'gewollt', expected, flush=True)

# ------------------------------------------------------------------ Anschläge (Starrkörper Knopf gegen feste Teile)
MOV = ['Z13', 'Z14', 'Z15', 'Z16', 'Z19', 'Z20']
PIV = DZ + 19.5                     # Kipp-/Drehpunkt: Mitte zwischen den Federebenen
SPR_RIM_R = 24.0                    # Spiralen: nur der Teil außerhalb R24 gilt als fest
mov = [(n, s) for n, s in P.items() if key(n) in MOV]
fix = [(n, s) for n, s in P.items() if key(n) not in MOV + ['Z8', 'Z12']]
fix += [(n + '_Rand', P[n] - gz.cyl(SPR_RIM_R, 200, -50)) for n in ('Z8_Spirale_unten', 'Z12_Spirale_oben')]
fbb = [(n, s, s.bounding_box()) for n, s in fix]


def pose_loc(q):
    """q = (x, y, z, rx, ry, rz) in mm / Grad -> Location (Drehung um PIV)."""
    return Pos(q[0], q[1], q[2]) * Pos(0, 0, PIV) * Rot(q[3], q[4], q[5]) * Pos(0, 0, -PIV)


def hit(q):
    L = pose_loc(q)
    for n, m in mov:
        mm = L * m; bm = mm.bounding_box()
        for fn, f, bf in fbb:
            if bm.max.X < bf.min.X or bf.max.X < bm.min.X or bm.max.Y < bf.min.Y or bf.max.Y < bm.min.Y or bm.max.Z < bf.min.Z or bf.max.Z < bm.min.Z: continue
            try: v = (mm & f).volume
            except Exception: v = 0
            if v > 0.005 and not (key(n) == 'Z20' and fn.startswith('Z15')): return (LABEL[key(n)], LABEL[key(fn)])
    return None


AX = [('X', 'mm', .5, 12), ('Y', 'mm', .5, 12), ('Z', 'mm', .5, 10), ('Roll', '°', 1, 25), ('Pitch', '°', 1, 25), ('Yaw', '°', 2, 30)]
STOP = {}
for k, (nm, u, step, smax) in enumerate(AX):
    for sg in (-1, 1):
        q = np.zeros(6); s = 0; h = None
        while s < smax:
            q[k] = sg * (s + step); h = hit(q)
            if h: break
            s += step
        lo, hi = s, s + step
        if h:
            for _ in range(5):
                m = (lo + hi) / 2; q[k] = sg * m
                if hit(q): hi = m
                else: lo = m
        STOP[(nm, sg)] = (round(lo, 2), h)
        print('Anschlag', nm, sg, STOP[(nm, sg)], flush=True)
PULL_SHOW = 3.0 + gz.STEM_EXT   # Ziehen: kein Anschlag; nach Scheibendicke + Überstand verlässt der Stift die untere Nabe
YAW_SHOW = 15.0
def rng(nm, sg):
    s, h = STOP[(nm, sg)]
    if h: return sg * s, True
    return sg * (PULL_SHOW if nm == 'Z' else YAW_SHOW if nm == 'Yaw' else s), False

# ------------------------------------------------------------------ Federn (Balkenmodell wie Steifigkeit_6D)
S_E = 3500.0 / flex.E_; H_SPR = 24.0; ref = (0, 0, H_SPR + 10)
up = flex.spiral_plate(6, 25, 3, gz.SPR_UP[0], gz.SPR_UP[1], gz.SPR_T, H_SPR, 30, ref) * S_E
both = flex.spiral_plate(6, 25, 3, gz.SPR_LO[0], gz.SPR_LO[1], gz.SPR_T, 0, 30, ref) * S_E + up
_u0 = flex.spiral_plate(6, 25, 3, 360, 1.7, 3.0, H_SPR, 30, ref) * S_E; _b0 = flex.spiral_plate(6, 25, 3, 360, 1.7, 3.0, 0, 30, ref) * S_E + _u0
kk = lambda K, i: 1 / np.linalg.inv(K)[i, i]
KB = [kk(both, i) for i in range(6)]; KU_Z = kk(up, 2)
KB0 = [kk(_b0, i) for i in range(6)]; KU_Z0 = kk(_u0, 2)        # Stand R6 (gedruckt) zum Vergleich
PULL_OUT = PULL_SHOW                 # Ziehen: nur obere Feder, Stift gleitet in der unteren Nabe

# ------------------------------------------------------------------ Magnete und Sensoren aus dem Modell
mag_cfg = dict(ms.DEFAULT); mag_cfg['magnet'] = dict(d=ob.MAG_D, h=ob.MAG_H, Br=1.3)
mag_cfg['pivot'] = [0, 0, PIV]
MAG_FLIP = ms.DEFAULT['magnets']['flip']
mags = [(np.array([*ob.polar(ob.MAG_R, a), DZ + ob.MAG_ZC]), ms.moment(mag_cfg['magnet']) * f * np.array([0, 0, 1.0])) for a, f in zip(ob.GY273_ANG, MAG_FLIP)]
SEN = []
for a in ob.GY273_ANG:
    t = math.radians(a)
    pos = ob.local(0.75, 0, a, DZ + ob.Z_SENS).position
    SEN.append((a, np.array([pos.X, pos.Y, pos.Z]), np.array([[-math.sin(t), math.cos(t), 0], [math.cos(t), math.sin(t), 0], [0, 0, 1.0]])))


def read9(q):
    t = np.array(q[:3], float); R = ms.rot(*np.radians(q[3:]))
    piv = np.array([0, 0, PIV])
    out = []
    for a, p, M in SEN:
        B = sum(ms.field(R @ (pm - piv) + piv + t, R @ mv, p) for pm, mv in mags)
        out.append(M @ B)
    return np.concatenate(out)


SWEEP = {}
for k, (nm, u, *_ ) in enumerate(AX):
    lo, _ = rng(nm, -1); hi, _ = rng(nm, 1)
    x = np.linspace(lo, hi, 121); q = np.zeros(6)
    SWEEP[nm] = (x, np.array([read9(np.r_[q[:k], v, q[k + 1:]]) for v in x]))
BMAX = max(np.abs(v[1]).max() for v in SWEEP.values())
BREST = read9(np.zeros(6))
# gemeinsame Eckpunkte (alle Anschläge kombiniert) für das absolute Maximum
corner = 0
for sx in (-1, 1):
    for sz in (-1, 1):
        for st in (-1, 1):
            q = [rng('X', sx)[0] * .7, 0, rng('Z', sz)[0], 0, rng('Pitch', st)[0] * .7, 0]
            corner = max(corner, np.abs(read9(q)).max())
print('Bmax', BMAX, 'Ecken', corner, flush=True)

# ------------------------------------------------------------------ Zeichenhilfen
def fill(ax, s, c, pl, pr, lw=.35):
    """Schnittflächen mit echten Löchern zeichnen (Löcher bleiben durchsichtig)."""
    try: sec = section(s, pl)
    except Exception: return
    for f in sec.faces():
        verts, codes = [], []
        for w, n in [(f.outer_wire(), 240)] + [(w, 120) for w in f.inner_wires()]:
            p = [pr(tuple(v)) for v in w.positions(np.linspace(0, 1, n))]
            verts += p + [p[0]]; codes += [MPath.MOVETO] + [MPath.LINETO] * (len(p) - 1) + [MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), fc=c, ec='k', lw=lw))
def vplane(deg):
    t = math.radians(deg); ux = (math.cos(t), math.sin(t))
    return Plane(origin=(0, 0, 0), x_dir=(ux[0], ux[1], 0), z_dir=(-ux[1], ux[0], 0)), (lambda p: (p[0] * ux[0] + p[1] * ux[1], p[2]))
def hplane(z): return Plane.XY.offset(z), (lambda p: (p[0], p[1]))
def dname(a): return {90: 'HINTEN (USB-C)', 270: 'VORNE'}.get(round(a) % 360, f'{round(a) % 360}°')
ZMAX = max(b.max.Z for b in bb.values())
def sect(ax, deg, title, keys=None, ylim=None):
    pl, pr = vplane(deg)
    for n, s in P.items():
        if keys is None or key(n) in keys: fill(ax, s, col(n), pl, pr)
    ax.set_aspect('equal'); ax.set_xlim(-39, 39); ax.set_ylim(*(ylim or (-3, ZMAX + 3))); ax.grid(alpha=.2); ax.set_title(title, fontsize=10)
    y0 = ax.get_ylim()[0] + 1
    ax.text(-38, y0, '← ' + dname(deg + 180), fontsize=8.5, weight='bold'); ax.text(38, y0, dname(deg) + ' →', fontsize=8.5, weight='bold', ha='right')
def top_labels(ax, y=35.5):
    ax.text(0, y, 'HINTEN (USB-C)', ha='center', fontsize=7.5, weight='bold'); ax.text(0, -y - 3, 'VORNE', ha='center', fontsize=7.5, weight='bold')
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

# ------------------------------------------------------------------ Kennzahlen (für Texte)
Z_KNOB = DZ + ob.Z_KNOB; Z_KNOB_TOP = Z_KNOB + ob.KNOB_H
Z_PUCK0, Z_PUCK1 = zr(['Z20']) if any(key(n) == 'Z20' for n in P) else (Z_KNOB_TOP, Z_KNOB_TOP)
d = lambda a, b: P[a].distance_to(P[b])
D_ANT_BAT = d('Z7_Antenne', 'Z5_Akku_Bauraum'); D_ANT_BLK = d('Z7_Antenne', 'Z3_Eisenklotz_D60x12'); D_ANT_XIAO = d('Z7_Antenne', 'Z6_XIAO')
D_LITZ_XIAO = d('Z17_Litzen', 'Z6_XIAO'); D_LITZ_ANT = d('Z17_Litzen', 'Z7_Antenne'); D_LITZ_BAT = d('Z17_Litzen', 'Z5_Akku_Bauraum')
s_push, h_push = STOP[('Z', -1)]; s_tilt, h_tilt = STOP[('Roll', 1)]; s_x, h_x = STOP[('X', 1)]; s_y, _ = STOP[('Y', 1)]
TILT_DEG = s_tilt
STEM_GAP = bb['Z13_Stift'].min.Z - s_push - bb['Z5_Akku_Bauraum'].max.Z   # Stiftende ganz gedrückt bis Akku
RIB_TXT = '/'.join(f0(a) for a in gz.RIB_ANG)
ANG_TXT = '/'.join(f0(a) for a in ob.GY273_ANG)
EC = [
    ('Gehäuse', f'Röhre Ø{f1(gz.OD)}, innen Ø{f1(2 * gz.R_IN)}, Wand {f1(gz.WALL)}, Höhe {f1(gz.Z_TOP)} bis Kragen. Flache Gewindeplatte {f0(gz.LID_T)} mm, Wand am Gewinde {f1(gz.WALL - gz.THREAD_D)} mm.'),
    ('', f'Klotz Ø{f0(gz.BLOCK_D)} in der Röhre geführt ({f1(gz.R_IN - gz.BLOCK_D / 2)} mm Spiel je Seite). Kragen innen R{f0(gz.COLLAR_RI)}, darunter 45°-Schräge {f0(gz.COLLAR_CH)} mm (druckbar), Einsatz-Auflage mit Schräge.'),
    ('Höhen', f'Knopf-Gerüst Oberkante z {f1(Z_KNOB_TOP)}, Puck z {f1(Z_PUCK0)}–{f1(Z_PUCK1)} (Gesamthöhe {f1(Z_PUCK1)} mm).'),
    ('Lage', f'Vorne = 270°, hinten = 90° (USB-C). Führungsrippen bei {RIB_TXT}° (nur eine Einbaulage).'),
    ('Unterbau', f'Eisenklotz Ø{f0(gz.BLOCK_D)}×{f0(gz.BLOCK_H)} (z {f1(gz.Z_BLOCK)}–{f1(gz.Z_BTOP)}). Akku {f0(gz.BAT[0])}×{f0(gz.BAT[1])}×{f0(gz.BAT[2])} im Kasten, Mitte y {f1(gz.BAT_Y)}.'),
    ('', f'XIAO neben dem Akku, hinten an der Wand (z {f1(gz.Z_ANT)}), USB-C {f0(gz.USB_W)}×{f0(gz.USB_H)} nach hinten. Antenne {f1(gz.ANT_L)}×{f1(gz.ANT_H)} bei {f0(gz.ANT_A0)}–{f0(gz.ANT_A1)}°.'),
    ('Bedienung', f'Ein/Aus-Schiebeschalter (SS-12D00G3) bei {f0(gz.SW_ANG)}°, LED 3 mm mit Lichtleiter Ø3 bei {f0(gz.LED_ANG)}°, beide hinten rechts neben USB-C, z {f0(gz.SW_Z)}.'),
    ('Federn', f'Unten 3 Arme {f0(gz.SPR_LO[0])}°, {f1(gz.SPR_LO[1])}×{f0(gz.SPR_T)} (z {f1(gz.Z_SPR0)}); oben {f0(gz.SPR_UP[0])}°, {f1(gz.SPR_UP[1])}×{f0(gz.SPR_T)} (z {f1(DZ + 30)}); Abstand {f0(H_SPR)} mm. Gegenüber R6: Schieben {KB0[0] / KB[0]:.1f}×, Drehen {KB0[5] / KB[5]:.1f}×, Heben {KU_Z0 / KU_Z:.1f}×, Drücken {KB0[2] / KB[2]:.1f}×, Kippen {KB0[3] / KB[3]:.1f}× weicher.'),
    ('Sensoren', f'3× GY-273 (QMC5883L) auf R{f1(ob.GY273_R)} bei {ANG_TXT}°, Chip z {f1(DZ + ob.Z_SENS)}. Platine Ø{f0(ob.PCB_OD)}/Ø{f0(ob.CARRIER_ID)}.'),
    ('Magnete', f'3× Ø{f0(ob.MAG_D)}×{f1(ob.MAG_H)} axial auf R{f0(ob.MAG_R)} über den Sensoren, z {f1(DZ + ob.MAG_ZC)} (Abstand {f1(ob.MAG_ZC - ob.Z_SENS)} mm).'),
    ('Knauf', f'Puck mit 1× M3×8 Messing von unten bei {f0(ob.PUCK_ANG)}°/R{f0(ob.PUCK_R)}, Nase in Nut; Madenschraube M2×4 Messing in der Nabe bei 90° (vor dem Puck über den Kragen anziehen).'),
    ('Platte', f'Gewindeplatte {f0(gz.LID_T)} mm: Münzschlitz {f0(gz.COIN_SLOT[0])}×{f1(gz.COIN_SLOT[1])}×{f0(gz.COIN_SLOT[2])} außen, innen 3 Brückenfedern mit Noppe {f1(gz.LID_BUMP)} mm (Vorspannung, danach Anschlag). Gewinde stützfrei: Steigung {f0(gz.THR_P)}, Gangtiefe 0,75, Flanken über 45°, Luft 0,15 radial.'),
    ('Anschläge', f'Drücken {f1(s_push)} mm ({h_push[0]} auf {h_push[1]}). Kippen ±{f1(TILT_DEG)}° ({STOP[("Roll", 1)][1][0]} auf {STOP[("Roll", 1)][1][1]}).'),
    ('', f'Seitlich ±{f1(s_x)} mm (X) / ±{f1(s_y)} mm (Y): {h_x[0]} an {h_x[1]}. Drehen (Yaw) und Ziehen: kein fester Anschlag.'),
    ('Ziehen', f'Nur obere Feder ({KU_Z:.2f} N/mm), kein Flansch, kein fester Anschlag. Nach {f0(PULL_OUT)} mm verlässt der Stift die untere Nabe.'),
    ('Stift', f'Ragt {f0(gz.STEM_EXT)} mm unter die untere Spirale. Ganz gedrückt {f1(STEM_GAP)} mm Luft zum Akku, Litzenschlitz {f1(gz.WIRE_SLOT_W)}×{f1(gz.WIRE_SLOT_H)} nach hinten.'),
    ('Magnetfeld', f'max. {BMAX:.1f} G je Achse über alle Einzelachsen, {corner:.1f} G in kombinierten Ecklagen (Messbereich ±8 G). Ohne Eisenklotz und Erdfeld gerechnet.'),
    ('Prüfung', ('Kollisionsprüfung aller Teile: keine Überschneidung' if not coll else f'KOLLISIONEN: {coll}') + (f' (Quetschrippen Puck/Gerüst {expected[0][2]} mm³ gewollt).' if expected else '.')),
]
# ------------------------------------------------------------------ Seite 1: Deckblatt + Eckdaten
fig = new(f'Galaxy6D – Gesamtdoku Röhren-Konzept {VERSION}', 'Ein Stand für alles: Bilder, Anschläge, Feder- und Sensorkennlinien werden bei jedem Lauf aus demselben CAD-Modell gerechnet '
          '(gehaeuse_zylinder.py, oberteil.py, Puck-STEP).\nz = Höhe ab Unterkante Röhre. Blick von oben: hinten (USB-C) oben im Bild.')
y = .84
for t, txt in EC:
    fig.text(.04, y, t, fontsize=9.5, weight='bold'); fig.text(.15, y, txt, fontsize=9); y -= .031
fig.text(.04, y - .02, 'Inhalt', fontsize=10, weight='bold')
TOC = ['2 Gesamtschnitte', '3 Draufsichten Unterbau und Platte', '4 Kabelweg Sensorplatine', '5 Antenne', '6 Sensorebene', '7 Knopf, MPU, Magnete, Puck',
       '8 Explosion in Montagereihenfolge', '9 Alle Ebenen von oben', '10 Anschläge', '11 Federkennlinien', '12 Sensorkennlinien Translation', '13 Sensorkennlinien Drehung', '14 Knauf (Puck)', '15 Schalter und LED', '16 Außenansichten', '17 Rückansicht mit Maßen', f'18–{17 + len(gz.PRINT) + 1} Teileansichten']
for i, t in enumerate(TOC): fig.text(.15 + (i // 6) * .25, y - .02 - (i % 6) * .028, t, fontsize=9)

# ------------------------------------------------------------------ Seite 2: Gesamtschnitte
fig = new('2  Gesamtschnitte', f'Außen nur Röhre und Gewindeplatte. Alle Teile von unten eingeschoben, die Platte spannt über den Klotz den Stapel gegen den Kragen. XIAO neben dem Akku. '
          f'Knopf-Gerüst {f1(s_push)} mm über der oberen Spirale (= Druckweg).')
a = fig.add_axes([.04, .05, .45, .84]); b = fig.add_axes([.52, .05, .45, .84])
sect(a, 90, 'Schnitt vorne/hinten (270°/90°)'); sect(b, 0, f'Schnitt 180°/0°: Führungsrippe bei 0°')
for n, z in [('Z2', 1.5), ('Z3', 8.5), ('Z5', 19.5), ('Z8', gz.Z_SPR0 + 1.5), ('Z10', DZ + ob.Z_CARRIER + .8), ('Z11', DZ + 22), ('Z12', DZ + 31.5), ('Z15', Z_KNOB + 4), ('Z20', Z_PUCK1 - 3)]:
    a.text(-38.5, z, LABEL[n], fontsize=6.5, va='center', bbox=dict(fc='w', ec='none', alpha=.75, pad=.4))
a.annotate('USB-C', (34, gz.Z_ANT + 2), (22, 8), fontsize=7, arrowprops=dict(arrowstyle='->', lw=.6))
a.annotate('XIAO', (5, gz.Z_ANT + 1), (8, 30), fontsize=7, arrowprops=dict(arrowstyle='->', lw=.6))
b.annotate('Rippe', (33.5, 40), (20, 30), fontsize=7, arrowprops=dict(arrowstyle='->', lw=.6))

# ------------------------------------------------------------------ Seite 3: Draufsichten
fig = new('3  Draufsichten Unterbau und Platte', f'Akku im Kasten, XIAO hinten an der Wand (USB-C nach hinten), Antenne in der Nut der Einsatzwand bei {f0(gz.ANT_A0)}–{f0(gz.ANT_A1)}°. '
          f'Rippen bei {RIB_TXT}°, Nuten in allen Einlegeteilen.')
for i, (z, t) in enumerate([(gz.Z_ANT + 1.5, f'Akku/XIAO-Ebene (z {f1(gz.Z_ANT + 1.5)})'), (gz.Z_LIP - .3, f'Oberkante Akkukasten (z {f1(gz.Z_LIP - .3)})'), (1.0, 'Gewindeplatte (z 1, von oben)')]):
    ax = fig.add_axes([.02 + i * .33, .08, .31, .8]); plan(ax, z); ax.set_title(t, fontsize=10); top_labels(ax); ax.set_xticks([]); ax.set_yticks([])
    if i == 0:
        ax.text(-36, -36, f'Antenne bei {f0(gz.ANT_A0)}–{f0(gz.ANT_A1)}°', fontsize=7, color='#ef6c00')

# ------------------------------------------------------------------ Seite 4: Kabelweg
fig = new('4  Kabelweg Sensorplatine', f'Litzenbündel Ø{f1(ob.CABLE_IN_D)} (VCC, GND, SDA, SCL1–3) bei {f0(ob.CABLE_IN_ANG)}°, R{f1(ob.CABLE_IN_R)}: von der Platinenunterseite senkrecht durch die Aussparungen '
          f'in Ring unten und unterer Spirale bis über den Akkukasten, dann zum XIAO.\nAbstände: XIAO {f1(D_LITZ_XIAO)} mm, Antenne {f1(D_LITZ_ANT)} mm, Akku {f1(D_LITZ_BAT)} mm. Kein Kanal in der Wand.')
a = fig.add_axes([.03, .05, .45, .84]); sect(a, ob.CABLE_IN_ANG, f'Schnitt {f0(ob.CABLE_IN_ANG + 180)}°/{f0(ob.CABLE_IN_ANG)}° durch das Bündel (pink)', ylim=(-3, Z_KNOB + 2))
b = fig.add_axes([.52, .05, .45, .84]); plan(b, gz.Z_SPR0 + 1.5); top_labels(b)
x, y = ob.polar(ob.CABLE_IN_R, ob.CABLE_IN_ANG); b.add_patch(Circle((x, y), ob.CABLE_IN_D / 2, fc='#e91e63', ec='k', zorder=5))
fill(b, P['Z6_XIAO'], '#00897b', *hplane(gz.Z_ANT + .6)); b.text(0, 22, 'XIAO (darunter)', ha='center', fontsize=7, color='#004d40')
b.annotate('Litzen', (x, y), (x - 12, y + 10), fontsize=8, arrowprops=dict(arrowstyle='->', lw=.6))
b.set_title(f'Draufsicht untere Spirale (z {f1(gz.Z_SPR0 + 1.5)})', fontsize=10)

# ------------------------------------------------------------------ Seite 5: Antenne
fig = new('5  Antenne', f'Folienantenne {f1(gz.ANT_L)}×{f1(gz.ANT_H)} in der Nut der Einsatzwand auf R{f1(gz.ANT_R)}, {f0(gz.ANT_A0)}–{f0(gz.ANT_A1)}° (Mitte {f0(gz.ANT_MID)}°), z {f1(gz.Z_ANTENNA)}–{f1(gz.Z_ANTENNA + gz.ANT_H)}.\n'
          f'Abstände: Akku {f1(D_ANT_BAT)} mm, Eisenklotz {f1(D_ANT_BLK)} mm, XIAO {f1(D_ANT_XIAO)} mm. Außen nur Kunststoff (Röhre {f1(gz.WALL)} mm).')
a = fig.add_axes([.03, .06, .45, .83]); plan(a, gz.Z_ANTENNA + 4); top_labels(a); a.set_title(f'Draufsicht z {f1(gz.Z_ANTENNA + 4)}', fontsize=10)
b = fig.add_axes([.52, .06, .45, .83]); sect(b, gz.ANT_MID, f'Schnitt {f0((gz.ANT_MID + 180) % 360)}°/{f0(gz.ANT_MID)}° (Antennenmitte)', ylim=(-3, gz.Z_SPR0 + 12))

# ------------------------------------------------------------------ Seite 6: Sensorebene
zz = DZ + ob.Z_SPLIT + .8
fig = new('6  Sensorebene', f'Platine liegt in der Stufe von Ring unten (z {f1(DZ + ob.Z_CARRIER)}–{f1(DZ + ob.Z_SPLIT)}) und wird vom Ring oben geklemmt. '
          f'Module in Einzeltaschen. Magnete (rot gestrichelt) genau über den Chips, {f1(ob.MAG_ZC - ob.Z_SENS)} mm höher.')
a = fig.add_axes([.03, .06, .45, .83]); sect(a, 90, 'Schnitt 270°/90° (Ausschnitt)', ylim=(gz.Z_SPR0 - 3, Z_PUCK1 + 2))
b = fig.add_axes([.52, .06, .45, .83]); plan(b, zz, keys=['Z1', 'Z11']); fill(b, P['Z10_Sensorplatine'], '#2e7d32', *hplane(DZ + ob.Z_CARRIER + .8))
plan(b, zz, keys=['Z13', 'Z18'])
for a_, p, M in SEN:
    mx, my = ob.polar(ob.MAG_R, a_); b.add_patch(Circle((mx, my), ob.MAG_D / 2, fc='none', ec='#c62828', ls='--', lw=1.2, zorder=6))
    b.plot(p[0], p[1], 'w+', ms=8, zorder=7)
    b.annotate('', (p[0] + 5 * M[0, 0], p[1] + 5 * M[0, 1]), (p[0], p[1]), arrowprops=dict(arrowstyle='->', color='y', lw=1.2), zorder=8)
    b.annotate('', (p[0] + 5 * M[1, 0], p[1] + 5 * M[1, 1]), (p[0], p[1]), arrowprops=dict(arrowstyle='->', color='c', lw=1.2), zorder=8)
    b.text(p[0] * .62, p[1] * .62, f'S{a_}', ha='center', va='center', fontsize=8, weight='bold')
x, y = ob.polar(ob.CABLE_IN_R, ob.CABLE_IN_ANG); b.add_patch(Circle((x, y), ob.CABLE_IN_D / 2, fc='#e91e63', ec='k', zorder=5))
top_labels(b); b.set_title(f'Draufsicht Sensorebene z {f1(zz)}. Pfeile: Sensorachse x (gelb, tangential), y (cyan, radial)', fontsize=9)

# ------------------------------------------------------------------ Seite 7: Knopf
fig = new('7  Knopf, MPU, Magnete, Puck', f'Knopf-Gerüst Ø{f0(ob.KNOB_D)}×{f0(ob.KNOB_H)} (z {f1(Z_KNOB)}–{f1(Z_KNOB_TOP)}), MPU GY-521 in Tasche oben, Litzen durch den Stift Ø{f1(ob.BORE)}. '
          f'Magnete von oben eingeklebt. Puck mit einer M3 von unten bei {f0(ob.PUCK_ANG)}°, Nase in der Nut.')
a = fig.add_axes([.03, .06, .45, .83]); plan(a, Z_KNOB_TOP - 1, keys=['Z15', 'Z16', 'Z19'])
g = P['Z16_GY521']; fill(a, g, '#6a1b9a', *hplane((bb['Z16_GY521'].min.Z + bb['Z16_GY521'].max.Z) / 2))
for a_ in ob.GY273_ANG:
    c = [ob.local(u, v, a_, 0).position for u, v in ((-9.25, -6.75), (9.25, -6.75), (9.25, 6.75), (-9.25, 6.75))]
    a.add_patch(MPoly([(p.X, p.Y) for p in c], closed=True, fill=False, ec='#283593', ls='--', lw=1.2))
    mx, my = ob.polar(ob.MAG_R, a_); a.add_patch(Circle((mx, my), ob.MAG_D / 2, fc='#c62828', ec='k', zorder=5))
px, py = ob.polar(ob.PUCK_R, ob.PUCK_ANG); a.add_patch(Circle((px, py), ob.PUCK_SCREW_D / 2, fc='none', ec='k', lw=1.2)); a.text(px + 3, py, 'M3', fontsize=7, va='center')
a.add_patch(Circle((0, 0), gz.R_OUT, fill=False, ec='#999', ls=':')); top_labels(a)
a.set_title(f'Draufsicht Gerüst (z {f1(Z_KNOB_TOP - 1)}), Sensoren gestrichelt, Röhre punktiert', fontsize=9)
b = fig.add_axes([.52, .06, .45, .83]); sect(b, ob.PUCK_ANG, f'Schnitt durch die Puck-Schraube ({f0(ob.PUCK_ANG)}°)', ylim=(DZ + 28, Z_PUCK1 + 3))

# ------------------------------------------------------------------ Seite 8: Explosion
ORDER = [('1 Röhre (kopfüber)', ['Z1']), ('2 obere Spirale', ['Z12']), ('3 Ring oben', ['Z11']), ('4 Sensorplatine + 3× GY-273 + Litzen', ['Z10', 'Z18', 'Z17']), ('5 Ring unten', ['Z9']),
         ('6 Stift (von unten)', ['Z13']), ('7 untere Spirale', ['Z8']), ('8 Einsatz + XIAO + Antenne + Schalter + LED', ['Z4', 'Z6', 'Z7', 'Z21', 'Z23']), ('9 Akku', ['Z5']), ('10 Eisenklotz', ['Z3']),
         ('11 Gewindeplatte', ['Z2']), ('12 Knopf-Gerüst mit Nabe, MPU, Magnete (von oben)', ['Z15', 'Z16', 'Z19']), ('13 Puck, M3 von unten', ['Z20']), ('14 Lichtleiter (von außen)', ['Z24'])]
fig = new('8  Explosion in Montagereihenfolge', 'Röhre kopfüber hinlegen, Schiebeknopf von innen in die Wandtasche legen (Schalter und Knopf auf AUS), 2–11 der Reihe nach von unten einschieben (Rippen in die Nuten; untere Spirale über das Stiftende schieben), Platte einschrauben. Umdrehen, 12 aufsetzen '
          '(Madenschraube), 13 Puck aufstecken und mit der M3 verschrauben, 14 Lichtleiter eindrücken.', size=(8.27, 11.69))
ax = fig.add_axes([.02, .02, .96, .86]); pl, pr = vplane(90); top = -1e9; gap = 4
order_z = [ORDER[i] for i in (10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11, 12)]   # 14 (Schiebeknopf, Lichtleiter) siehe Seite 15
for lab, keys in order_z:
    z0, z1 = zr(keys)
    if keys == ['Z1']: z0, z1 = 0, gz.Z_TOP
    off = max(0, top + gap - z0)
    for n, s in P.items():
        if key(n) in keys: fill(ax, s, col(n), pl, lambda p, o=off: (pr(p)[0], pr(p)[1] + o))
    ax.text(40, (z0 + z1) / 2 + off, f'{lab}\nz {f1(z0)}–{f1(z1)}', fontsize=7.5, va='center'); top = z1 + off
ax.set_aspect('equal'); ax.set_xlim(-38, 100); ax.set_ylim(-3, top + 3); ax.axis('off')
ax.text(-37, -2, '← VORNE', fontsize=8, weight='bold'); ax.text(37, -2, 'HINTEN →', fontsize=8, weight='bold', ha='right')

# ------------------------------------------------------------------ Seite 9: Ebenen
LAY = [('Gewindeplatte', ['Z2'], 1.0), ('Eisenklotz', ['Z3'], 8.5), ('Akku/XIAO/Antenne', ['Z4', 'Z5', 'Z6', 'Z7', 'Z1'], gz.Z_ANT + 1.5), ('Akkukasten oben', ['Z4', 'Z5', 'Z7', 'Z1', 'Z17'], gz.Z_LIP - .3),
       ('untere Spirale', ['Z8', 'Z13', 'Z17', 'Z1'], gz.Z_SPR0 + 1.5), ('Ring unten', ['Z9', 'Z13', 'Z17', 'Z1'], DZ + ob.Z_SPACER0 + 2), ('Sensorplatine', ['Z10', 'Z9', 'Z13', 'Z1'], DZ + ob.Z_CARRIER + .8),
       ('GY-273 + Ring oben', ['Z18', 'Z11', 'Z13', 'Z1'], zz), ('Ring oben', ['Z11', 'Z13', 'Z1'], DZ + 25), ('obere Spirale', ['Z12', 'Z13', 'Z1'], DZ + 31.5), ('Kragen + Nabe', ['Z1', 'Z15', 'Z13'], gz.Z_TOP - 1),
       ('Knopf-Gerüst unten', ['Z15', 'Z13'], Z_KNOB + 2), ('Gerüst + Magnete', ['Z20', 'Z15', 'Z19'], DZ + ob.MAG_ZC + .37), ('MPU + Puck', ['Z20', 'Z15', 'Z16'], bb['Z16_GY521'].min.Z + .53),
       ('Puck oben', ['Z20'], Z_PUCK1 - 2)]
fig = new('9  Alle Ebenen von oben', 'Waagerechte Schnitte durch das montierte Gerät, von unten nach oben. Hinten (USB-C) oben im Bild.', size=(11.69, 9.5))
for i, (t, keys, z) in enumerate(LAY):
    ax = fig.add_axes([.01 + (i % 5) * .198, .64 - (i // 5) * .305, .19, .25]); plan(ax, z, keys, lim=37)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'{t}\nz {f1(z)}', fontsize=7.5); ax.text(0, -39, 'vorne', ha='center', fontsize=6); ax.text(0, 33.5, 'hinten', ha='center', fontsize=6)

# ------------------------------------------------------------------ Seite 10: Anschläge
fig = new('10  Anschläge', f'Knopf als starrer Körper (Stift, Hülse, Gerüst, MPU, Magnete, Puck) gegen alle festen Teile; Drehung um z {f1(PIV)} (Mitte zwischen den Federn). '
          f'Von den Spiralen zählt nur der Teil außerhalb R{f0(SPR_RIM_R)} als fest.')
rows = []
for nm, u, *_ in AX:
    for sg in (-1, 1):
        s, h = STOP[(nm, sg)]
        lab = {('Z', -1): 'Drücken', ('Z', 1): 'Ziehen'}.get((nm, sg), f'{nm} {"−" if sg < 0 else "+"}')
        rows.append([lab, (f'{f1(s)} {u}' if h else f'kein (≥ {f1(s)} {u} geprüft)'), (f'{h[0]} an {h[1]}' if h else (f'nur obere Feder, Stift nach {f0(PULL_OUT)} mm aus der unteren Nabe' if nm == 'Z' else '–'))])
ax = fig.add_axes([.05, .38, .9, .5]); ax.axis('off')
tb = ax.table(cellText=rows, colLabels=['Richtung', 'Anschlag', 'berührt'], loc='upper left', colWidths=[.2, .25, .55]); tb.auto_set_font_size(False); tb.set_fontsize(9.5); tb.scale(1, 1.45)
fig.text(.05, .3, f'Hinweis: Der Kragen (innen R{f0(gz.COLLAR_RI)}) steht {f0(gz.COLLAR_T)} mm über der oberen Spirale. Beim Kippen setzt das Gerüst deshalb schon bei {f1(TILT_DEG)}° auf dem Kragen auf '
         f'(auf der Spirale wären es ca. {math.degrees(math.atan(s_push / (ob.KNOB_D / 2))):.0f}°).\nAb ca. {f0(s_push - gz.COLLAR_T)} mm Drücken taucht das Gerüst in den Kragen ein, '
         f'seitlich bleiben dann {f0(gz.COLLAR_RI - ob.KNOB_D / 2)} mm. Der Puckrand liegt 0,5 mm über dem Kragen, wenn ganz gedrückt ist. Ganz gedrückt und zusätzlich über etwa 6° gekippt, kann er den Kragen um bis zu 0,3 mm vor dem Gerüst berühren. Das ist nur eine Ecklage und stört die Funktion nicht.', fontsize=9.5, va='top', linespacing=1.5)

# ------------------------------------------------------------------ Seite 11: Federkennlinien
fig = new('11  Federkennlinien', f'Balkenmodell, PLA E = 3,5 GPa (±30 %). Grau gestrichelt: gedruckter Stand R6. Gestrichelt: Anschläge aus Seite 10. Ziehen: nur obere Feder, kein Anschlag; '
          f'rote Linie: hier verlässt der Stift die untere Nabe.')
for i, (nm, u, *_ ) in enumerate(AX):
    ax = fig.add_axes([.06 + (i % 3) * .32, .53 - (i // 3) * .45, .26, .33])
    lo, slo = rng(nm, -1); hi, shi = rng(nm, 1)
    x = np.linspace(lo, hi, 300)
    if nm == 'Z':
        y = np.where(x < 0, KB[2] * x, KU_Z * x)
        ax.axvline(PULL_OUT, color='#c62828', ls=':', lw=1)
        ax.text(.02, .97, f'Drücken {KB[2]:.2f} N/mm (beide Federn)\nZiehen {KU_Z:.2f} N/mm (nur oben)', transform=ax.transAxes, va='top', fontsize=7.5, color='#2e7d32')
    elif u == 'mm':
        y = KB[i] * x; ax.text(.02, .97, f'{KB[i]:.2f} N/mm', transform=ax.transAxes, va='top', fontsize=8, color='#2e7d32')
    else:
        y = KB[i] * np.radians(x); ax.text(.02, .97, f'{KB[i] * math.pi / 180:.1f} Nmm/°', transform=ax.transAxes, va='top', fontsize=8, color='#2e7d32')
    y0 = np.where(x < 0, KB0[2] * x, KU_Z0 * x) if nm == 'Z' else KB0[i] * (x if u == 'mm' else np.radians(x))
    ax.plot(x, y0, color='#9e9e9e', lw=1.2, ls='--', label='R6 (gedruckt)')
    ax.plot(x, y, color='#2e7d32', lw=2, label=VERSION); ax.legend(fontsize=7, loc='lower right')
    for v, s in ((lo, slo), (hi, shi)):
        if s: ax.axvline(v, color='k', ls='--', lw=1)
    ax.axhline(0, color='#999', lw=.6); ax.axvline(0, color='#999', lw=.6); ax.grid(alpha=.3)
    ax.set_title(f'{nm} ({"Kraft über Weg" if u == "mm" else "Moment über Winkel"})', fontsize=10)
    ax.set_xlabel('Weg [mm]' if u == 'mm' else 'Winkel [°]', fontsize=8); ax.set_ylabel('Kraft [N]' if u == 'mm' else 'Moment [Nmm]', fontsize=8); ax.tick_params(labelsize=7)

# ------------------------------------------------------------------ Seiten 12/13: Sensorkennlinien
SCOL = ['#1565c0', '#2e7d32', '#c62828']; LS = {'x': '-', 'y': '--', 'z': ':'}
for pg, idx in ((12, (0, 1, 2)), (13, (3, 4, 5))):
    fig = new(f'{pg}  Sensorkennlinien {"Translation" if pg == 12 else "Drehung"}',
              f'Alle 9 Messwerte (3 Sensoren × Bx/By/Bz im Sensor-System: x tangential, y radial nach außen, z nach oben) über eine Achse von Anschlag zu Anschlag, die anderen Achsen in Ruhe.\n'
              f'Dipolmodell (magnetsim.py), Magnete Ø{f0(ob.MAG_D)}×{f1(ob.MAG_H)} Br 1,3 T axial, Polung {MAG_FLIP}. Eisenklotz und Erdfeld (ca. 0,5 G) NICHT mitgerechnet. Grau: Messbereich ±8 G.')
    for j, k in enumerate(idx):
        nm, u, *_ = AX[k]; x, B = SWEEP[nm]
        ax = fig.add_axes([.06 + j * .32, .3, .27, .55])
        for si in range(3):
            for ci, c in enumerate('xyz'):
                ax.plot(x, B[:, 3 * si + ci], color=SCOL[si], ls=LS[c], lw=1.4, label=f'S{ob.GY273_ANG[si]} B{c}')
        for v in (-8, 8): ax.axhline(v, color='#888', lw=2, alpha=.5)
        ax.axvline(0, color='#bbb', lw=.6); ax.grid(alpha=.3); ax.set_ylim(-9, 9)
        lo, slo = rng(nm, -1); hi, shi = rng(nm, 1)
        ax.set_title(f'{nm}: {f1(lo)} … {f1(hi)} {u}' + ('' if (slo and shi) else ' (ohne festen Anschlag: Ende gewählt)'), fontsize=9)
        ax.set_xlabel('Weg [mm]' if u == 'mm' else 'Winkel [°]', fontsize=8); ax.set_ylabel('B [G]', fontsize=8); ax.tick_params(labelsize=7)
        if j == 0: ax.legend(fontsize=6.5, ncol=3, loc='upper left', bbox_to_anchor=(0, -.13))
        mx = np.abs(B).max(); sens = np.abs(np.gradient(B, x, axis=0)[len(x) // 2]).max() if (lo < 0 < hi) else 0
        ax.text(.98, .03, f'max |B| {mx:.2f} G\nstärkste Steigung in Ruhe\n{sens:.3f} G/{u}', transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5, bbox=dict(fc='w', ec='#ccc'))
    fig.text(.42, .14, f'Ruhelage: ' + ', '.join(f'S{a}: ({BREST[3*i]:+.2f}, {BREST[3*i+1]:+.2f}, {BREST[3*i+2]:+.2f}) G' for i, a in enumerate(ob.GY273_ANG)), fontsize=8.5)
    fig.text(.42, .1, f'Größter Wert aller Einzelachsen {BMAX:.2f} G, in kombinierten Ecklagen {corner:.2f} G (Bereich ±8 G).', fontsize=8.5)

# ------------------------------------------------------------------ Seite 14: Knauf
PM = '/mnt/project-files/mechanik/knauf/puck/puck_flach_montage.png'
fig = new('14  Knauf (Puck)', f'Puck Ø{f1(bb["Z20_Puck"].max.X * 2) if "Z20_Puck" in bb else "?"} über dem Knopf-Gerüst, stabile Passung mit Quetschrippen und Nase in der Nut bei {f0(ob.PUCK_ANG)}°. '
          f'Eine M3×8 Messing von unten (Einschmelzmutter M3 im Puck). Madenschraube M2×4 Messing sichert das Gerüst auf dem Stift.')
if os.path.exists(PM):
    ax = fig.add_axes([.02, .03, .96, .88]); ax.imshow(mpimg.imread(PM)); ax.axis('off')

# ------------------------------------------------------------------ Seite 15: Schalter und LED
fig = new('15  Schalter und LED', f'Aus dem Schaltplan: J4 „BAT2ESP“ = Schalter zwischen Akku und XIAO, J5 „LED_“ an D1. Schalter und LED sitzen in Haltern am Einsatz. Der Schiebeknopf wird vorher von innen in die Wandtasche gelegt '
          f'(Flansch innen hält ihn, außen in einer Mulde {f1(gz.SW_MULDE[0])} mm tief, steht nicht vor); beim Einschieben des Einsatzes läuft der Hebel durch eine Nut von unten in die Gabel des Knopfs '
          f'(Schalter und Knopf vorher beide auf AUS). Weg {f0(gz.SW_TRAVEL)} mm. Lichtleiter Ø3 (Acrylstab, {f1(gz.WALL)} mm) zuletzt von außen eindrücken. '
          f'Annahme: Schalter SS-12D00G3, LED 3 mm – Maße am echten Teil prüfen.')
a = fig.add_axes([.03, .06, .45, .83]); plan(a, gz.SW_Z); top_labels(a); a.set_xlim(-5, 38); a.set_ylim(0, 38)
for ang, t in ((gz.SW_ANG, 'Schalter'), (gz.LED_ANG, 'LED')):
    x, y = ob.polar(gz.R_OUT + 3, ang); a.text(x, y, t, fontsize=8, ha='left')
a.set_title(f'Draufsicht z {f1(gz.SW_Z)} (hinten rechts)', fontsize=10)
b = fig.add_axes([.52, .06, .45, .83]); sect(b, gz.SW_ANG, f'Schnitt durch den Schalter ({f0(gz.SW_ANG)}°)', ylim=(gz.Z_BTOP - 4, gz.Z_SPR0 + 2)); b.set_xlim(10, 40)

# ------------------------------------------------------------------ Seite 16: Außenansichten
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
OUTER = [n for n in P if key(n) in ('Z1', 'Z2', 'Z20', 'Z22', 'Z24', 'Z15')]
TRI = []
for n in OUTER:
    vs, fs = P[n].tessellate(0.15, 0.4)
    V = np.array([[v.X, v.Y, v.Z] for v in vs]); TRI.append((V[np.array(fs)], col(n)))
ALLT = np.concatenate([T for T, c in TRI]); ALLC = sum([[c] * len(T) for T, c in TRI], [])
fig = new('16  Außenansichten', f'Komplettes Gerät in voller Höhe (z 0 bis {f1(ZMAX)}), Ø{f1(gz.OD)}. Hinten: USB-C-Durchbruch {f0(gz.USB_W)}×{f0(gz.USB_H)} (Mitte z {f1(gz.Z_USB)}), '
          f'gestrichelt die größte Steckerhülle nach USB-C-Norm 12,35×6,5; Schalter-Mulde {f0(gz.SW_MULDE[1])}×{f0(gz.SW_MULDE[2])} und Lichtleiter Ø{f0(gz.LED_D)} rechts daneben.', size=(11.69, 9.5))
VIEWS = [('vorne', 0, 270), ('hinten', 0, 90), ('links', 0, 180), ('rechts', 0, 0), ('oben', 90, 270), ('unten', -90, 270)]
for i, (t, el, az) in enumerate(VIEWS):
    ax = fig.add_axes([.01 + (i % 3) * .33, .48 - (i // 3) * .45, .32, .42], projection='3d', proj_type='ortho')
    ax.add_collection3d(Poly3DCollection(ALLT, facecolors=ALLC, linewidths=0, shade=True, lightsource=matplotlib.colors.LightSource(az + 30, 40)))
    ax.set_xlim(-37, 37); ax.set_ylim(-37, 37); ax.set_zlim(ZMAX / 2 - 37, ZMAX / 2 + 37); ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=el, azim=az); ax.set_axis_off(); ax.set_title(t, fontsize=11, weight='bold')
    if t == 'hinten':                                                   # Maße USB-C (Blick von hinten: +x nach links)
        for (w, h, ls, lab) in ((gz.USB_W, gz.USB_H, '-', f'{f0(gz.USB_W)}×{f0(gz.USB_H)}'), (12.35, 6.5, '--', 'Hülle 12,35×6,5')):
            xs = np.array([-w / 2, w / 2, w / 2, -w / 2, -w / 2]); zs = gz.Z_USB + np.array([-h / 2, -h / 2, h / 2, h / 2, -h / 2])
            ax.plot(xs, np.full(5, gz.R_OUT + 1), zs, color='k', ls=ls, lw=1)
        ax.text(0, gz.R_OUT + 1, gz.Z_USB - gz.USB_H / 2 - 4, f'USB-C {f0(gz.USB_W)}×{f0(gz.USB_H)}\nHülle max. 12,35×6,5', fontsize=7, ha='center')

# ------------------------------------------------------------------ Seite 17: Rückansicht mit Maßen
from matplotlib.patches import Rectangle, Ellipse
fig = new('17  Rückansicht mit Maßen (USB-C, Schalter, LED)', f'Blick von hinten (90°), Maße in mm aus dem Modell. Die Steckerhülle (max. 12,35×6,5 nach USB-C-Norm) passt mit '
          f'{f1((gz.USB_W - 12.35) / 2)} mm seitlich und {f1((gz.USB_H - 6.5) / 2)} mm oben/unten Luft durch die ganze Wand; das Metall steckt {f1(6.65)} mm tief, die Buchse liegt {f1(gz.R_OUT - gz.XIAO_Y1 - 1.2)} mm hinter der Außenfläche.')
ax = fig.add_axes([.06, .06, .88, .82]); ax.set_aspect('equal')
ax.add_patch(Rectangle((-gz.R_OUT, 0), 2 * gz.R_OUT, gz.Z_TOP, fc='#cfd8dc', ec='k'))
pb = bb['Z20_Puck'] if 'Z20_Puck' in bb else None
if pb: ax.add_patch(Rectangle((pb.min.X, pb.min.Z), pb.max.X - pb.min.X, pb.max.Z - pb.min.Z, fc='#d1c4e9', ec='k'))
ax.add_patch(Rectangle((-ob.KNOB_D / 2, Z_KNOB), ob.KNOB_D, min(ob.KNOB_H, (pb.min.Z - Z_KNOB) if pb else ob.KNOB_H), fc='#bbdefb', ec='k'))
ax.add_patch(Rectangle((-gz.USB_W / 2, gz.Z_USB - gz.USB_H / 2), gz.USB_W, gz.USB_H, fc='#37474f', ec='k'))
ax.add_patch(Rectangle((-12.35 / 2, gz.Z_USB - 3.25), 12.35, 6.5, fill=False, ec='#ff5252', ls='--', lw=1.2))
ax.add_patch(Rectangle((-8.94 / 2, gz.Z_USB - 1.6), 8.94, 3.2, fc='#9e9e9e', ec='k', lw=.5))
xs = -gz.R_OUT * math.cos(math.radians(gz.SW_ANG)); ws = gz.SW_MULDE[1] * math.sin(math.radians(gz.SW_ANG))
ax.add_patch(Rectangle((xs - ws / 2, gz.SW_Z - gz.SW_MULDE[2] / 2), ws, gz.SW_MULDE[2], fc='#90a4ae', ec='k'))
ax.add_patch(Rectangle((xs - gz.SW_KNOB_STEM[0] * math.sin(math.radians(gz.SW_ANG)) / 2, gz.SW_Z - gz.SW_KNOB_STEM[1] / 2), gz.SW_KNOB_STEM[0] * math.sin(math.radians(gz.SW_ANG)), gz.SW_KNOB_STEM[1], fc='#ff7043', ec='k'))
xl = -gz.R_OUT * math.cos(math.radians(gz.LED_ANG))
ax.add_patch(Ellipse((xl, gz.LED_Z), gz.LED_D * math.sin(math.radians(gz.LED_ANG)), gz.LED_D, fc='#b3e5fc', ec='k'))
def dim(x0, y0, x1, y1, t, off=(0, 0), **k):
    ax.annotate('', (x0, y0), (x1, y1), arrowprops=dict(arrowstyle='<->', lw=.8)); ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], t, ha='center', va='center', fontsize=8.5, bbox=dict(fc='w', ec='none', pad=.5))
dim(-gz.USB_W / 2, gz.Z_USB + gz.USB_H / 2 + 2, gz.USB_W / 2, gz.Z_USB + gz.USB_H / 2 + 2, f'{f1(gz.USB_W)}')
dim(gz.USB_W / 2 + 2, gz.Z_USB - gz.USB_H / 2, gz.USB_W / 2 + 2, gz.Z_USB + gz.USB_H / 2, f'{f1(gz.USB_H)}', off=(2.5, 0))
dim(gz.USB_W / 2 + 6, 0, gz.USB_W / 2 + 6, gz.Z_USB, f'z {f1(gz.Z_USB)}', off=(3.5, 0))
dim(xs - ws / 2, gz.SW_Z + gz.SW_MULDE[2] / 2 + 2, xs + ws / 2, gz.SW_Z + gz.SW_MULDE[2] / 2 + 2, f'Mulde {f0(gz.SW_MULDE[1])}×{f0(gz.SW_MULDE[2])}', off=(0, 1.8))
ax.text(xs, gz.SW_Z - gz.SW_MULDE[2] / 2 - 2.5, f'Schalter\n{f0(gz.SW_ANG)}°, Weg {f0(gz.SW_TRAVEL)}', ha='center', va='top', fontsize=8)
ax.text(xl - 2, gz.LED_Z - 4, f'LED/Lichtleiter Ø{f0(gz.LED_D)}\n{f0(gz.LED_ANG)}°', ha='center', va='top', fontsize=8)
ax.text(0, gz.Z_USB - gz.USB_H / 2 - 2.5, 'USB-C (rot gestrichelt: Steckerhülle max.)', ha='center', va='top', fontsize=8)
ax.text(gz.R_OUT - 1, 1, 'rechts im Bild = links am Gerät', ha='right', fontsize=7, color='#555')
ax.set_xlim(-gz.R_OUT - 4, gz.R_OUT + 4); ax.set_ylim(-2, ZMAX + 3); ax.grid(alpha=.2); ax.set_xlabel('mm'); ax.set_ylabel('z [mm]')

# ------------------------------------------------------------------ ab Seite 18: eine Seite je Teil
PARTS = gz.PRINT + ['Z20_Puck']
PNAME = {'Z20_Puck': 'knauf/puck/P1_Puck_Lage.step'}
PV = [('oben', 90, 270), ('unten', -90, 270), ('vorne', 0, 270), ('hinten', 0, 90), ('links', 0, 180),
      ('rechts', 0, 0), ('iso vorne-rechts', 30, 315), ('iso hinten-links', 30, 135), ('iso unten vorne-links', -30, 225), ('iso unten hinten-rechts', -30, 45)]
for pg, n in enumerate(PARTS):
    shp = P[n]; b = shp.bounding_box()
    vs, fs = shp.tessellate(0.08, 0.3); V = np.array([[v.X, v.Y, v.Z] for v in vs]); T = V[np.array(fs)]
    c = [(b.min.X + b.max.X) / 2, (b.min.Y + b.max.Y) / 2, (b.min.Z + b.max.Z) / 2]; h = max(b.size.X, b.size.Y, b.size.Z) / 2 * 1.05
    fn = PNAME.get(n, f'{os.path.basename(os.path.dirname(OUT))}/{n}.stl')
    fig = new(f'{18 + pg}  Teil {n.replace("_", " ")}', f'Außenmaße {f1(b.size.X)} × {f1(b.size.Y)} × {f1(b.size.Z)} mm (x × y × z), Einbaulage z {f1(b.min.Z)}–{f1(b.max.Z)}. '
              f'Datei: mechanik/{fn}. Gezeigt in Einbaulage; vorne = 270°, hinten (USB-C) = 90°.', size=(11.69, 8.27))
    for i, (t, el, az) in enumerate(PV):
        ax = fig.add_axes([.005 + (i % 5) * .199, .45 - (i // 5) * .42, .195, .4], projection='3d', proj_type='ortho')
        ax.add_collection3d(Poly3DCollection(T, facecolors=col(n), linewidths=0, shade=True, lightsource=matplotlib.colors.LightSource(az + 40, 35 if el >= 0 else -35)))
        ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h); ax.set_zlim(c[2] - h, c[2] + h); ax.set_box_aspect((1, 1, 1), zoom=1.45)
        ax.view_init(elev=el, azim=az); ax.set_axis_off(); ax.set_title(t, fontsize=9, weight='bold', y=1.0)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with PdfPages(OUT) as pdf:
    for f in PAGES: pdf.savefig(f)
for i, f in enumerate(PAGES): f.savefig(f'/tmp/g6d_r_{i + 1:02d}.png', dpi=60)
json.dump(dict(stop={f'{k[0]}{k[1]:+d}': v for k, v in STOP.items()}, bmax=BMAX, corner=corner, koll=coll, gewollt=expected,
               kz=dict(push=KB[2], pull_up=KU_Z)), open(os.path.splitext(OUT)[0] + '_daten.json', 'w'), indent=1, default=str)
print('ok', OUT, len(PAGES))

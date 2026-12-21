"""Galaxy6D Gesamtmodell V4, untere Hälfte.
Von unten: Deckel (3 × M2,5 Senkkopf) | Eisenklotz Ø60×12 (von unten eingesetzt, oben von einer Haltekante gehalten)
| Akku HJ802540 (Bauraum 46×25×10, wird VOR dem Klotz von unten durch die Haltekante Ø56 geschoben und liegt auf dem Klotz)
| Zwischenboden | XIAO ESP32S3 (USB-C zur Wand) | Oberkante = Auflage für die Platine.
python unterteil.py <ausgabeordner>
"""
import math, sys, os
from build123d import *

BLOCK_D, BLOCK_H = 60.0, 12.0
CL = 0.2
WALL = 6.0
OD = BLOCK_D + 2*CL + 2*WALL          # 72,4
ID = BLOCK_D + 2*CL                   # 60,4
LID_H = 2.0
LIP_ID, LIP_H = 56.0, 2.0             # Haltekante über dem Klotz
BAT = (46.0, 25.0, 10.0)              # Akku-Bauraum
FLOOR_H = 2.0
XIAO = (21.0, 17.8, 4.5)              # XIAO ESP32S3 mit Bauteilen (Platine 21×17,8)
XIAO_GAP = 0.5
SCREW_R = ID/2 + WALL/2               # 33,2
SCREW_ANG = (30, 150, 270)            # USB-C liegt bei 90°
CLR_D, HEAD_D, HEAD_H = 2.9, 5.0, 1.4

Z_BLOCK = LID_H
Z_LIP = Z_BLOCK + BLOCK_H             # 14
Z_BAT = Z_LIP                         # Akku liegt auf dem Klotz (innerhalb der Kante)
Z_FLOOR = Z_BAT + BAT[2] + 0.5        # 24,5
Z_XIAO = Z_FLOOR + FLOOR_H            # 26,5
Z_TOP = Z_XIAO + XIAO[2] + XIAO_GAP   # 31,5 = Auflage Platine

def cyl(r, h, z=0, x=0, y=0): return Pos(x, y, z) * Cylinder(r, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
def box(sx, sy, sz, x=0, y=0, z=0): return Pos(x, y, z) * Box(sx, sy, sz, align=(Align.CENTER, Align.CENTER, Align.MIN))
def screw_xy(): return [(SCREW_R*math.cos(math.radians(a)), SCREW_R*math.sin(math.radians(a))) for a in SCREW_ANG]

def lid():
    l = cyl(OD/2, LID_H)
    l = fillet(l.edges().group_by(Axis.Z)[0], 0.8)
    for x, y in screw_xy():
        l -= cyl(CLR_D/2, LID_H, 0, x, y)
        l -= Pos(x, y, 0) * Cone(HEAD_D/2, CLR_D/2, HEAD_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return l

def housing_lower():
    h = Z_TOP - LID_H
    g = cyl(OD/2, h, LID_H)
    g -= cyl(ID/2, BLOCK_H, Z_BLOCK)                         # Klotz
    g -= cyl(LIP_ID/2, LIP_H, Z_LIP)                         # Öffnung Haltekante (Akku passt durch, Diagonale 52,3)
    g -= cyl(ID/2, Z_FLOOR - Z_LIP - LIP_H, Z_LIP + LIP_H)   # Akkuraum über der Kante
    g -= cyl(ID/2, Z_TOP - Z_XIAO, Z_XIAO)                   # Raum für XIAO und Kabel unter der Platine
    g -= box(6, 12, FLOOR_H, -16, 0, Z_FLOOR)                # Kabeldurchführung Akku -> XIAO
    # USB-C-Ausschnitt in der Wand bei +Y (XIAO-Rand bei y = ID/2 - 1)
    g -= box(12, 2*WALL+2, 6.5, 0, ID/2 + WALL/2, Z_XIAO + 0.5)
    for x, y in screw_xy():
        g -= cyl(CLR_D/2, h, LID_H, x, y)
    return g

def block(): return cyl(BLOCK_D/2, BLOCK_H, Z_BLOCK)
def battery(): return box(*BAT, 0, 0, Z_BAT)
def xiao():
    y = 28.0 - XIAO[1]/2               # Ecken innerhalb der runden Wand, USB-C ragt 1,2 mm vor
    b = box(XIAO[0], XIAO[1], 1.2, 0, y, Z_XIAO + 0.2)
    b += box(9, 7.5, 3.2, 0, y + XIAO[1]/2 - 7.5/2 + 1.2, Z_XIAO + 1.4)   # USB-C-Buchse
    b += box(14, 10, 2.0, 0, y - 2.5, Z_XIAO + 1.4)                        # Abschirmblech
    return b
def screws(L=40.0):
    out = []
    for x, y in screw_xy():
        s = Pos(x, y, 0) * Cone(HEAD_D/2 - 0.1, 1.2, HEAD_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
        s += cyl(1.25, L - HEAD_H, HEAD_H, x, y)
        out.append(s)
    return out

def parts():
    p = {'U1_Deckel': lid(), 'U2_Eisenklotz_D60x12': block(), 'U3_Akku_HJ802540_Bauraum': battery(),
         'U4_Unterteil': housing_lower(), 'U5_XIAO_ESP32S3': xiao()}
    for i, s in enumerate(screws()): p[f'U6_Schraube_M2,5x40_{i+1}'] = s
    return p

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    os.makedirs(out, exist_ok=True)
    P = parts()
    for n, p in P.items():
        b = p.bounding_box(); print(f'{n}: z {b.min.Z:.1f}..{b.max.Z:.1f} valid={p.is_valid}')
        export_stl(p, f'{out}/{n}.stl', tolerance=0.05, angular_tolerance=0.2)
    export_step(Compound(list(P.values())), f'{out}/Galaxy6D_Unterteil_V4.step')
    print('OD', OD, 'Z_TOP', Z_TOP, 'Akku-Diagonale', round(math.hypot(BAT[0], BAT[1]), 1), '< Kante', LIP_ID)

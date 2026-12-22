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
SCREW_ANG = (30, 150, 270)            # 120° symmetrisch, eine Schraube vorne (270°), USB-C hinten (90°)
CLR_D, HEAD_D, HEAD_H = 2.9, 5.0, 1.4
ANT_L, ANT_H, ANT_T = 40.5, 20.3, 0.2   # Folienantenne XIAO, Anschluss in der Mitte
ANT_R = ID/2 + 0.35                     # liegt in einer Nut in der Innenwand
ANT_MID = 210.0                         # zwischen den Schrauben 150°/270°
ANT_SPAN = math.degrees(ANT_L/ANT_R)    # ca. 76°
ANT_Z = 2.0 + 12.0 + 2.0                # steht auf der Haltekante (z 16), oben 36,3 -> ragt 4,8 mm ins Oberteil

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
    g += battery_frame()                                     # Akkukasten hängt unter dem Zwischenboden (ein Druckteil)
    g -= Rot(0, 0, BAT_ANG) * box(4, 8, FLOOR_H, -BAT[0]/2 + 3, 0, Z_FLOOR)   # Kabeldurchführung Akku -> XIAO, innerhalb des Kastens
    # USB-C-Ausschnitt in der Wand bei +Y (XIAO-Rand bei y = ID/2 - 1)
    g -= box(12, 2*WALL+2, 6.5, 0, ID/2 + WALL/2, Z_XIAO + 0.5)
    for x, y in screw_xy():
        g -= cyl(CLR_D/2, h, LID_H, x, y)
    a0, a1 = ANT_MID - ANT_SPAN/2 - 2, ANT_MID + ANT_SPAN/2 + 2
    g -= sector(ID/2 - 0.5, ID/2 + 0.7, Z_TOP - ANT_Z, ANT_Z, a0, a1)     # Nut für die Antenne, oben offen
    g -= sector(ID/2 - 1.5, ID/2 + 0.7, FLOOR_H, Z_FLOOR, a0, a1)         # Zwischenboden an der Antenne frei
    return g

def sector(r_in, r_out, h, z, a0, a1):
    """Ringsektor von a0 bis a1 (Grad)."""
    pts = [(r_out*math.cos(math.radians(a0 + (a1-a0)*k/40)), r_out*math.sin(math.radians(a0 + (a1-a0)*k/40))) for k in range(41)]
    pts += [(r_in*math.cos(math.radians(a1 - (a1-a0)*k/40)), r_in*math.sin(math.radians(a1 - (a1-a0)*k/40))) for k in range(41)]
    with BuildSketch() as sk:
        Polygon(*pts, align=None)
    return Pos(0, 0, z) * extrude(sk.sketch, h)

def antenna():
    a0, a1 = ANT_MID - ANT_SPAN/2, ANT_MID + ANT_SPAN/2
    return sector(ANT_R - ANT_T/2, ANT_R + ANT_T/2, ANT_H, ANT_Z, a0, a1)

def block(): return cyl(BLOCK_D/2, BLOCK_H, Z_BLOCK)
BAT_ANG = 120.0                       # Akku-Längsachse quer zur Antenne (Antennenmitte 210°)
FRAME_WALL, FRAME_CL, FRAME_Z0 = 1.2, 0.3, Z_LIP + LIP_H   # Akkukasten: Wand, Luft, Unterkante (z 16, über dem Klotz)
def battery_frame():
    a, b = BAT[0] + 2*FRAME_CL, BAT[1] + 2*FRAME_CL
    h = Z_FLOOR - FRAME_Z0
    return Rot(0, 0, BAT_ANG) * (box(a + 2*FRAME_WALL, b + 2*FRAME_WALL, h, 0, 0, FRAME_Z0) - box(a, b, h, 0, 0, FRAME_Z0))
def battery(): return Rot(0, 0, BAT_ANG) * box(*BAT, 0, 0, Z_BAT)
def xiao():
    y = 28.0 - XIAO[1]/2               # Ecken innerhalb der runden Wand, USB-C ragt 1,2 mm vor
    b = box(XIAO[0], XIAO[1], 1.2, 0, y, Z_XIAO + 0.2)
    b += box(9, 7.5, 3.2, 0, y + XIAO[1]/2 - 7.5/2 + 1.2, Z_XIAO + 1.4)   # USB-C-Buchse
    b += box(14, 10, 2.0, 0, y - 2.5, Z_XIAO + 1.4)                        # Abschirmblech
    return b
def screws(L=55.0):
    out = []
    for x, y in screw_xy():
        s = Pos(x, y, 0) * Cone(HEAD_D/2 - 0.1, 1.2, HEAD_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
        s += cyl(1.25, L - HEAD_H, HEAD_H, x, y)
        out.append(s)
    return out

def parts():
    p = {'U1_Deckel': lid(), 'U2_Eisenklotz_D60x12': block(), 'U3_Akku_HJ802540_Bauraum': battery(),
         'U4_Unterteil': housing_lower(), 'U5_XIAO_ESP32S3': xiao(), 'U7_Antenne_40,5x20,3': antenna()}
    for i, s in enumerate(screws()): p[f'U6_Schraube_M2,5x55_{i+1}'] = s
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

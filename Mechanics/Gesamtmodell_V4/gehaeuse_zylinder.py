"""Galaxy6D Konzept "Röhre" (V5-Entwurf, Basis V4e-Federn/Oberteil).

Außen nur eine Röhre Ø72,4 (Wand 3) mit Kragen oben. Alle Teile werden von unten eingeschoben und
von der flachen Gewindeplatte gegen den Kragen gespannt. Zwei Führungsrippen (0° und 270°)
sichern gegen Verdrehen und legen die Lage fest. XIAO liegt neben dem Akku (spart den Zwischenboden).

    python gehaeuse_zylinder.py <ausgabeordner>      -> STL + STEP je Teil, Kollisionsprüfung
z = 0 Unterkante Röhre/Deckel. Vorne = 270°, hinten (USB-C) = 90°.
"""
import os, sys, math
os.environ.setdefault('G6D_VARIANT', 'V4e')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'gedruckte_Federn'))
from build123d import *
import spiralfeder as sf
import oberteil as ob
# Röhre innen R30,1: Sensoren 0,8 mm nach innen, Magnete mit, Platine Ø56 (Werte nur für die Röhre, V4e bleibt)
ob.GY273_R, ob.MAG_R, ob.PCB_OD, ob.PCB_SEAT = 20.0, 21.2, 56.0, 28.2

# --- Röhre
OD = 70.0; R_OUT = OD / 2
R_IN = 30.3; WALL = R_OUT - R_IN            # innen Ø60,6: Eisenklotz Ø60 locker geführt, Wand 4,7 (am Gewinde 3,7)
CL = 0.2; R_PART = R_IN - CL                # 30,1 Außenradius aller Einlegeteile
THREAD_H, THREAD_D = 4.0, 1.0               # Gewinde unten (ca. M68x1,5, hier als Ring vereinfacht)
COLLAR_T, COLLAR_RI = 2.0, 27.0             # Kragen oben (Knopf R25 bleibt frei), über der oberen Spirale
COLLAR_FLAT, COLLAR_CH = 28.3, 2.0          # darunter Schräge 45° von der Wand bis R28,3 (druckbar ohne Stütze), Spirale oben passend angefast
RIB_ANG, RIB_W, RIB_D = (0.0, 270.0), 3.0, 1.5   # Führungsrippen innen, 2 Stück, unsymmetrisch -> nur eine Einbaulage
# --- Deckel
LID_T = THREAD_H                             # flache Gewindeplatte, wird unten bündig eingeschraubt
# --- Unterbau
BLOCK_D, BLOCK_H = 60.0, 12.0
Z_BLOCK = LID_T
Z_BTOP = Z_BLOCK + BLOCK_H                   # 14,5
BAT = (46.0, 25.0, 10.0); BAT_ANG = 0.0
FR_W, FR_CL, LIP = 1.2, 0.3, 0.8             # Akkukasten: Wand, Luft, Deckelstreifen oben
XIAO = (21.0, 17.8, 4.5); XIAO_Y1 = 28.0     # Platine hinten an der Wand, USB-C nach hinten (90°)
SHELF_T = 1.0
INS_RI = 28.5                                # Innenradius Einsatzwand (Akkukasten und XIAO stoßen hinein)
LEDGE_RI, LEDGE_CH = 26.0, 2.5               # Auflage des Einsatzes auf dem Klotz: Kante innen bis R26 mit 45°-Schräge zur Wand
ANT_L, ANT_H, ANT_T = 40.5, 20.3, 0.2
ANT_R = INS_RI + 0.4
ANT_MID = 154.0                              # hinten links, weg vom Akku (Akkukante >= 4,4 mm)
STEM_EXT = 3.0                               # Stift ragt 3 mm unter die untere Spirale (kein Flansch): beim Ziehen erst nach 3+3 mm aus der Nabe
WIRE_SLOT_W, WIRE_SLOT_H = 2.4, 2.0          # Schlitz am Stiftende: MPU-Litzen gehen seitlich nach hinten (90°) raus
FR_A = BAT[0] + 2 * FR_CL + 2 * FR_W; FR_B = BAT[1] + 2 * FR_CL + 2 * FR_W
BAT_Y = XIAO_Y1 - XIAO[1] - 0.4 - FR_B / 2   # Akkumitte (nach vorne versetzt)
Z_LIP = Z_BTOP + BAT[2] + LIP                # Oberkante Akkukasten
# Federstapel: untere Spirale so tief wie möglich, Stift gedrückt (6 mm) + Verlängerung + 1 mm Luft über dem Akkukasten
Z_SPR0 = Z_LIP + 1.0 + STEM_EXT + 6.0
DZ = Z_SPR0 - 6.0                            # oberteil.py-Koordinaten (Stapel) -> global
Z_SPR1_TOP = DZ + 33.0
Z_TOP = Z_SPR1_TOP + COLLAR_T
USB_W, USB_H = 11.0, 6.0
PUCK_STEP = '/mnt/project-files/mechanik/knauf/puck/P1_Puck_Lage.step'
# --- Schalter und LED (Schaltplan: J4 BAT2ESP = Schalter zwischen Akku und XIAO, J5 LED_ an D1)
# Mini-Schiebeschalter SS-12D00G3 (Körper 8,6x3,6x3,5, Hebel 1,5x1,2x3, Weg 2) im Halter am Einsatz, Hebel radial nach außen,
# endet innerhalb der Röhre (Einschieben von unten frei). Aufsteck-Schiebeknopf von außen durch den Schlitz.
SW_ANG, SW_Z = 55.0, 22.0
SW_BODY = (3.5, 8.6, 3.6)            # radial, tangential, hoch
SW_LEV = (3.0, 1.5, 1.2); SW_TRAVEL = 2.0
SW_KNOB_STEM = (3.2, 3.0)           # Schiebeknopf: Steg tangential x hoch
SW_GRIP = (1.6, 9.0, 5.0)           # Griff außen: radial, tangential, hoch
# LED 3 mm im Halter am Einsatz, Kopf bündig an der Röhre innen, Lichtleiter Ø3 (Acrylstab) von außen in die Bohrung
LED_ANG, LED_Z = 35.0, 22.0
LED_D, LED_L, LED_FL = 3.0, 5.3, 3.8


def cyl(r, h, z=0, x=0, y=0): return Pos(x, y, z) * Cylinder(r, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
def ring(ri, ro, h, z=0): return cyl(ro, h, z) - cyl(ri, h, z)
def box(sx, sy, sz, x=0, y=0, z=0): return Pos(x, y, z) * Box(sx, sy, sz, align=(Align.CENTER, Align.CENTER, Align.MIN))
def polar(r, a): return r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
def G(s): return Pos(0, 0, DZ) * s


def sector(r_in, r_out, h, z, a0, a1):
    n = 48
    pts = [polar(r_out, a0 + (a1 - a0) * k / n) for k in range(n + 1)] + [polar(r_in, a1 - (a1 - a0) * k / n) for k in range(n + 1)]
    with BuildSketch() as sk:
        Polygon(*pts, align=None)
    return Pos(0, 0, z) * extrude(sk.sketch, h)


def rib_cut(h, z, extra=0.4):
    """Nuten für die Führungsrippen in einem Einlegeteil."""
    out = None
    for a in RIB_ANG:
        b = Pos(0, 0, z) * Rot(0, 0, a) * Pos(R_IN - RIB_D / 2 - extra / 2, 0, 0) * Box(RIB_D + extra + 0.4, RIB_W + extra, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
        out = b if out is None else out + b
    return out


ANT_SPAN = math.degrees(ANT_L / ANT_R)
ANT_A0, ANT_A1 = ANT_MID - ANT_SPAN / 2, ANT_MID + ANT_SPAN / 2
Z_ANT = Z_BTOP + SHELF_T                     # XIAO-Unterkante
Z_ANTENNA = Z_BTOP + 3.0                     # Antenne 3 mm über dem Eisenklotz (Nut reicht bis in die untere Spirale)


def ant_groove(h, z): return sector(INS_RI - 0.1, INS_RI + 0.9, h, z, ANT_A0 - 2, ANT_A1 + 2)


def usb_cut(): return box(USB_W, 2 * WALL + 8, USB_H, 0, R_IN, Z_ANT + 1.2 + 1.6 - USB_H / 2)


def radial(a, z, sh):
    """Form in lokalen Koordinaten (x radial, y tangential, z) an Winkel a und Höhe z setzen."""
    return Rot(0, 0, a) * Pos(0, 0, z) * sh


def rbox(r0, r1, w, h, z, a): return radial(a, z, Pos((r0 + r1) / 2, 0, 0) * Box(r1 - r0, w, h))
def rcyl(r0, r1, d, z, a): return radial(a, z, Pos((r0 + r1) / 2, 0, 0) * Rot(0, 90, 0) * Cylinder(d / 2, r1 - r0))


SW_TIP = R_IN - 0.3                     # Hebelspitze innerhalb der Röhre
SW_R1 = SW_TIP - SW_LEV[0]              # Vorderseite Schalterkörper
SW_R0 = SW_R1 - SW_BODY[0]
LED_R1 = R_PART - 0.1                   # LED-Kopf
LED_R0 = LED_R1 - LED_L


def switch():
    return rbox(SW_R0, SW_R1, SW_BODY[1], SW_BODY[2], SW_Z, SW_ANG) + rbox(SW_R1, SW_TIP, SW_LEV[1], SW_LEV[2], SW_Z, SW_ANG)


def switch_knob():
    """Aufsteck-Schiebeknopf (Druckteil): Steg durch den Röhrenschlitz, Loch für den Hebel, Griff außen."""
    k = rbox(SW_TIP - 1.5, R_OUT + 0.2, SW_KNOB_STEM[0], SW_KNOB_STEM[1], SW_Z, SW_ANG)
    k += rbox(R_OUT + 0.2, R_OUT + 0.2 + SW_GRIP[0], SW_GRIP[1], SW_GRIP[2], SW_Z, SW_ANG)
    k -= rbox(SW_TIP - 1.6, SW_TIP + 0.1, SW_LEV[1] + 0.1, SW_LEV[2] + 0.1, SW_Z, SW_ANG)   # Hebelaufnahme (leichte Presspassung)
    return k


def led():
    return rcyl(LED_R0, LED_R1, LED_D, LED_Z, LED_ANG) + rcyl(LED_R0, LED_R0 + 1.0, LED_FL, LED_Z, LED_ANG)


def light_pipe(): return rcyl(R_IN - 0.1, R_OUT, LED_D, LED_Z, LED_ANG)


def holders():
    """Halter am Einsatz für Schalter und LED (Bügel nach innen, oben offen für die Litzen)."""
    h = rbox(SW_R0 - 1.2, INS_RI + 0.5, SW_BODY[1] + 2.8, SW_BODY[2] + 2.4, SW_Z, SW_ANG)
    h -= rbox(SW_R0 - 0.1, SW_R1 + 0.1, SW_BODY[1] + 0.3, SW_BODY[2] + 0.3, SW_Z, SW_ANG)
    h -= rbox(SW_R0 + 0.8, SW_R1, SW_BODY[1] - 1.6, 10, SW_Z + 1, SW_ANG)          # Fenster oben für Lötfahnen/Litzen
    h += rbox(LED_R0 - 1.0, INS_RI + 0.5, LED_FL + 2.4, LED_FL + 2.4, LED_Z, LED_ANG)
    h -= rcyl(LED_R0 + 1.0, R_PART + 1, LED_D + 0.2, LED_Z, LED_ANG) + rcyl(LED_R0 - 1.1, LED_R0 + 1.05, LED_FL + 0.2, LED_Z, LED_ANG)
    return h


def sw_led_cuts():
    """Schlitz für den Schiebeknopf und Bohrung für den Lichtleiter (Röhre und Einsatz)."""
    c = rbox(SW_R1 - 0.1, R_OUT + 1, SW_KNOB_STEM[0] + SW_TRAVEL + 0.4, SW_KNOB_STEM[1] + 0.4, SW_Z, SW_ANG)
    c += rcyl(LED_R1 - 0.05, R_OUT + 1, LED_D + 0.15, LED_Z, LED_ANG)
    return c


def cone(r_in, r_out, z0, z1, up):
    """Dreiecksring (Rotationskörper): up=True -> Schräge steigt nach innen (Material außen unten bis innen oben)."""
    pts = [(r_out, z0), (r_out, z1), (r_in, z1)] if up else [(r_in, z0), (r_out, z0), (r_in, z1)]
    with BuildSketch(Plane.XZ) as sk:
        Polygon(*pts, align=None)
    return revolve(sk.sketch, Axis.Z)


def collar_cone(): return cone(COLLAR_FLAT, R_IN + 0.01, Z_SPR1_TOP - COLLAR_CH, Z_SPR1_TOP + 0.01, up=True)


def ledge():
    """Auflage des Einsatzes auf dem Klotz: Kante SHELF_T dick bis LEDGE_RI, darüber 45°-Schräge zur Wand.
    Akku- und XIAO-Bereich bleiben frei."""
    l = ring(LEDGE_RI, INS_RI + 0.01, SHELF_T, Z_BTOP)
    l += cone(LEDGE_RI, INS_RI + 0.01, Z_BTOP + SHELF_T, Z_BTOP + SHELF_T + LEDGE_CH, up=False)
    l -= box(FR_A - 0.1, FR_B - 0.1, 20, 0, BAT_Y, Z_BTOP)
    l -= box(XIAO[0] + 1.0, XIAO[1] + 6, 20, 0, XIAO_Y1 - XIAO[1] / 2 + 3, Z_BTOP + SHELF_T)
    return l


# ---------------- Teile
def tube():
    t = ring(R_IN, R_OUT, Z_TOP)
    t -= cyl(R_IN + THREAD_D, THREAD_H)                          # Innengewinde unten (vereinfacht)
    t += ring(COLLAR_RI, R_OUT - 0.1, COLLAR_T, Z_SPR1_TOP)        # Kragen
    t += collar_cone()
    for a in RIB_ANG:
        t += Pos(0, 0, Z_BTOP) * Rot(0, 0, a) * Pos(R_IN - RIB_D / 2 + 0.05, 0, 0) * Box(RIB_D + 0.1, RIB_W, Z_SPR1_TOP - Z_BTOP, align=(Align.CENTER, Align.CENTER, Align.MIN))
    t -= usb_cut()
    t -= sw_led_cuts()
    return fillet(t.edges().group_by(Axis.Z)[-1].filter_by(GeomType.CIRCLE).sort_by(SortBy.RADIUS)[-1:], 0.8)


def lid():
    l = cyl(R_IN + THREAD_D - 0.15, THREAD_H)
    l = fillet(l.edges().group_by(Axis.Z)[0].sort_by(SortBy.RADIUS)[-1:], 0.6)
    for a in (0, 120, 240):                                      # 3 Griffmulden unten zum Zudrehen
        x, y = polar(26, a); l -= box(8, 3, 0.8, x, y, 0)
    return l


def block(): return cyl(BLOCK_D / 2, BLOCK_H, Z_BLOCK)
def battery(): return box(*BAT, 0, BAT_Y, Z_BTOP)


def xiao():
    y = XIAO_Y1 - XIAO[1] / 2; z = Z_ANT
    b = box(XIAO[0], XIAO[1], 1.2, 0, y, z)
    b += box(9, 7.5, 3.2, 0, XIAO_Y1 - 7.5 / 2 + 1.2, z + 1.2)   # USB-C, ragt 1,2 mm über die Platine
    b += box(14, 10, 2.0, 0, y - 2.5, z + 1.2)
    return b


def antenna(): return sector(ANT_R - ANT_T / 2, ANT_R + ANT_T / 2, ANT_H, Z_ANTENNA, ANT_A0, ANT_A1)


def insert():
    """Einsatz: liegt mit einer Bodenkante auf dem Klotz (kein Ring neben dem Klotz), Wand bis unter die untere Spirale,
    Akkukasten, XIAO-Ablage, Antennennut."""
    e = ring(INS_RI, R_PART, Z_SPR0 - Z_BTOP, Z_BTOP)
    e += ledge()
    a, b = FR_A, FR_B
    h = Z_LIP - Z_BTOP
    fr = box(a, b, h, 0, BAT_Y, Z_BTOP) - box(a - 2 * FR_W, b - 2 * FR_W, h, 0, BAT_Y, Z_BTOP)
    fr += box(a, b, LIP, 0, BAT_Y, Z_LIP - LIP) - box(a - 2 * FR_W - 3.0, b - 2 * FR_W - 3.0, LIP, 0, BAT_Y, Z_LIP - LIP)   # Randstreifen hält den Akku oben
    e += fr
    e += box(XIAO[0] + 2, XIAO[1], SHELF_T, 0, XIAO_Y1 - XIAO[1] / 2, Z_BTOP)   # Ablage XIAO (isoliert vom Klotz)
    e -= ant_groove(Z_SPR0 - Z_ANT + 0.1, Z_ANT - 0.1)
    e -= usb_cut()
    e -= rib_cut(Z_SPR0, 0)
    e -= cyl(R_PART + 5, 5, Z_SPR0) # nichts über die Oberkante
    e &= cyl(R_PART, 200, -50)
    e -= box(XIAO[0] + 0.6, XIAO[1], 12, 0, XIAO_Y1 - XIAO[1] / 2 + 0.3, Z_BTOP + SHELF_T)   # XIAO steht in die Einsatzwand
    e -= box(FR_A - 2 * FR_W, FR_B - 2 * FR_W, Z_LIP - LIP - Z_BTOP, 0, BAT_Y, Z_BTOP)   # Akku frei (Kasten verschmilzt mit der Wand)
    e += holders()
    e -= sw_led_cuts()
    e -= rcyl(LED_R0 - 1.1, R_PART + 1, LED_FL + 0.2, LED_Z, LED_ANG)        # LED von innen einsetzen
    return e


def _shrink(p, h, z, ant=False):
    """V4e-Ringteil auf R_PART beschneiden (Schraubenlöcher liegen dann außerhalb), Rippennuten rein."""
    p = p & cyl(R_PART, 200, -50)
    p -= rib_cut(h + 2, z - 1)
    if ant: p -= ant_groove(h + 2, z - 1)
    return p


def spiral_lower(): return _shrink(G(Pos(0, 0, 6) * sf.spiral_disc_full()), 3.0, Z_SPR0, ant=True)
def spiral_upper(): return _shrink(G(Pos(0, 0, 30) * sf.spiral_disc_full()), 3.0, DZ + 30) - Pos(0, 0, -0.3) * cone(COLLAR_FLAT, R_IN + 0.01, Z_SPR1_TOP - COLLAR_CH, Z_SPR1_TOP + 0.31, up=True)
def ring_lower(): return _shrink(G(ob.spacer_lower()), ob.Z_SPLIT - ob.Z_SPACER0, DZ + ob.Z_SPACER0, ant=True)
def ring_upper(): return _shrink(G(ob.spacer_upper()), ob.Z_SPACER1 - ob.Z_SPLIT, DZ + ob.Z_SPLIT)
def pcb(): return G(ob.carrier())


def stem():
    s = Pos(0, 0, 6) * sf.stem_v4c(24, bore=3.2, t=3.0)
    s += Pos(0, 0, 6 - STEM_EXT) * sf.hex_prism(sf.HEX_V4C, STEM_EXT)
    s -= cyl(1.6, STEM_EXT + 1, 6 - STEM_EXT)
    s -= box(WIRE_SLOT_W, 6, WIRE_SLOT_H, 0, 3, 6 - STEM_EXT)                  # Litzenschlitz nach hinten
    return G(s)


def sleeve(): return G(Pos(0, 0, 33) * sf.sleeve_v4c())
def knob(): return G(ob.knob_frame())
def sensors(): return [G(ob.gy273(a)) for a in ob.GY273_ANG]
def mpu(): return G(ob.gy521())
def magnets(): return [G(m) for m in ob.magnets()]
def bundle():
    x, y = polar(ob.CABLE_IN_R, ob.CABLE_IN_ANG)
    return cyl(ob.CABLE_IN_D / 2, DZ + ob.Z_CARRIER - (Z_LIP + 0.5), Z_LIP + 0.5, x, y)


def parts():
    p = {'Z1_Roehre': tube(), 'Z2_Deckel_Gewinde': lid(), 'Z3_Eisenklotz_D60x12': block(), 'Z4_Einsatz': insert(),
         'Z5_Akku_Bauraum': battery(), 'Z6_XIAO': xiao(), 'Z7_Antenne': antenna(),
         'Z8_Spirale_unten': spiral_lower(), 'Z9_Ring_unten': ring_lower(), 'Z10_Sensorplatine': pcb(),
         'Z11_Ring_oben': ring_upper(), 'Z12_Spirale_oben': spiral_upper(), 'Z13_Stift': stem(), 'Z14_Huelse': sleeve(),
         'Z15_Knopf_Geruest': knob(), 'Z16_GY521': mpu(), 'Z17_Litzen': bundle()}
    for i, s in enumerate(sensors()): p[f'Z18_GY273_{i+1}'] = s
    for i, m in enumerate(magnets()): p[f'Z19_Magnet_{i+1}'] = m
    p.update({'Z21_Schalter': switch(), 'Z22_Schiebeknopf': switch_knob(), 'Z23_LED': led(), 'Z24_Lichtleiter': light_pipe()})
    if os.path.exists(PUCK_STEP): p['Z20_Puck'] = G(import_step(PUCK_STEP))   # Knauf aus dem Knauf-Thread (Stapelkoordinaten)
    return p


PRINT = ['Z1_Roehre', 'Z2_Deckel_Gewinde', 'Z4_Einsatz', 'Z8_Spirale_unten', 'Z9_Ring_unten', 'Z11_Ring_oben', 'Z12_Spirale_oben', 'Z13_Stift', 'Z14_Huelse', 'Z15_Knopf_Geruest', 'Z22_Schiebeknopf']

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'zylinder'
    os.makedirs(out, exist_ok=True)
    P = parts()
    names = list(P)
    bad = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            try: v = (P[names[i]] & P[names[j]]).volume
            except Exception: v = 0
            if v > 0.01: bad.append((names[i], names[j], round(v, 3)))
    print('Kollisionen', bad)
    for n in PRINT:
        export_stl(P[n], f'{out}/{n}.stl', tolerance=0.05, angular_tolerance=0.2)
    export_step(Compound(list(P.values())), f'{out}/Galaxy6D_Roehre.step')
    print(f'Z_SPR0 {Z_SPR0:.1f}  Kragen {Z_TOP:.1f}  Knopf oben {DZ + ob.Z_KNOB + ob.KNOB_H:.1f}  Akku-Mitte y {BAT_Y:.1f}')

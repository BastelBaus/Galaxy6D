"""Galaxy6D V5: Akku und XIAO hochkant zwischen den Federn, untere Feder als Kegel, flacher Knopf.

Koordinaten global: z = 0 Unterkante Gewindeplatte, +y = hinten (USB-Seite), +x = rechts.
Wiederverwendet aus V4/R8: Röhre Ø70/Ø60,6, Gewinde, Gewindeplatte, Eisenklotz Ø60x12, Spiralfeder-Grundform, Sechskant SW7.
Aufruf:  python3 gehaeuse_v5.py <Ausgabeordner>
"""
import math, os, sys
import numpy as np
from build123d import *

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Gesamtmodell_V4'))
sys.path.insert(0, os.path.join(HERE, '..', 'gedruckte_Federn'))
os.environ.setdefault('G6D_VARIANT', 'V4e')
import gehaeuse_zylinder as gz                     # Röhre, Gewinde, Platte, Klotz, Hilfsfunktionen
import spiralfeder as sf
sf.PINS = False

cyl, ring, box, sector, polar, rbox = gz.cyl, gz.ring, gz.box, gz.sector, gz.polar, gz.rbox
R_IN, R_OUT, R_PART = gz.R_IN, gz.R_OUT, gz.R_PART

# ---------------- Bewegung
PRESS, PULL, SHIFT, TILT = 6.0, 4.0, 7.0, 9.0
# Obere Feder: 'kegel' (V5b, Standard) = wie die untere, außen tief eingespannt, Nabe 6 mm höher;
# 'flach' = V5 vom 23.12. mittags (72,7 mm). Umschalten: G6D_V5_OBEN=flach
UPPER = os.environ.get('G6D_V5_OBEN', 'kegel')
CONE_UP = UPPER == 'kegel'

# ---------------- Federn (V5-Optimierung, Federabstand 36,2)
SPR_LO = (363.0, 1.66)                 # Umschlingung, Armbreite unten (Kegel)
SPR_UP = (357.5, 1.23)                 # oben (flach)
SPR_T = 3.0
R_HUB, R_RIM = 6.0, 25.0
RIM_T = 4.0                            # Rand der unteren Feder steht auf dem Klotz (16..20)
HUB_COLLAR_H, HUB_COLLAR_R = (10.0 if os.environ.get("G6D_V5_OBEN", "kegel") == "kegel" else 4.0), 6.0  # Nabenhals unten: Sechskant 13 mm (V5b) bzw. 7 mm lang, Stift gleitet beim Ziehen darin
CONE_D = PRESS                         # Nabe 6 mm über dem Rand: gedrückt liegt die Feder flach


def cone_w(r):
    """Biegelinie eines eingespannt-geführten Arms: Hub der Feder bei Radius r, wenn die Nabe CONE_D wandert."""
    xi = np.clip((R_RIM - np.asarray(r, float)) / (R_RIM - R_HUB), 0.0, 1.0)
    return CONE_D * (3 * xi**2 - 2 * xi**3)


# ---------------- Höhenkette
LID_T, BLOCK_H = gz.LID_T, gz.BLOCK_H
Z_BTOP = LID_T + BLOCK_H                       # 16 Klotz oben
Z_SPR0 = Z_BTOP + 1.0                          # 17 Unterseite Arme am Rand
Z_HUB0 = Z_SPR0 + CONE_D                       # 23 Nabe unten (= Stiftende)
Z_HUB1 = Z_HUB0 + SPR_T + HUB_COLLAR_H         # 30 Nabenhals oben
BAT = (46.0, 10.0, 25.0)                       # tangential x radial x hoch (hochkant auf der langen Kante)
BAT_Y0 = -25.0                                 # Außenfläche Akku (vorne), Ecken in Wandtaschen
BAT_R_IN = 15.0                                # Innenfläche Akku: y = -15
Z_BAT0 = Z_SPR0 + float(cone_w(BAT_R_IN)) + SPR_T + 1.0
Z_BAT1 = Z_BAT0 + BAT[2]
SPR_CL_TOP = 4.0                               # Akku-Oberkante bis Unterseite obere Feder
PCB_GAP = 7.5                                  # Platinen-Unterkante bis Unterseite obere Feder
PCB_T = 1.6
Z_PCB = Z_BAT1 + SPR_CL_TOP - PCB_GAP           # Platine wie V5 (45,74)
GY273 = (18.5, 13.5, 1.6)
SENS_TOP = Z_PCB + PCB_T + GY273[2] + 0.9        # Oberkante Sensormodul (Chip)
if CONE_UP:
    Z_SPR1 = max(SENS_TOP, Z_BAT1) + 0.5         # Rand knapp über Sensoren/Akku: ganz gedrückt liegt der Kegel flach
else:
    Z_SPR1 = Z_BAT1 + SPR_CL_TOP                 # Unterseite obere Feder (flach)
UP_D = CONE_D if CONE_UP else 0.0               # Nabe der oberen Feder über ihrem Rand
Z_UHUB0 = Z_SPR1 + UP_D                          # Unterseite obere Nabe
Z_UHUB1 = Z_UHUB0 + SPR_T
COLLAR_T, COLLAR_RI = 2.0, 27.0
Z_TUBE_TOP = Z_SPR1 + SPR_T + COLLAR_T
KNOB_GAP = PRESS + 0.5                         # Luft Knopf über oberer Feder (Drücken 6)
Z_KNOB = Z_SPR1 + SPR_T + KNOB_GAP
KNOB_D, KNOB_H, KNOB_CH = 50.0, 6.0, 2.0       # MPU-Tasche 4 + Boden 2, unten 2 mm angeschrägt
PUCK_D, PUCK_H = 59.0, 4.0
Z_TOP = Z_KNOB + KNOB_H + PUCK_H
KNOB_UC_R0, KNOB_UC_H = float(os.environ.get('G6D_KNOB_R0', 12.0)), float(os.environ.get('G6D_KNOB_UC', 4.0))
MPU_POCKET = 3.0 if CONE_UP else 4.0           # Kegel: Boden 3 mm für die Madenschraube M2 (Nabe ist nur 0,5 mm hoch)
SPACING = Z_SPR1 - Z_SPR0

# ---------------- Bauteile innen
XIAO = (21.0, 17.8, 1.2)                       # Platine: lang (tangential, x), hoch (z), dick
XIAO_COMP = 3.3                                # Bauteile + USB-Buchse zur Mitte hin
XIAO_Y1 = 26.0                                 # Außenfläche Platine (hinten an der Wand)
XIAO_X0 = -6.0                                 # linke Kante; USB-C am rechten Ende, Stecker kommt tangential von rechts
USB = (7.5, 9.0, 3.2)                          # Buchse: lang (x), breit (z), dick (y)
USB_OPEN = (14.0, 8.0)                         # Öffnung für die Steckerhülle (z, y)
ANT_R, ANT_A0, ANT_A1, ANT_H, ANT_T = 28.7, 117.0, 191.0, 20.3, 0.2
SENS_ANG, SENS_R = (350.0, 90.0, 190.0), 20.8
GY273 = (18.5, 13.5, 1.6)                      # tangential, radial, dick
if CONE_UP:
    MAG_D, MAG_H, MAG_R = 2.0, 1.5, 22.0       # V5b: Ø2×1,5 tangential, oben im Knopf, halb im Puck (Abstand 17,85 zum Sensor)
    MAG_ZC = 49.39 + 17.85                     # Magnetmitte (Sensorhöhe V5 + Abstand der Option)
else:
    MAG_D, MAG_H, MAG_R = 1.5, 1.0, 20.0       # V5: Ø1,5×1, tangential magnetisiert liegend (magnetsim: max 7,1 G)
    MAG_ZC = None
MAG_ANG = (90.0, 210.0, 330.0)                 # Magnete symmetrisch, Sensoren asymmetrisch
GY521 = (21.2, 16.4, 1.6)
STEM_R = 3.25                                  # Ø6,5 zwischen den Federn
SHOULDER_R, SHOULDER_H = 5.0, 1.5              # Schultern: unter oberer Nabe (Ziehen) und über unterem Nabenhals (Drücken)
PCB_HOLE_R = STEM_R + SHIFT                    # Seitenanschlag ±7 am Platinenloch
PCB_FRONT_Y = -(BAT_R_IN - 1.0)                # Platine vorne offen: Akku ragt durch
HUB_R, GRUB_D = 5.75, 1.6
RIB_ANG, RIB_W, RIB_D = (0.0, 200.0), 3.0, 1.5
SLEEVE_RI = 27.6
HEX = sf.HEX_V4C


def tube():
    t = ring(R_IN, R_OUT, Z_TUBE_TOP)
    t -= cyl(R_IN + gz.THREAD_D, gz.THREAD_H)
    t += gz.thread_tooth(*gz.THR_TUBE, phase=gz.THR_P / 2)
    t += ring(COLLAR_RI, R_OUT - 0.1, COLLAR_T, Z_SPR1 + SPR_T)
    t += gz.cone(gz.COLLAR_FLAT, R_IN + 0.01, Z_SPR1 + SPR_T - gz.COLLAR_CH, Z_SPR1 + SPR_T + 0.01, up=True)
    for a in RIB_ANG:                                                   # Rippennuten von unten bis unter die Kragenschräge
        t -= Rot(0, 0, a) * Pos(R_IN + RIB_D / 2, 0, 0) * Box(RIB_D + 0.9, RIB_W + 0.4, Z_SPR1 + SPR_T - gz.COLLAR_CH, align=(Align.CENTER, Align.CENTER, Align.MIN))
    t -= battery_slots()
    t -= usb_cut()
    return fillet(t.edges().group_by(Axis.Z)[-1].filter_by(GeomType.CIRCLE).sort_by(SortBy.RADIUS)[-1:], 0.8)


def battery_slots():
    """Akku-Ecken laufen in Nuten der Röhrenwand (von unten offen, zum Einschieben), Restwand >= 1 mm."""
    return box(BAT[0] + 0.6, BAT[1] + 0.6, Z_BAT1 + 0.3, 0, BAT_Y0 + BAT[1] / 2, 0)


def usb_y(): return XIAO_Y1 - XIAO[2] - USB[2] / 2
def usb_z(): return Z_BAT0 + 0.8 + USB[1] / 2


def usb_cut():
    """Öffnung tangential durch die Wand (Stecker kommt von rechts)."""
    x0 = XIAO_X0 + XIAO[0] - 1.0
    return box(R_OUT + 5 - x0, USB_OPEN[1], USB_OPEN[0], (x0 + R_OUT + 5) / 2, usb_y(), usb_z() - USB_OPEN[0] / 2)


def usb_plug():
    """Prüfkörper: Metallteil 8,4x2,6 in der Buchse, Hülle 12,35x6,5 ab 0,5 mm vor der Buchse."""
    x1 = XIAO_X0 + XIAO[0] + 1.2
    return box(6.5, 2.6, 8.4, x1 - 6.5 / 2 + 6.5, usb_y(), usb_z() - 4.2) + box(20, 6.5, 12.35, x1 + 0.5 + 10, usb_y(), usb_z() - 12.35 / 2)


def lid(relaxed=False): return gz.lid(relaxed)
def block(): return gz.block()


def battery(): return box(BAT[0], BAT[1], BAT[2], 0, BAT_Y0 + BAT[1] / 2, Z_BAT0)


def xiao():
    y1 = XIAO_Y1
    b = box(XIAO[0], XIAO[2], XIAO[1], XIAO_X0 + XIAO[0] / 2, y1 - XIAO[2] / 2, Z_BAT0)                  # Platine hochkant
    b += box(14, 2.0, 12, XIAO_X0 + 9, y1 - XIAO[2] - 1.0, Z_BAT0 + 3)                                  # Bauteile/Schirm
    b += box(USB[0], USB[2], USB[1], XIAO_X0 + XIAO[0] - USB[0] / 2 + 1.2, usb_y(), usb_z() - USB[1] / 2)  # USB-C
    return b


def antenna(): return sector(ANT_R - ANT_T / 2, ANT_R + ANT_T / 2, ANT_H, Z_BAT0, ANT_A0, ANT_A1)


def ribs(z, h):
    out = None
    for a in RIB_ANG:
        r = Rot(0, 0, a) * Pos((R_PART - 0.6 + R_IN + RIB_D) / 2, 0, z) * Box(R_IN + RIB_D - R_PART + 0.6, RIB_W, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
        out = r if out is None else out + r
    return out


def hex_hole(t, z=0.0): return Pos(0, 0, z) * gz.hex_hole(t)


def cone_shell(z0=None, rim_out=R_RIM + 0.6):
    """Rotationskörper: Unterseite folgt der Biegelinie (Kegel), Dicke SPR_T; innen die Nabe. z0: Unterseite am Rand."""
    z0 = Z_SPR0 if z0 is None else z0
    rr = np.linspace(R_HUB, R_RIM, 40)
    bot = [(float(r), z0 + float(cone_w(r))) for r in rr]
    top = [(r, z + SPR_T) for r, z in bot][::-1]
    pts = [(0.0, z0 + CONE_D)] + bot + [(rim_out, z0), (rim_out, z0 + SPR_T)] + top + [(0.0, z0 + CONE_D + SPR_T)]
    with BuildSketch(Plane.XZ) as sk:
        Polygon(*pts, align=None)
    return revolve(sk.sketch, Axis.Z)


def spiral_lower():
    arms = Pos(0, 0, Z_BTOP - 1) * extrude(sf.spiral_layer_2d(SPR_LO[0], w=SPR_LO[1]), Z_HUB1 - Z_BTOP + 2)
    p = arms & cone_shell()
    p += ring(R_RIM - 0.2, R_PART, RIM_T, Z_BTOP)                                     # Rand steht auf dem Klotz
    p += cyl(HUB_COLLAR_R, HUB_COLLAR_H, Z_HUB0 + SPR_T)                                  # Nabenhals
    p -= hex_hole(Z_HUB1 - Z_HUB0, Z_HUB0)
    p += ribs(Z_BTOP, RIM_T)
    p -= sector(SLEEVE_RI - 0.1, ANT_R + 0.3, RIM_T + 1, Z_BTOP + RIM_T - 0.5, ANT_A0 - 2, ANT_A1 + 2)   # Antennenfuß
    return p


def spiral_upper():
    if CONE_UP:   # Kegel wie unten: Rand auf Z_SPR1, Nabe 6 mm höher
        p = Pos(0, 0, Z_SPR1 - 1) * extrude(sf.spiral_layer_2d(SPR_UP[0], w=SPR_UP[1]), UP_D + SPR_T + 2)
        p &= cone_shell(Z_SPR1, R_RIM + 0.3)
    else:
        p = Pos(0, 0, Z_SPR1) * extrude(sf.spiral_layer_2d(SPR_UP[0], w=SPR_UP[1]), SPR_T)
    p += ring(R_RIM, R_PART, SPR_T, Z_SPR1)
    p &= cyl(R_PART, 200, -50)
    p -= hex_hole(SPR_T, Z_UHUB0)
    p += ribs(Z_SPR1, SPR_T - gz.COLLAR_CH)
    return p - Pos(0, 0, -0.3) * gz.cone(gz.COLLAR_FLAT, R_IN + 0.01, Z_SPR1 + SPR_T - gz.COLLAR_CH, Z_SPR1 + SPR_T + 0.31, up=True)


def sleeve():
    """Einsatz zwischen den Federn: Wand R27,6..30,1 vom Rand der unteren Feder bis unter die Platine.
    Vorne für den Akku offen, Antennennut, XIAO-Tasche, Halter für Akku (innen) und XIAO (unten)."""
    z0, z1 = Z_BTOP + RIM_T, Z_PCB
    s = ring(SLEEVE_RI, R_PART, z1 - z0, z0)
    s += ribs(z0, z1 - z0)
    s -= box(BAT[0] + 0.6, BAT[1] + 0.6, 100, 0, BAT_Y0 + BAT[1] / 2, z0 - 1)            # Akku-Durchgang
    s += (box(BAT[0] + 3.0, 1.6, z1 - z0, 0, BAT_Y0 + BAT[1] + 0.3 + 0.8, z0) & cyl(R_PART, 100, 0)) - cone_clear()   # Stützwand innen am Akku
    s -= box(BAT[0] - 8, 2, 30, 0, BAT_Y0 + BAT[1] + 1.1, Z_BAT0 + 4)                      # Fenster (Gewicht, Kabel)
    s += box(BAT[0] + 3.0, BAT[1] + 2.0, Z_BAT0 - z0, 0, BAT_Y0 + BAT[1] / 2 + 0.3, z0) & cyl(R_PART, 100, 0) - cone_clear()  # Akku-Auflage
    xb = box(XIAO[0] + 0.6, XIAO[2] + XIAO_COMP + 0.6, 100, XIAO_X0 + XIAO[0] / 2, XIAO_Y1 - (XIAO[2] + XIAO_COMP) / 2, z0 - 1)
    s -= xb                                                                                 # XIAO-Tasche (von unten einschieben)
    s += (box(XIAO[0] + 4, XIAO[2] + XIAO_COMP + 2, Z_BAT0 - z0, XIAO_X0 + XIAO[0] / 2, XIAO_Y1 - (XIAO[2] + XIAO_COMP) / 2, z0) & cyl(R_PART, 100, 0)) - cone_clear()
    s -= sector(SLEEVE_RI - 0.1, ANT_R + 0.3, ANT_H + 2, Z_BAT0 - 1, ANT_A0 - 2, ANT_A1 + 2)  # Antennennut
    s -= usb_cut()
    s &= cyl(R_PART, 200, -50)
    return s


def cone_clear():
    """Freiraum über der unteren Feder: Ruhelage + 1 mm, V5b 1,6 mm (Ziehen bewegt nur die obere Feder)."""
    rr = np.linspace(0, R_RIM + 0.5, 30)
    m = 1.6 if CONE_UP else 1.0                     # V5b: Kippen bis 16,7° biegt die Arme vorne höher
    pts = [(0.0, Z_BTOP)] + [(float(r), Z_SPR0 + float(cone_w(r)) + SPR_T + m) for r in rr] + [(R_RIM + 0.5, Z_BTOP)]
    with BuildSketch(Plane.XZ) as sk:
        Polygon(*pts, align=None)
    return revolve(sk.sketch, Axis.Z) + cyl(HUB_COLLAR_R + SHIFT + 0.8, Z_HUB1 + SHOULDER_H + 1 - Z_BTOP, Z_BTOP)


def pcb():
    c = cyl(R_PART - 0.2, PCB_T, Z_PCB) - cyl(PCB_HOLE_R, PCB_T, Z_PCB)
    c -= box(80, 40, PCB_T + 2, 0, PCB_FRONT_Y - 20, Z_PCB - 1)
    for a in RIB_ANG: c += ribs(Z_PCB, PCB_T) & cyl(R_IN + 2, 100, 0) & (Rot(0, 0, a) * box(10, 10, 100, 30, 0, 0))
    return c


def ring_upper():
    """Ring zwischen Platine und oberer Feder (hält die Platine), vorne für den Akku ausgespart."""
    z0, z1 = Z_PCB + PCB_T, Z_SPR1
    r = ring(SLEEVE_RI, R_PART, z1 - z0, z0) + ribs(z0, z1 - z0)
    r -= box(BAT[0] + 0.6, BAT[1] + 0.6, 100, 0, BAT_Y0 + BAT[1] / 2, z0 - 1)
    for a in SENS_ANG:
        r -= Rot(0, 0, a) * Pos(SENS_R, 0, z0 - 0.1) * Box(GY273[1] + 1.0, GY273[0] + 1.0, GY273[2] + 0.6, align=(Align.CENTER, Align.CENTER, Align.MIN))   # Taschen für die Module
    return r & cyl(R_PART, 200, -50)


def sensor(a):
    m = Pos(SENS_R, 0, 0) * Box(GY273[1], GY273[0], GY273[2], align=(Align.CENTER, Align.CENTER, Align.MIN))
    m += Pos(SENS_R, 0, GY273[2]) * Box(3, 3, 0.9, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return Rot(0, 0, a) * Pos(0, 0, Z_PCB + PCB_T) * m


Z_SENS = Z_PCB + PCB_T + GY273[2] + 0.45


def stem():
    """Stift (Druckteil): SW7 im unteren Nabenhals (gleitet beim Ziehen), Schulter darüber (Drücken),
    Ø6,5 zwischen den Federn, Schulter unter der oberen Nabe (Ziehen), SW7 durch obere Nabe bis in die Knopfnabe."""
    r1, r0 = gz.STEM_CORNER_R, gz.STEM_CORNER_R - gz.STEM_LEAD
    top = Z_KNOB + MPU_POCKET_FLOOR() - 0.3 if CONE_UP else Z_KNOB - 0.3    # Kegel: Sechskant bis in die Knopfplatte
    zu = Z_UHUB0
    s = Pos(0, 0, Z_HUB0) * sf.hex_prism(HEX, Z_HUB1 - Z_HUB0)
    s += cyl(SHOULDER_R, SHOULDER_H, Z_HUB1)
    s += cyl(STEM_R, zu - SHOULDER_H - Z_HUB1 - SHOULDER_H, Z_HUB1 + SHOULDER_H)
    s += cyl(SHOULDER_R, SHOULDER_H, zu - SHOULDER_H)
    s += Pos(0, 0, zu) * sf.hex_prism(HEX, top - zu)
    env = Pos(0, 0, Z_HUB0) * Cone(r0, r1, gz.STEM_LEAD, align=(Align.CENTER, Align.CENTER, Align.MIN)) + cyl(r1, Z_HUB1 - Z_HUB0 - gz.STEM_LEAD, Z_HUB0 + gz.STEM_LEAD)
    env += cyl(SHOULDER_R + 0.1, zu - Z_HUB1, Z_HUB1)
    env += cyl(r1, top - zu - gz.STEM_LEAD, zu) + Pos(0, 0, top - gz.STEM_LEAD) * Cone(r1, r0, gz.STEM_LEAD, align=(Align.CENTER, Align.CENTER, Align.MIN))
    s &= env
    s -= cyl(2.0, top - zu + 6, zu - 6)                                            # Kabelloch Ø4 (MPU-Litzen) von oben
    s -= Pos(0, 0, zu - 5) * Rot(0, 90, 90) * Cylinder(2.0, 6, align=(Align.CENTER, Align.CENTER, Align.MIN))  # Austritt nach hinten zum XIAO
    return s


def knob():
    """Knopf 6 mm: Nabe (Sechskant, Madenschraube M2 Messing) auf der oberen Federnabe, Platte unten angeschrägt,
    Magnettaschen von oben, MPU-Tasche oben, Litzenloch."""
    zb = Z_UHUB1
    if CONE_UP:   # Unterseite ab R12 kegelig hoch (4 mm am Rand): mehr Kippen, auch beim Drücken
        pts = [(0, Z_KNOB), (KNOB_UC_R0, Z_KNOB), (KNOB_D / 2, Z_KNOB + KNOB_UC_H), (KNOB_D / 2, Z_KNOB + KNOB_H), (0, Z_KNOB + KNOB_H)]
    else:
        pts = [(0, Z_KNOB), (KNOB_D / 2 - KNOB_CH, Z_KNOB), (KNOB_D / 2, Z_KNOB + KNOB_CH), (KNOB_D / 2, Z_KNOB + KNOB_H), (0, Z_KNOB + KNOB_H)]
    with BuildSketch(Plane.XZ) as sk:
        Polygon(*pts, align=None)
    k = revolve(sk.sketch, Axis.Z)
    k += cyl(HUB_R, Z_KNOB - zb + 0.01, zb)
    zh = Z_KNOB + MPU_POCKET_FLOOR() if CONE_UP else Z_KNOB               # Sechskant-Aufnahme: Kegel bis in die Platte
    k -= Pos(0, 0, zb) * sf.hex_prism(gz.ob.HEX_HOLE, zh - zb)
    k -= cyl(2.0, 20, zb)
    k -= Pos(0, 0, Z_KNOB + KNOB_H - MPU_POCKET) * Box(GY521[0] + 0.4, GY521[1] + 0.4, MPU_POCKET, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for a in MAG_ANG:                                                              # liegende Tasche, von oben eingelegt
        k -= _mag(a, MAG_D + 0.2, MAG_H + 0.2)
        x, y = polar(MAG_R, a)
        k -= Pos(x, y, mag_zc()) * Rot(0, 0, a) * Box(MAG_D + 0.2, MAG_H + 0.2, KNOB_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    zg = Z_KNOB + MPU_POCKET_FLOOR() / 2 if CONE_UP else zb + (Z_KNOB - zb) / 2   # Madenschraube M2 radial
    k -= Pos(0, (HUB_R + 2.5) / 2 if not CONE_UP else 6.5, zg) * Rot(90, 0, 0) * Cylinder(GRUB_D / 2, HUB_R + 0.5 if not CONE_UP else 9.0)
    return k


def MPU_POCKET_FLOOR(): return KNOB_H - MPU_POCKET


def mag_zc(): return MAG_ZC if MAG_ZC is not None else Z_KNOB + 1.0 + MAG_D / 2


def _mag(a, d, h):
    """Magnet liegend, Achse tangential, Unterkante 1 mm über der Knopf-Unterseite."""
    x, y = polar(MAG_R, a)
    return Pos(x, y, mag_zc()) * Rot(0, 0, a) * Rot(90, 0, 0) * Cylinder(d / 2, h)


def magnets(): return [_mag(a, MAG_D, MAG_H) for a in MAG_ANG]
def mpu():
    z = Z_KNOB + KNOB_H - MPU_POCKET + 0.2
    return box(GY521[0], GY521[1], GY521[2], 0, 0, z) + box(4, 4, 0.9, 0, 0, z + GY521[2])


def puck():
    p = cyl(PUCK_D / 2, PUCK_H, Z_KNOB + KNOB_H)
    p = fillet(p.edges().group_by(Axis.Z)[-1], 1.5)
    for a in MAG_ANG: p -= _mag(a, MAG_D + 0.2, MAG_H + 0.2)                  # Magnete ragen in den Puck
    return p


MOVING = ['Z13_Stift', 'Z15_Knopf', 'Z16_GY521', 'Z19_Magnet_1', 'Z19_Magnet_2', 'Z19_Magnet_3', 'Z20_Puck']
FIXED = ['Z1_Roehre', 'Z3_Eisenklotz', 'Z4_Einsatz', 'Z5_Akku', 'Z6_XIAO', 'Z7_Antenne', 'Z10_Sensorplatine', 'Z11_Ring_oben',
         'Z18_GY273_1', 'Z18_GY273_2', 'Z18_GY273_3']


def parts():
    p = {'Z1_Roehre': tube(), 'Z2_Gewindeplatte': lid(), 'Z3_Eisenklotz': block(), 'Z4_Einsatz': sleeve(),
         'Z5_Akku': battery(), 'Z6_XIAO': xiao(), 'Z7_Antenne': antenna(), 'Z8_Kegelfeder_unten': spiral_lower(),
         'Z10_Sensorplatine': pcb(), 'Z11_Ring_oben': ring_upper(), 'Z12_Spirale_oben': spiral_upper(), 'Z13_Stift': stem(),
         'Z15_Knopf': knob(), 'Z16_GY521': mpu(), 'Z20_Puck': puck()}
    for i, a in enumerate(SENS_ANG): p[f'Z18_GY273_{i+1}'] = sensor(a)
    for i, m in enumerate(magnets()): p[f'Z19_Magnet_{i+1}'] = m
    return p


PRINT = ['Z1_Roehre', 'Z2_Gewindeplatte', 'Z4_Einsatz', 'Z8_Kegelfeder_unten', 'Z11_Ring_oben', 'Z12_Spirale_oben', 'Z13_Stift', 'Z15_Knopf', 'Z20_Puck']


def moved(shape, kind, s):
    """Starrkörperbewegung der beweglichen Gruppe (Stift, Knopf, Puck ...). Kippen um die Mitte zwischen den Federn."""
    zc = (Z_SPR0 + Z_SPR1) / 2
    if kind == 'z': return Pos(0, 0, s) * shape
    if kind == 'x': return Pos(s, 0, 0) * shape
    if kind == 'y': return Pos(0, s, 0) * shape
    if kind == 'rx': return Pos(0, 0, zc) * Rot(s, 0, 0) * Pos(0, 0, -zc) * shape
    if kind == 'ry': return Pos(0, 0, zc) * Rot(0, s, 0) * Pos(0, 0, -zc) * shape


def collisions(P, names=None):
    names = names or list(P)
    bad = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            try: v = (P[names[i]] & P[names[j]]).volume
            except Exception: v = 0
            if v > 0.01: bad.append((names[i], names[j], round(v, 3)))
    return bad


def motion_check(P):
    """Bewegliche Gruppe in die Grenzlagen fahren, gegen alle festen Teile prüfen (Federn verformen sich, nicht geprüft)."""
    res = {}
    cases = [('z', -PRESS), ('z', PULL)] + [(k, s) for k in ('x', 'y') for s in (-SHIFT + 0.3, SHIFT - 0.3)] + [(k, s) for k in ('rx', 'ry') for s in (-TILT, TILT)]
    for kind, s in cases:
        hits = []
        for m in MOVING:
            mm = moved(P[m], kind, s)
            for f in FIXED:
                try: v = (mm & P[f]).volume
                except Exception: v = 0
                if v > 0.01: hits.append((m, f, round(v, 2)))
        res[f'{kind} {s:+.1f}'] = hits
    return res


def stop_check(P):
    """Seitenanschlag: Stift bei ±7,3 muss an der Platine anliegen."""
    return {s: round((Pos(s, 0, 0) * P['Z13_Stift'] & P['Z10_Sensorplatine']).volume, 2) for s in (SHIFT + 0.3, -(SHIFT + 0.3))}


def summary():
    return dict(Gesamthoehe=round(Z_TOP, 1), Federabstand=round(SPACING, 1), Z_SPR0=Z_SPR0, Z_HUB0=Z_HUB0, Z_BAT0=round(Z_BAT0, 2),
                Z_BAT1=round(Z_BAT1, 2), Z_PCB=round(Z_PCB, 2), Z_SPR1=round(Z_SPR1, 2), Z_KNOB=round(Z_KNOB, 2), Z_SENS=round(Z_SENS, 2),
                Magnet_ueber_Sensor=round(mag_zc() - Z_SENS, 2), Obere_Feder=UPPER)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'v5'
    os.makedirs(out, exist_ok=True)
    print(summary())
    P = parts()
    print('Kollisionen Ruhelage', collisions(P))
    P['Z_USB_Stecker'] = usb_plug()
    print('USB-Stecker', [(n, round((P['Z_USB_Stecker'] & P[n]).volume, 2)) for n in ('Z1_Roehre', 'Z4_Einsatz', 'Z6_XIAO') if (P['Z_USB_Stecker'] & P[n]).volume > 0.01])
    del P['Z_USB_Stecker']
    print('Bewegung', motion_check(P))
    print('Seitenanschlag', stop_check(P))
    P['Z2_Gewindeplatte'] = lid(relaxed=True)
    for n in PRINT:
        export_stl(P[n], f'{out}/{n}.stl', tolerance=0.05, angular_tolerance=0.2)
    P['Z2_Gewindeplatte'] = lid()
    export_step(Compound(list(P.values())), f'{out}/Galaxy6D_V5{"b" if CONE_UP else ""}.step')

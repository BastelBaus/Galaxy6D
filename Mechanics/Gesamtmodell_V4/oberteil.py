"""Galaxy6D Gesamtmodell V4, obere Hälfte: Sensorebene und Knopf-Gerüst.

Stapel (z ab Unterkante Fußring, Federteile aus gedruckte_Federn/spiralfeder.py):
  V4c (H20): Fußring 0-6 | untere Spirale 6-8   | Zwischenring 8-26   | obere Spirale 26-28   | Hülse | Knopf ab 34
  V4d (H24): Fußring 0-6 | untere Spirale 6-8,4 | Zwischenring 8,4-30 | obere Spirale 30-32,4 | Hülse | Knopf ab 38,4
  V4e (H24, Standard): Fußring 0-6 | untere Spirale 6-9 | Zwischenring 9-30 (S33, hier geteilt) | obere Spirale 30-33
             | Hülse 33-39 | Knopf ab 39; alles Ø72,4 mit 3 Schrauben M2,5, Kabelkanal 90° in der Wand
  Variante: G6D_VARIANT=V4c|V4d|V4e python oberteil.py ...  (z-Angaben unten für V4c)
Dieses Skript ersetzt den Zwischenring durch zwei Hälften mit einer Trägerscheibe dazwischen
und baut das Knopf-Gerüst (MPU6050, Magnete, Befestigung für den eigentlichen Knauf).

  O1_Zwischenring_unten      z  8,0-13,5  unten Löcher für die Fußring-Stifte, oben Stifte durch die Trägerscheibe
  (V4e: O2 ist die Sensorplatine Ø58/Ø17,2 x 1,6 in einer Stufe des unteren Rings, Module auf R18, Tasche R27 im oberen Ring)
  O2_Traegerscheibe          z 13,5-15,5  Ø59/Ø16, 3 Aufnahmen für GY-273 (tangential, Mitte R15) mit Zapfen;
                                          Litzen laufen in einer Außennut (90°) über Ring, Spirale und Fußring nach unten
  O3_Zwischenring_oben       z 15,5-26,0  unten Löcher, oben Stifte für die obere Spirale (wie spacer())
  O4_Knopf_Geruest           z 34-46      SW7,25-Loch für den Stift, Kabelkanal Ø3,2, MPU-Tasche von oben,
                                          3 Magnettaschen Ø4,2 (R20, Mitte z 43), 3 Bohrungen für Einschmelzmuttern M2,5
  X1_GY273 / X2_GY521 / X3_Magnet          nur zur Ansicht

Maße der Module: GY-273 aus GrabCAD-STEP (13,5 x 18,5 x 1,6, Bohrungen Ø3,5 im Abstand 8),
GY-521 typisch 21,2 x 16,4 x 1,6 (bitte nachmessen).
Magnete Ø4 x 1,5, axial, einer umgedreht: magnetsim.py ergibt bei 6 mm Knopfweg max. 6,3 G (8-G-Bereich ok).

python oberteil.py <ausgabeordner> [teil ...]
"""
import math, sys, os
from build123d import *

# Stapel: Variante wählen mit Umgebungsvariable G6D_VARIANT=V4c (H20, Scheibe 2,0) oder V4d (H24, Scheibe 2,4)
VARIANTS = {'V4c': dict(H=20.0, T=2.0, pin_d=3.0, hole_cl=0.15),
            'V4d': dict(H=24.0, T=2.4, pin_d=2.7, hole_cl=0.40),    # V4d: lockere Stifte Ø2,7 in Löchern Ø3,5
            'V4e': dict(H=24.0, T=3.0, pin_d=2.7, hole_cl=0.40)}    # V4e: Ringe Ø72,4, Zwischenring = spacer_full() geteilt
VARIANT = os.environ.get('G6D_VARIANT', 'V4e')
_v = VARIANTS[VARIANT]
FOOT, DISC_T, GAP = 6.0, _v['T'], 6.0
Z_SPACER0 = FOOT + DISC_T                      # Oberkante untere Spirale
Z_SPACER1 = FOOT + _v['H']                     # Unterkante obere Spirale
Z_SPLIT = Z_SPACER0 + 5.5                     # Teilung des Zwischenrings, 5,5 mm über der unteren Spirale (Stiel bewegt sich dort am wenigsten)
if VARIANT == 'V4e':                            # Sensorplatine 1,6 in einer Stufe des unteren Rings, außen nur Kunststoff
    CARRIER_T = 1.6; Z_CARRIER = Z_SPLIT - CARRIER_T
    PCB_OD, PCB_SEAT, POCKET_R, POCKET_H = 58.0, 29.2, 27.0, 3.0
else:                                           # gedruckte Trägerscheibe 2 mm zwischen den Ringhälften
    CARRIER_T = 2.0; Z_CARRIER = Z_SPLIT
Z_KNOB = Z_SPACER1 + DISC_T + GAP
RING_IN, RING_OUT = 25.0, 29.5
PIN_D, PIN_H, PIN_R, PIN_ANG = _v['pin_d'], 2.5, 27.25, (30, 150, 270)
HOLE_CL, SOCK = _v['hole_cl'], 3.0
# Trägerscheibe / Sensoren
CARRIER_ID = 24.0 if VARIANT == 'V4e' else 16.0   # V4e: Ø24 (Stab braucht Ø16,1; Module ab R14)
CABLE_IN_ANG, CABLE_IN_R, CABLE_IN_D = 125.0, 24.3, 2.8   # Litzenbündel Platine -> XIAO, durch eine Aussparung im festen Rand von Spirale/Fußring (bis R26,2)
CABLE_NOTCH_R = 26.2
CABLE_NOTCH_W = CABLE_IN_D + 0.6
GY273 = (18.5, 13.5, 1.6)          # tangential x radial x dick
GY273_R = 20.8 if VARIANT == 'V4e' else 15.0     # Mitte Modul (V4e: Ecken R29,0 in Einzeltaschen der Ringwand)
# V4e: Sensoren mittig zwischen den Schrauben (30/150/270, Schraube 270 = vorne, USB-C hinten 90)
GY273_ANG = (90, 210, 330)
GY273_HOLES = ((6.3, -4.0), (6.3, 4.0))     # (tangential, radial) relativ Modulmitte, aus STEP
GY273_PADS_U = -7.95              # Lötaugen (5x 2,54) an der anderen kurzen Kante
PEG_D, PEG_H = 3.2, 2.0
# Knopf
KNOB_D, KNOB_H = 50.0, 12.0
HEX_HOLE, HEX_DEPTH = 7.25, 6.0
BORE = 3.2
GY521 = (21.2, 16.4)
MPU_DEPTH = 4.0
MAG_D, MAG_H = 4.0, 1.5
MAG_R = 22.0 if VARIANT == 'V4e' else 20.0
Z_SENS = Z_CARRIER + CARRIER_T + 1.6 + 0.45  # Chipmitte
MAG_ZC = Z_SENS + (27.0 if VARIANT == 'V4e' else 25.5)   # gedrückt (6 mm) noch >= 19,5 mm Abstand -> max. ca. 7 G (magnetsim.py)
INSERT_D, INSERT_DEPTH, INSERT_R, INSERT_ANG = 3.6, 5.0, 21.0, (30, 150, 270)
PUCK_ANG, PUCK_R = 270.0, 12.0                               # Puck: EINE Schraube M3x12 Messing von unten, Mutter im Puck
PUCK_SCREW_D, PUCK_CBORE_D, PUCK_CBORE_H = 3.4, 6.2, 4.5   # Durchgang, Senkung von unten (Kopf 1,5 versenkt)
PUCK_KEY_W, PUCK_KEY_R, PUCK_KEY_Z0 = 6.2, 23.0, 5.0        # Nut außen bei 270° für die Nase des Pucks (ab Z_KNOB+5, oben offen)
GRUB_D, GRUB_Z, GRUB_CL, GRUB_R_CL = 1.6, 2.0, 2.2, 9.0                                  # Madenschraube M2 aus MESSING (nicht magnetisch!), Kernloch, Sicherung auf dem Stift


def cable_notch(h, z0):
    """Aussparung im festen Innenrand (Ring, Spirale, Fußring) für das Litzenbündel, R bis CABLE_NOTCH_R."""
    r0 = CABLE_IN_R - CABLE_IN_D / 2 - 2.0
    return Pos(0, 0, z0) * Rot(0, 0, CABLE_IN_ANG) * Pos((r0 + CABLE_NOTCH_R) / 2, 0, 0) * \
        Box(CABLE_NOTCH_R - r0, CABLE_NOTCH_W, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def cable_bundle(z_bot=-3.0):
    """Litzenbündel der Sensorplatine (Darstellung/Kollisionsprüfung): senkrecht von der Platinenunterseite ins Unterteil."""
    x, y = polar(CABLE_IN_R, CABLE_IN_ANG)
    return cyl(CABLE_IN_D / 2, Z_CARRIER - z_bot, z_bot, x, y)


def cyl(r, h, z=0, x=0, y=0):
    return Pos(x, y, z) * Cylinder(r, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def ring(z0, h, ri=RING_IN, ro=RING_OUT):
    return cyl(ro, h, z0) - cyl(ri, h, z0)


def polar(r, a):
    return r * math.cos(math.radians(a)), r * math.sin(math.radians(a))


def hex_prism(af, h, z=0):
    with BuildSketch() as sk:
        RegularPolygon(af / math.sqrt(3), 6)
    return Pos(0, 0, z) * extrude(sk.sketch, h)


def pins(z0, h):
    return [cyl(PIN_D / 2, h, z0, *polar(PIN_R, a)) for a in PIN_ANG]


def pin_holes(z0, h, d=PIN_D + 2 * HOLE_CL):
    return [cyl(d / 2, h, z0, *polar(PIN_R, a)) for a in PIN_ANG]


def local(u, v, ang, z=0):
    """Modulkoordinaten (u tangential, v radial ab Modulmitte auf GY273_R) -> global."""
    t = math.radians(ang); r = GY273_R + v
    return Pos(r * math.cos(t) - u * math.sin(t), r * math.sin(t) + u * math.cos(t), z)


def module_box(ang, sx, sy, h, z, du=0, dv=0):
    return local(du, dv, ang, z) * Rot(0, 0, ang - 90) * Box(sx, sy, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def _full_spacer_parts():
    """V4e: S33 (spacer_full) bei der Sensorebene in zwei Teile schneiden, die Trägerscheibe ersetzt 2 mm dazwischen."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gedruckte_Federn'))
    import spiralfeder as sf
    full = Pos(0, 0, Z_SPACER0) * sf.spacer_full(_v['H'], _v['T'])
    big = 200
    lo = full & Pos(0, 0, Z_SPACER0) * Box(big, big, Z_SPLIT - Z_SPACER0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    hi = full & Pos(0, 0, Z_SPLIT) * Box(big, big, big, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for a in sf.FULL_SCREW_ANG:      # Durchgang im unteren Teil, Gewinde nur oben -> Schraube zieht die Fuge zu (M2,5 x 50)
        lo -= cyl(sf.FULL_SCREW_D / 2, Z_SPLIT - Z_SPACER0, Z_SPACER0, *polar(sf.FULL_SCREW_R, a))
    lo -= cyl(PCB_SEAT, CARRIER_T, Z_CARRIER)                       # Stufe für die Platine (liegt auf R25-29)
    # kein Kabelkanal in der Wand mehr (spacer_full ohne Kanal): Sensorlitzen laufen innen, siehe CABLE_IN_*
    lo -= cable_notch(Z_CARRIER - Z_SPACER0, Z_SPACER0)
    lo -= cyl(PCB_SEAT, CARRIER_T, Z_CARRIER)                       # Stufe nach dem Füllen nochmal frei machen
    for a in GY273_ANG:                                             # Einzeltaschen für die Module (dazwischen klemmt der Ring die Platine)
        hi -= module_box(a, GY273[0] + 0.8, GY273[1] + 0.8, POCKET_H, Z_SPLIT)
    return sf, lo, hi


def spacer_lower():
    if VARIANT == 'V4e': return _full_spacer_parts()[1]
    h = Z_CARRIER - Z_SPACER0
    r = ring(Z_SPACER0, h)
    for x in pin_holes(Z_SPACER0, SOCK): r -= x
    for p in pins(Z_CARRIER, CARRIER_T + PIN_H): r += p        # Stifte gehen durch die Trägerscheibe in den oberen Ring
    r -= cable_groove(Z_SPACER0, h)
    return r


def carrier():
    if VARIANT == 'V4e':
        # Sensorplatine (Kontur für KiCad): Ø58/Ø17,2, 1,6 dick, Module flach aufgelötet
        c = cyl(PCB_OD / 2, CARRIER_T, Z_CARRIER) - cyl(CARRIER_ID / 2, CARRIER_T, Z_CARRIER)
        for a in GY273_ANG:
            for k in range(5):
                c -= local(GY273_PADS_U, (k - 2) * 2.54, a, Z_CARRIER) * Cylinder(0.5, CARRIER_T, align=(Align.CENTER, Align.CENTER, Align.MIN))
        return c
    else:
        c = cyl(RING_OUT, CARRIER_T, Z_CARRIER) - cyl(CARRIER_ID / 2, CARRIER_T, Z_CARRIER)
        for x in pin_holes(Z_CARRIER, CARRIER_T): c -= x
    zt = Z_CARRIER + CARRIER_T
    for a in GY273_ANG:
        # Aussparung unter den Lötaugen (Lötstellen, Litzen)
        c -= module_box(a, 3.0, 13.0, CARRIER_T, Z_CARRIER, du=GY273_PADS_U)
        for u, v in GY273_HOLES:                                   # Zapfen durch die Modulbohrungen
            c += local(u, v, a, zt) * Cylinder(PEG_D / 2, GY273[2] + PEG_H - 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    if VARIANT != 'V4e': c -= cable_groove(Z_CARRIER, CARRIER_T)
    return c


CABLE_ANG, CABLE_W, CABLE_D = 90, 3.0, 2.5   # Kabelnut außen in der Wand, gleiche Lage wie die Fußring-Durchführung


def cable_groove(z0, h):
    """Nut außen am Ring: die Sensor-Litzen laufen von der Trägerscheibe außen am Stapel nach unten."""
    return Pos(*polar(RING_OUT - CABLE_D / 2, CABLE_ANG), z0) * Rot(0, 0, CABLE_ANG) * \
        Box(CABLE_D, CABLE_W, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def spacer_upper():
    if VARIANT == 'V4e': return _full_spacer_parts()[2]
    z0 = Z_CARRIER + CARRIER_T; h = Z_SPACER1 - z0
    r = ring(z0, h)
    for x in pin_holes(z0, SOCK): r -= x
    for p in pins(Z_SPACER1, PIN_H): r += p
    return r


def knob_frame():
    k = cyl(KNOB_D / 2, KNOB_H, Z_KNOB)
    k = fillet(k.edges().group_by(Axis.Z)[0], 1.0)
    top = Z_KNOB + KNOB_H
    k -= hex_prism(HEX_HOLE, HEX_DEPTH, Z_KNOB)                     # Stift, sitzt am Lochgrund auf
    k -= cyl(BORE / 2, KNOB_H, Z_KNOB)                               # Kabel nach oben
    k -= Pos(0, 0, top - MPU_DEPTH) * Box(GY521[0] + 0.4, GY521[1] + 0.4, MPU_DEPTH, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k -= Pos(0, -GY521[1] / 2 + 1.5, top - MPU_DEPTH - 1.5) * Box(GY521[0], 3.0, 1.5, align=(Align.CENTER, Align.CENTER, Align.MIN))  # Platz Lötstellen Stiftleiste
    k -= Pos(0, -3.0, top - MPU_DEPTH - 1.5) * Box(BORE, 6.0, 1.5, align=(Align.CENTER, Align.CENTER, Align.MIN))  # Kanal Bohrung -> Lötaugen
    for i, a in enumerate(GY273_ANG):                                 # Magnete genau über den Sensoren
        x, y = polar(MAG_R, a)
        k -= cyl((MAG_D + 0.2) / 2, top - (MAG_ZC - MAG_H / 2), MAG_ZC - MAG_H / 2, x, y)
    px, py = polar(PUCK_R, PUCK_ANG)                                 # Puck: eine M3 von unten
    k -= cyl(PUCK_SCREW_D / 2, KNOB_H, Z_KNOB, px, py)
    k -= cyl(PUCK_CBORE_D / 2, PUCK_CBORE_H, Z_KNOB, px, py)
    k -= Rot(0, 0, PUCK_ANG) * Pos((PUCK_KEY_R + KNOB_D / 2 + 2) / 2, 0, Z_KNOB + PUCK_KEY_Z0) * Box(KNOB_D / 2 + 2 - PUCK_KEY_R, PUCK_KEY_W, KNOB_H, align=(Align.CENTER, Align.CENTER, Align.MIN))   # Nut für die Puck-Nase
    # Sicherung auf dem Stift: Madenschraube M2x4 MESSING radial bei 90° (Sechskantfläche), außen Ø2,2 bis R9, innen Kernloch
    zg = Z_KNOB + GRUB_Z
    k -= Pos(0, (KNOB_D / 2 + GRUB_R_CL) / 2, zg) * Rot(90, 0, 0) * Cylinder(GRUB_CL / 2, KNOB_D / 2 - GRUB_R_CL + 0.5)
    k -= Pos(0, (GRUB_R_CL + HEX_HOLE / 2 - 0.5) / 2, zg) * Rot(90, 0, 0) * Cylinder(GRUB_D / 2, GRUB_R_CL - HEX_HOLE / 2 + 1.0)
    return k


def gy273(a):
    m = module_box(a, GY273[0], GY273[1], GY273[2], Z_CARRIER + CARRIER_T)
    m += module_box(a, 3, 3, 0.9, Z_CARRIER + CARRIER_T + GY273[2], du=0.75)
    return m


def gy521():
    top = Z_KNOB + KNOB_H
    return Pos(0, 0, top - MPU_DEPTH + 0.3) * Box(GY521[0], GY521[1], 1.6, align=(Align.CENTER, Align.CENTER, Align.MIN))


def magnets():
    return [cyl(MAG_D / 2, MAG_H, MAG_ZC - MAG_H / 2, *polar(MAG_R, a)) for a in GY273_ANG]


PARTS = {
    'O1_Zwischenring_unten': spacer_lower,
    ('O2_Sensorplatine_Kontur' if VARIANT == 'V4e' else 'O2_Traegerscheibe'): carrier,
    'O3_Zwischenring_oben': spacer_upper,
    'O4_Knopf_Geruest': knob_frame,
}

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'stl'
    os.makedirs(out, exist_ok=True)
    for n in (sys.argv[2:] or PARTS):
        p = PARTS[n]()
        export_stl(p, f'{out}/{n}.stl'); export_step(p, f'{out}/{n}.step')
        bb = p.bounding_box(); print(n, round(p.volume / 1000, 2), 'cm3', [round(v, 1) for v in (bb.size.X, bb.size.Y, bb.size.Z)])

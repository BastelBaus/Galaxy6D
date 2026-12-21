"""Galaxy6D Gesamtmodell V4, obere Hälfte: Sensorebene und Knopf-Gerüst.

Stapel (z ab Unterkante Fußring, Federteile aus gedruckte_Federn/spiralfeder.py):
  V4c (H20): Fußring 0-6 | untere Spirale 6-8   | Zwischenring 8-26   | obere Spirale 26-28   | Hülse | Knopf ab 34
  V4d (H24): Fußring 0-6 | untere Spirale 6-8,4 | Zwischenring 8,4-30 | obere Spirale 30-32,4 | Hülse | Knopf ab 38,4
  Variante: G6D_VARIANT=V4c|V4d python oberteil.py ...  (z-Angaben unten für V4c)
Dieses Skript ersetzt den Zwischenring durch zwei Hälften mit einer Trägerscheibe dazwischen
und baut das Knopf-Gerüst (MPU6050, Magnete, Befestigung für den eigentlichen Knauf).

  O1_Zwischenring_unten      z  8,0-13,5  unten Löcher für die Fußring-Stifte, oben Stifte durch die Trägerscheibe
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
            'V4d': dict(H=24.0, T=2.4, pin_d=2.7, hole_cl=0.40)}   # V4d: lockere Stifte Ø2,7 in Löchern Ø3,5
VARIANT = os.environ.get('G6D_VARIANT', 'V4c')
_v = VARIANTS[VARIANT]
FOOT, DISC_T, GAP = 6.0, _v['T'], 6.0
Z_SPACER0 = FOOT + DISC_T                      # Oberkante untere Spirale
Z_SPACER1 = FOOT + _v['H']                     # Unterkante obere Spirale
Z_CARRIER, CARRIER_T = Z_SPACER0 + 5.5, 2.0    # Sensorebene 5,5 mm über der unteren Spirale (Stiel bewegt sich dort am wenigsten)
Z_KNOB = Z_SPACER1 + DISC_T + GAP
RING_IN, RING_OUT = 25.0, 29.5
PIN_D, PIN_H, PIN_R, PIN_ANG = _v['pin_d'], 2.5, 27.25, (30, 150, 270)
HOLE_CL, SOCK = _v['hole_cl'], 3.0
# Trägerscheibe / Sensoren
CARRIER_ID = 16.0                  # Stiel SW9 (R5,2) + Weg bei z 14 ca. 1 mm + Luft
GY273 = (18.5, 13.5, 1.6)          # tangential x radial x dick
GY273_R = 15.0                     # Mitte Modul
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
MAG_D, MAG_H, MAG_R = 4.0, 1.5, 20.0
MAG_ZC = Z_KNOB + 9.0              # 9 mm über Knopfunterseite (V4c: z 43)
INSERT_D, INSERT_DEPTH, INSERT_R, INSERT_ANG = 3.6, 5.0, 21.0, (30, 150, 270)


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


def spacer_lower():
    h = Z_CARRIER - Z_SPACER0
    r = ring(Z_SPACER0, h)
    for x in pin_holes(Z_SPACER0, SOCK): r -= x
    for p in pins(Z_CARRIER, CARRIER_T + PIN_H): r += p        # Stifte gehen durch die Trägerscheibe in den oberen Ring
    r -= cable_groove(Z_SPACER0, h)
    return r


def carrier():
    c = cyl(RING_OUT, CARRIER_T, Z_CARRIER) - cyl(CARRIER_ID / 2, CARRIER_T, Z_CARRIER)
    for x in pin_holes(Z_CARRIER, CARRIER_T): c -= x
    zt = Z_CARRIER + CARRIER_T
    for a in GY273_ANG:
        # Aussparung unter den Lötaugen (Lötstellen, Litzen)
        c -= module_box(a, 3.0, 13.0, CARRIER_T, Z_CARRIER, du=GY273_PADS_U)
        for u, v in GY273_HOLES:                                   # Zapfen durch die Modulbohrungen
            c += local(u, v, a, zt) * Cylinder(PEG_D / 2, GY273[2] + PEG_H - 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    c -= cable_groove(Z_CARRIER, CARRIER_T)
    return c


CABLE_ANG, CABLE_W, CABLE_D = 90, 3.0, 2.5   # Kabelnut außen in der Wand, gleiche Lage wie die Fußring-Durchführung


def cable_groove(z0, h):
    """Nut außen am Ring: die Sensor-Litzen laufen von der Trägerscheibe außen am Stapel nach unten."""
    return Pos(*polar(RING_OUT - CABLE_D / 2, CABLE_ANG), z0) * Rot(0, 0, CABLE_ANG) * \
        Box(CABLE_D, CABLE_W, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def spacer_upper():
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
    for a in INSERT_ANG:                                             # Einschmelzmuttern M2,5 für den Knauf
        k -= cyl(INSERT_D / 2, INSERT_DEPTH, top - INSERT_DEPTH, *polar(INSERT_R, a))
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
    'O2_Traegerscheibe': carrier,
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

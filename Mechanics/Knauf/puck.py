"""Galaxy6D Griffknauf "Puck", einteilig, eine Schraube M3 von unten durch das Knopf-Gerüst.

Koordinaten wie Gesamtmodell_V4/oberteil.py (V4e). Aufgaben sind getrennt:
  Zentrieren   Schürze um das Gerüst (Ø50), Spiel durch 6 Quetschrippen aufgehoben
  Verdrehen    Nase vorne (270°) in einer Nut des Gerüsts, Flanken mit Quetschrippen
  Halten       1 x M3x12 Messing von unten in eine Einschmelzmutter im Puck (270°, R12, vor der MPU-Tasche)
Die Madenschraube M2 im Gerüst bleibt: die M3 läuft parallel zum Stift und kann ihn nicht klemmen.
Montage: Puck und Gerüst zuerst verschrauben, dann zusammen auf den Stift stecken, Madenschraube anziehen.
Druck: Oberseite auf dem Druckbett (Export schon so gedreht), Höhlung nach oben, ohne Stützen.

python puck.py <ausgabeordner> <O4_Knopf_Geruest.step>
  P1_Puck               Druckteil (gedreht) und *_Lage (Einbaulage)
  O4_Vorschlag          Gerüst mit Nut und einem Schraubenloch, nur Vorschlag/zur Prüfung, das Original gehört zu oberteil.py
"""
import os, sys
from build123d import *
from knauf import cyl, polar, revolved, FRAME_R, FRAME_Z0, FRAME_Z1

Z_RIM, Z_TOP = 42.8, 58.0                    # Rand so hoch, dass auch der Röhren-Kragen (z 35) nie vor dem Gerüst berührt wird
# Passung
FIT_CL, RIB_OVER, RIB_R = 0.2, 0.10, 0.5     # Luft je Seite; Quetschrippen: Übermaß je Seite
RIB_ANG = (0, 60, 120, 180, 235, 305)
# Nase / Nut
KEY_ANG, KEY_W, SLOT_W = 270, 6.0, 6.2
SLOT_R, KEY_R = 23.0, 23.3                   # Nutgrund / Nasenspitze (radial)
SLOT_Z, KEY_Z = 44.0, 44.5                   # Nutgrund / Nasenende
KEY_RIB_R = 0.4
# Schraube M3x12, ISO 4762 (Kopf Ø5,5 x 3)
SCREW_R, SCREW_L, SCREW_D = 12.0, 12.0, 3.4
CBORE_D, CBORE_H = 6.2, 4.5                  # Kopf 1,5 mm versenkt, 4,5 mm Gewinde in der Mutter
INSERT_D, INSERT_DEPTH = 4.0, 5.5            # Einschmelzmutter M3, höchstens 5 mm lang; darüber bleiben 1,5 mm


def at_key(s): return Rot(0, 0, KEY_ANG) * s


def puck(ribs=True):
    b = revolved([(29.3, Z_RIM), (28.2, 47.4), (29.6, 51.7), (30.5, 54.0)],
                 [(30.5, 54.0), (28.2, Z_TOP)], Z_TOP, tangents=[(0.1, 1), (-1, 1.05)])   # oben 45°-Auslauf statt Radius: Druck auf der Oberseite
    b = chamfer(b.edges().group_by(Axis.Z)[0], 0.8)
    ri = FRAME_R + FIT_CL
    b -= cyl(ri, FRAME_Z1 - 30, 30)
    b -= Pos(0, 0, Z_RIM) * Cone(ri + 0.8, ri, 0.8, align=(Align.CENTER, Align.CENTER, Align.MIN))
    key = Pos((KEY_R + 26.5) / 2, 0, KEY_Z) * Box(26.5 - KEY_R, KEY_W, FRAME_Z1 + 0.5 - KEY_Z, align=(Align.CENTER, Align.CENTER, Align.MIN))
    key = chamfer(key.edges().group_by(Axis.Z)[0].filter_by(Axis.X), 0.5)
    b += at_key(key)
    if ribs:
        for a in RIB_ANG:                                       # stehen 0,1 mm in die Kontur des Gerüsts
            b += Rot(0, 0, a) * (cyl(RIB_R, FRAME_Z1 + 0.2 - 45.0, 45.0, FRAME_R - RIB_OVER + RIB_R)
                                 + Pos(FRAME_R - RIB_OVER + RIB_R, 0, 44.5) * Cone(0.15, RIB_R, 0.5, align=(Align.CENTER, Align.CENTER, Align.MIN)))
        for s in (-1, 1):
            b += at_key(cyl(KEY_RIB_R, FRAME_Z1 + 0.2 - 45.5, 45.5, 24.2, s * (SLOT_W / 2 + RIB_OVER - KEY_RIB_R)))
    b -= at_key(cyl(INSERT_D / 2, INSERT_DEPTH, FRAME_Z1, SCREW_R))
    return b


def frame_proposal(step):
    f = import_step(step)
    for a in (30, 150, 270):                                    # die drei M2,5-Löcher (Stand c642afc) schließen
        f += cyl(2.72, FRAME_Z1 - FRAME_Z0, FRAME_Z0, *polar(21.0, a))
    f -= at_key(cyl(SCREW_D / 2, FRAME_Z1 - FRAME_Z0, FRAME_Z0, SCREW_R))
    f -= at_key(cyl(CBORE_D / 2, CBORE_H, FRAME_Z0, SCREW_R))
    f -= at_key(Pos((SLOT_R + 26) / 2, 0, SLOT_Z) * Box(26 - SLOT_R, SLOT_W, 10, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    return f


if __name__ == '__main__':
    out, step = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    p, f = puck(), frame_proposal(step)
    flat = Pos(0, 0, Z_TOP) * Rot(180, 0, 0) * p
    for s, n in ((flat, 'P1_Puck'), (p, 'P1_Puck_Lage'), (puck(False), 'pruef_Puck_ohne_Rippen'), (f, 'O4_Vorschlag')):
        assert len(s.solids()) == 1 and s.solids()[0].is_valid, (n, len(s.solids()))
        s = s.solids()[0]
        if not n.startswith('pruef'): export_step(s, f'{out}/{n}.step')
        export_stl(s, f'{out}/{n}.stl', tolerance=0.02, angular_tolerance=0.1)
        bb = s.bounding_box(); print(n, round(s.volume / 1000, 1), 'cm3', [round(v, 1) for v in bb.size], 'z', round(bb.min.Z, 2), round(bb.max.Z, 2))

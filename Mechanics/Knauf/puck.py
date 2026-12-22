"""Galaxy6D Griffknauf "Puck", einteilig, eine Schraube M3 von unten durch das Knopf-Gerüst.

Für das flache Gerüst der Röhre (Gesamtmodell_V4/gehaeuse_zylinder.py, Platte z 39-47, Nabe z 33-39), Stapel-z.
Aufgaben sind getrennt:
  Zentrieren   Schürze um das Gerüst (Ø50), Spiel durch 6 Quetschrippen aufgehoben
  Verdrehen    Nase vorne (270°) in einer Nut des Gerüsts, Flanken mit Quetschrippen
  Halten       1 x M3x8 Messing von unten in eine Einschmelzmutter im Puck (270°, R12, vor der MPU-Tasche)
Die Madenschraube M2 im Gerüst bleibt: die M3 läuft parallel zum Stift und kann ihn nicht klemmen.
Montage: Puck und Gerüst zuerst verschrauben, dann zusammen auf den Stift stecken, Madenschraube anziehen.
Druck: Oberseite auf dem Druckbett (Export schon so gedreht), Höhlung nach oben, ohne Stützen.

python puck.py <ausgabeordner>
  P1_Puck               Druckteil (gedreht) und *_Lage (Einbaulage)
  pruef_Geruest         vereinfachtes Gerüst zur Prüfung, das Original gehört zu gehaeuse_zylinder.py
"""
import os, sys
from build123d import *
from knauf import cyl, polar, revolved

FRAME_R, FRAME_Z0, FRAME_Z1 = 25.0, 39.0, 47.0
Z_RIM, Z_TOP = 42.0, 52.5                    # Rand so hoch, dass der Röhren-Kragen (z 35, ab R27) weder beim Drücken (6 mm) noch beim Kippen vor dem Gerüst berührt wird
# Passung
FIT_CL, RIB_OVER, RIB_R = 0.2, 0.10, 0.5     # Luft je Seite; Quetschrippen: Übermaß je Seite
RIB_ANG = (0, 60, 120, 180, 235, 305)
# Nase / Nut
KEY_ANG, KEY_W, SLOT_W = 270, 6.0, 6.2
SLOT_R, KEY_R = 23.0, 23.3                   # Nutgrund / Nasenspitze (radial)
SLOT_Z, KEY_Z = 44.0, 44.3                   # Nutgrund / Nasenende
KEY_RIB_R = 0.4
# Schraube M3x8, ISO 4762 (Kopf Ø5,5 x 3)
SCREW_R, SCREW_L, SCREW_D = 12.0, 8.0, 3.4
CBORE_D, CBORE_H = 6.2, 4.0                  # Kopf 1 mm versenkt, 4 mm Gewinde in der Mutter
INSERT_D, INSERT_DEPTH = 4.0, 4.3            # Einschmelzmutter M3, höchstens 4 mm lang; darüber bleiben 1,2 mm


def at_key(s): return Rot(0, 0, KEY_ANG) * s


def puck(ribs=True):
    b = revolved([(29.3, Z_RIM), (28.3, 45.0), (29.5, 47.8), (30.5, 49.6)],
                 [(30.5, 49.6), (28.7, Z_TOP)], Z_TOP, tangents=[(0.1, 1), (-1, 1.05)])   # oben 45°-Auslauf statt Radius: Druck auf der Oberseite
    b = chamfer(b.edges().group_by(Axis.Z)[0], 0.8)
    ri = FRAME_R + FIT_CL
    b -= cyl(ri, FRAME_Z1 - 30, 30)
    b -= Pos(0, 0, Z_RIM) * Cone(ri + 0.8, ri, 0.8, align=(Align.CENTER, Align.CENTER, Align.MIN))
    key = Pos((KEY_R + 26.5) / 2, 0, KEY_Z) * Box(26.5 - KEY_R, KEY_W, FRAME_Z1 + 0.5 - KEY_Z, align=(Align.CENTER, Align.CENTER, Align.MIN))
    key = chamfer(key.edges().group_by(Axis.Z)[0].filter_by(Axis.X), 0.5)
    b += at_key(key)
    if ribs:
        for a in RIB_ANG:                                       # stehen 0,1 mm in die Kontur des Gerüsts
            b += Rot(0, 0, a) * (cyl(RIB_R, FRAME_Z1 + 0.2 - 43.8, 43.8, FRAME_R - RIB_OVER + RIB_R)
                                 + Pos(FRAME_R - RIB_OVER + RIB_R, 0, 43.3) * Cone(0.15, RIB_R, 0.5, align=(Align.CENTER, Align.CENTER, Align.MIN)))
        for s in (-1, 1):
            b += at_key(cyl(KEY_RIB_R, FRAME_Z1 + 0.2 - 44.9, 44.9, 24.2, s * (SLOT_W / 2 + RIB_OVER - KEY_RIB_R)))
    b -= at_key(cyl(INSERT_D / 2, INSERT_DEPTH, FRAME_Z1, SCREW_R))
    return b


def frame_check():
    f = cyl(FRAME_R, FRAME_Z1 - FRAME_Z0, FRAME_Z0)
    f = fillet(f.edges().group_by(Axis.Z)[0], 1.0) + cyl(5.75, 6.5, 33)
    f -= Pos(0, 0, FRAME_Z1 - 4) * Box(21.6, 16.8, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
    f -= cyl(1.6, 20, 30)
    for a in (90, 210, 330):
        f -= cyl(2.1, 10, 44.25, *polar(21.2, a))
    f -= at_key(cyl(SCREW_D / 2, 20, 30, SCREW_R))
    f -= at_key(cyl(CBORE_D / 2, CBORE_H, FRAME_Z0, SCREW_R))
    f -= at_key(Pos((SLOT_R + 26) / 2, 0, SLOT_Z) * Box(26 - SLOT_R, SLOT_W, 10, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    return f


if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    p, f = puck(), frame_check()
    flat = Pos(0, 0, Z_TOP) * Rot(180, 0, 0) * p
    for s, n in ((flat, 'P1_Puck'), (p, 'P1_Puck_Lage'), (puck(False), 'pruef_Puck_ohne_Rippen'), (f, 'pruef_Geruest')):
        assert len(s.solids()) == 1 and s.solids()[0].is_valid, (n, len(s.solids()))
        s = s.solids()[0]
        if not n.startswith('pruef'): export_step(s, f'{out}/{n}.step')
        export_stl(s, f'{out}/{n}.stl', tolerance=0.02, angular_tolerance=0.1)
        bb = s.bounding_box(); print(n, round(s.volume / 1000, 1), 'cm3', [round(v, 1) for v in bb.size], 'z', round(bb.min.Z, 2), round(bb.max.Z, 2))

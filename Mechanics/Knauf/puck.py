"""Galaxy6D Griffknauf "Puck", einteilig, von unten durch das Knopf-Gerüst verschraubt (gewählte Form).

Koordinaten wie Gesamtmodell_V4/oberteil.py (V4e). 3 x M2,5x12 Messing von unten durch das Gerüst in
Einschmelzmuttern M2,5 im Puck. Montage: Puck und Gerüst zuerst verschrauben, dann zusammen auf den Stift stecken.
Druck: Oberseite auf dem Druckbett (Export schon so gedreht), Höhlung nach oben, ohne Stützen.

python puck.py <ausgabeordner> <O4_Knopf_Geruest.step>
  P1_Puck                 Druckteil (gedreht) und *_Lage (Einbaulage)
  O4_Vorschlag_Loecher    Gerüst mit Durchgangslöchern, nur Vorschlag/zur Prüfung, das Original gehört zu oberteil.py
"""
import os, sys
from build123d import *
from knauf import cyl, polar, revolved, FRAME_R, FRAME_Z0, FRAME_Z1, SCREW_R, SCREW_ANG, GAP

Z_RIM, Z_TOP = 41.8, 58.0
INSERT_D, INSERT_DEPTH = 3.6, 5.5            # wie Gerüst bisher; über der Mutter bleiben 1,5 mm bis zur Oberseite
SCREW_L, SCREW_D = 12.0, 2.9
CBORE_D, CBORE_H = 5.4, 4.0                  # Kopf Ø4,5 x 2,5 sitzt 1,5 mm tief, 4 mm Gewinde in der Mutter


def puck():
    b = revolved([(29.5, Z_RIM), (28.2, 47.0), (29.6, 51.5), (30.5, 54.0)],
                 [(30.5, 54.0), (28.2, Z_TOP)], Z_TOP, tangents=[(0.1, 1), (-1, 1.05)])   # oben 45°-Auslauf statt Radius: Druck auf der Oberseite
    b = chamfer(b.edges().group_by(Axis.Z)[0], 0.8)
    b -= cyl(FRAME_R + GAP, FRAME_Z1 - 30, 30)
    b -= Pos(0, 0, Z_RIM) * Cone(FRAME_R + GAP + 0.8, FRAME_R + GAP, 0.8, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for a in SCREW_ANG:
        b -= cyl(INSERT_D / 2, INSERT_DEPTH, FRAME_Z1, *polar(SCREW_R, a))
    return b


def frame_proposal(step):
    f = import_step(step)
    for a in SCREW_ANG:
        x, y = polar(SCREW_R, a)
        f += cyl(2.2, 6, FRAME_Z1 - 6, x, y)                            # alte Mutternlöcher schließen
        f -= cyl(SCREW_D / 2, 12, FRAME_Z0, x, y)
        f -= cyl(CBORE_D / 2, CBORE_H, FRAME_Z0, x, y)
    return f


if __name__ == '__main__':
    out, step = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    p, f = puck(), frame_proposal(step)
    flat = Pos(0, 0, Z_TOP) * Rot(180, 0, 0) * p
    for s, n in ((flat, 'P1_Puck'), (p, 'P1_Puck_Lage'), (f, 'O4_Vorschlag_Loecher')):
        assert len(s.solids()) == 1 and s.solids()[0].is_valid, n
        s = s.solids()[0]
        export_step(s, f'{out}/{n}.step'); export_stl(s, f'{out}/{n}.stl', tolerance=0.02, angular_tolerance=0.1)
        bb = s.bounding_box(); print(n, round(s.volume / 1000, 1), 'cm3', [round(v, 1) for v in bb.size], 'z', round(bb.min.Z, 2), round(bb.max.Z, 2))

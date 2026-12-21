"""Galaxy6D Griffknauf: Hülle über dem Knopf-Gerüst O4 (V4e), drei Formen zur Auswahl.

Koordinaten wie Gesamtmodell_V4/oberteil.py: z ab Unterkante Fußring, Gerüst Ø50 x 12 bei z 39-51,
Oberkante der oberen Spirale (= Anschlagfläche) z 33. 270° = vorne, 90° = hinten (USB-C).

Jeder Knauf besteht aus zwei Teilen:
  Griff   Hülle mit Schürze um das Gerüst und Auflagering, 3 x M2,5x6 (Messing) in die Einschmelzmuttern des Gerüsts
  Deckel  bündig eingelegt, verdeckt die Schrauben, hält über 6 Quetschrippen; Kerbe hinten zum Aushebeln

Formen:  A Puck (Taille), B Mulden (3 Fingermulden), C Pilz (Kuppel, geriffelt)

python knauf.py <ausgabeordner>
"""
import math, os, sys
from build123d import *

# --- Schnittstelle zum Gerüst (aus oberteil.py, V4e) ---
FRAME_R, FRAME_Z0, FRAME_Z1 = 25.0, 39.0, 51.0
SCREW_R, SCREW_ANG = 21.0, (30, 150, 270)
PLATE_Z = 33.0
# --- Knauf ---
GAP = 0.3                       # Luft Schürze/Gerüst je Seite
SEAT_T = 2.5                    # Auflagering unter dem Schraubenkopf (M2,5x6 -> 3,5 mm im Gewinde)
SEAT_Z = FRAME_Z1 + SEAT_T
SEAT_RI = 17.0                  # Öffnung über der MPU
SCREW_D, HEAD_D, HEAD_H = 2.9, 5.4, 2.8   # Zylinderkopf Ø4,5 x 2,5 + Luft
LID_R, LID_GAP = 24.0, 0.25
RIB_R, RIB_OVER = 0.6, 0.12     # Quetschrippen: Übermaß je Seite
RIB_ANG = (0, 60, 120, 180, 240, 300)


def polar(r, a):
    return r * math.cos(math.radians(a)), r * math.sin(math.radians(a))


def cyl(r, h, z, x=0, y=0):
    return Pos(x, y, z) * Cylinder(r, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def revolved(side, top_edge, z_top, tangents=None):
    """Drehkörper: Seitenlinie (Spline durch side), dann Bogen/Spline top_edge bis zur Achse."""
    with BuildPart() as p:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Polyline((0, side[0][1]), side[0])
                Spline(*side)
                Spline(*top_edge, tangents=tangents) if tangents else Spline(*top_edge)
                Polyline(top_edge[-1], (0, z_top), (0, side[0][1])) if top_edge[-1][0] > 0 else Line((0, z_top), (0, side[0][1]))
            make_face()
        revolve(axis=Axis.Z)
    return p.part


def body_a():
    b = revolved([(29.5, 41.8), (28.2, 47.0), (29.6, 52.0), (30.5, 54.6)],
                 [(30.5, 54.6), (29.4, 57.2), (26.6, 58.0)], 58.0)
    return b, 'A_Puck'


def body_b():
    with BuildPart() as p:
        with BuildSketch(Plane.XZ):
            Polygon((0, 42.0), (31.2, 42.0), (32.0, 58.0), (0, 58.0), align=None)
        revolve(axis=Axis.Z)
    b = p.part
    for a in (90, 210, 330):                                    # Fingermulden: Daumen 210°, Zeige-/Mittelfinger 90°/330°
        b -= cyl(20.0, 30, 35, *polar(28.0 + 20.0, a))
    b = fillet([e for e in b.edges() if abs(e.bounding_box().size.Z) > 14], 5.0)   # Muldenkanten weich
    b = fillet(b.edges().group_by(Axis.Z)[-1], 3.5)
    return b, 'B_Mulden'


def body_c():
    b = revolved([(28.6, 42.0), (30.4, 45.0), (32.0, 50.5)],
                 [(32.0, 50.5), (27.5, 57.6), (4.0, 62.0)], 62.0, tangents=[(0, 1), (-1, 0)])
    for i in range(36):                                         # Riffelung ca. 1 mm tief, läuft nach oben aus
        a = i * 10 + 5
        b -= Pos(*polar(32.0 + 0.5, a), 38) * Cylinder(1.5, 17.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return b, 'C_Pilz'


def split(b):
    """Vollkörper -> Griff und Deckel."""
    if len(b.edges().group_by(Axis.Z)[0]) < 20:                 # Unterkante außen brechen (nicht bei der Riffelung)
        b = chamfer(b.edges().group_by(Axis.Z)[0], 0.8)
    z_hi = b.bounding_box().max.Z + 1
    lid = b & cyl(LID_R - LID_GAP, z_hi - SEAT_Z, SEAT_Z)
    lid = chamfer(lid.edges().group_by(Axis.Z)[0], 0.5)         # Einführfase, liegt auf dem Druckbett
    for a in RIB_ANG:
        d = LID_R + RIB_OVER - RIB_R
        lid += cyl(RIB_R, 2.6, SEAT_Z + 0.6, *polar(d, a))
    for a in SCREW_ANG:
        lid -= cyl(HEAD_D / 2, HEAD_H, SEAT_Z, *polar(SCREW_R, a))
    g = b - cyl(FRAME_R + GAP, FRAME_Z1 - 30, 30)
    g -= cyl(SEAT_RI, 10, FRAME_Z1 - 1)
    g -= cyl(LID_R, z_hi - SEAT_Z, SEAT_Z)
    for a in SCREW_ANG:
        g -= cyl(SCREW_D / 2, 10, FRAME_Z1 - 1, *polar(SCREW_R, a))
    # Einführfase unten, Kerbe hinten zum Aushebeln des Deckels
    g -= Pos(0, 0, b.bounding_box().min.Z) * Cone(FRAME_R + GAP + 0.8, FRAME_R + GAP, 0.8, align=(Align.CENTER, Align.CENTER, Align.MIN))
    g -= Pos(0, LID_R, z_hi - 1) * Box(8, 3.0, 2 * (z_hi - 1 - SEAT_Z - 1.2), align=Align.CENTER)
    return g, lid


BODIES = (body_a, body_b, body_c)

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'stl'
    os.makedirs(out, exist_ok=True)
    for f in BODIES:
        b, name = f()
        for part, n in zip(split(b), ('Griff', 'Deckel')):
            sol = part.solids()
            assert len(sol) == 1 and sol[0].is_valid, (name, n, len(sol))
            export_step(sol[0], f'{out}/{name}_{n}.step')
            export_stl(sol[0], f'{out}/{name}_{n}.stl', tolerance=0.02, angular_tolerance=0.1)
            bb = sol[0].bounding_box()
            print(name, n, round(sol[0].volume / 1000, 1), 'cm3', [round(v, 1) for v in (bb.size.X, bb.size.Y, bb.size.Z)], 'z', round(bb.min.Z, 1), round(bb.max.Z, 1))

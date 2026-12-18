"""Galaxy6D - gedruckte Federn + mechanischer Testaufbau (build123d).
Alle Maße in mm. Erzeugt STL/STEP in OUT.
"""
import math, sys
from build123d import *
OUT = sys.argv[1] if len(sys.argv) > 1 else 'out/'

R_SPRING = 19.0          # Federkreis (Version_08: 22.6 -> für Ø10-Federn nach innen)
ANGLES = (90, 210, 330)
L_FREE = 20.0            # freie Länge zwischen den Endscheiben
DISC_D, DISC_H = 11.0, 2.5
PEG_D, PEG_H = 4.0, 3.0  # Zapfen
HOLE_D = 4.25            # Bohrung für Zapfen (Presspassung, ggf. kleben)

def peg():
    p = Cylinder(PEG_D/2, PEG_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return chamfer(p.edges().group_by(Axis.Z)[-1], 0.4)

def end_discs():
    bot = Cylinder(DISC_D/2, DISC_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    bot -= Cylinder(HOLE_D/2, DISC_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    top = Pos(0, 0, DISC_H + L_FREE) * Cylinder(DISC_D/2, DISC_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    top += Pos(0, 0, 2*DISC_H + L_FREE) * peg()
    return bot, top

def coil(D, a, turns, phase=0.0):
    """Schraubenfeder mit quadratischem Draht a x a, mittlerer Ø D.
    Läuft je 0.5 Windung in die Endscheiben hinein."""
    z0 = DISC_H - a/2 - 0.3
    h = L_FREE + 2*(a/2 + 0.3)
    pitch = L_FREE / turns
    tot_turns = h / pitch
    path = Helix(pitch=pitch, height=h, radius=D/2, center=(0, 0, z0))
    path = Rot(0, 0, phase) * path
    st = path @ 0
    tan = path % 0
    prof_plane = Plane(origin=st, z_dir=tan, x_dir=Vector(st.X, st.Y, 0).normalized())
    prof = prof_plane * Rectangle(a, a)
    return sweep(prof, path=path, frame=SweepFrame.FRENET)

def helix_spring(D=8.0, a=1.7, turns=3.0, starts=1):
    bot, top = end_discs()
    s = bot + top
    for i in range(starts):
        s += coil(D, a, turns, phase=360*i/starts)
    return s

def slotted_tube(od=10.0, wall=1.6, slot=1.2, ring=1.2, bridge=2.2):
    """Schlitzrohrfeder: Rohr mit abwechselnd um 90° versetzten Querschlitzen."""
    bot, top = end_discs()
    tube = Pos(0, 0, DISC_H) * Cylinder(od/2, L_FREE, align=(Align.CENTER, Align.CENTER, Align.MIN))
    tube -= Pos(0, 0, DISC_H) * Cylinder(od/2-wall, L_FREE, align=(Align.CENTER, Align.CENTER, Align.MIN))
    z = DISC_H + ring
    i = 0
    while z + slot + ring <= DISC_H + L_FREE + 1e-6:
        cut = Pos(0, 0, z) * Rot(0, 0, 90*(i % 2)) * Box(od+2, od - bridge*2, slot, align=(Align.CENTER, Align.CENTER, Align.MIN))
        tube -= cut
        z += slot + ring; i += 1
    return bot + top + tube

def base_plate(d=66.0, t=4.0):
    b = Cylinder(d/2, t, align=(Align.CENTER, Align.CENTER, Align.MIN))
    b = fillet(b.edges().group_by(Axis.Z)[-1], 1.5)
    b = chamfer(b.edges().group_by(Axis.Z)[0], 0.6)
    for a in ANGLES:
        x, y = R_SPRING*math.cos(math.radians(a)), R_SPRING*math.sin(math.radians(a))
        # flache Zentriermulde für die Endscheibe, darin der Zapfen
        b -= Pos(x, y, t-0.6) * Cylinder(DISC_D/2+0.2, 0.6, align=(Align.CENTER, Align.CENTER, Align.MIN))
        b += Pos(x, y, t-0.6) * peg()
    return b

def dummy_knob(d=50.0, h=14.0):
    k = Cylinder(d/2, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k = fillet(k.edges().group_by(Axis.Z)[-1], 4.0)   # Griffkante oben
    k = fillet(k.edges().group_by(Axis.Z)[0], 0.8)
    # Gewicht sparen: Tasche unten, Stege um die Federaufnahmen bleiben stehen
    pocket = Cylinder(d/2-2.4, h-4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for a in ANGLES:
        x, y = R_SPRING*math.cos(math.radians(a)), R_SPRING*math.sin(math.radians(a))
        pocket -= Pos(x, y, 0) * Cylinder(DISC_D/2+1.6, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k -= pocket
    for a in ANGLES:
        x, y = R_SPRING*math.cos(math.radians(a)), R_SPRING*math.sin(math.radians(a))
        k -= Pos(x, y, 0) * Cylinder(HOLE_D/2, PEG_H+1.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return k

PARTS = {
    'F1_Helix_weich_a1.4':   lambda: helix_spring(a=1.4),
    'F2_Helix_mittel_a1.7':  lambda: helix_spring(a=1.7),
    'F3_Helix_hart_a2.0':    lambda: helix_spring(a=2.0),
    'F4_Doppelhelix_a1.4':   lambda: helix_spring(a=1.4, turns=1.5, starts=2),
    'F5_Schlitzrohr':        lambda: slotted_tube(),
    'T1_Grundplatte':        base_plate,
    'T2_Dummy_Knopf':        dummy_knob,
}

if __name__ == '__main__':
    import os; os.makedirs(OUT, exist_ok=True)
    only = sys.argv[2:] or PARTS
    for n in only:
        p = PARTS[n]()
        if isinstance(p, (list, ShapeList)): p = Compound(p)
        s = p.solids()
        print(f'{n}: solids={len(s)} vol={p.volume:.0f} valid={p.is_valid}', flush=True)
        export_stl(p, f'{OUT}/{n}.stl', tolerance=0.02, angular_tolerance=0.15)
        export_step(p, f'{OUT}/{n}.step')

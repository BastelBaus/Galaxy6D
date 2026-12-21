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

def end_discs(disc_d=None, l_free=None):
    disc_d = disc_d or DISC_D; l_free = l_free or L_FREE
    bot = Cylinder(disc_d/2, DISC_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    bot -= Cylinder(HOLE_D/2, DISC_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    top = Pos(0, 0, DISC_H + l_free) * Cylinder(disc_d/2, DISC_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    top += Pos(0, 0, 2*DISC_H + l_free) * peg()
    return bot, top

def coil(D, a, turns, phase=0.0, l_free=None):
    l_free = l_free or L_FREE
    """Schraubenfeder mit quadratischem Draht a x a, mittlerer Ø D.
    Läuft je 0.5 Windung in die Endscheiben hinein."""
    z0 = DISC_H - a/2 - 0.3
    h = l_free + 2*(a/2 + 0.3)
    pitch = l_free / turns
    tot_turns = h / pitch
    path = Helix(pitch=pitch, height=h, radius=D/2, center=(0, 0, z0))
    path = Rot(0, 0, phase) * path
    st = path @ 0
    tan = path % 0
    prof_plane = Plane(origin=st, z_dir=tan, x_dir=Vector(st.X, st.Y, 0).normalized())
    prof = prof_plane * Rectangle(a, a)
    return sweep(prof, path=path, frame=SweepFrame.FRENET)

def helix_spring(D=8.0, a=1.7, turns=3.0, starts=1, disc_d=None, l_free=None):
    bot, top = end_discs(disc_d, l_free)
    s = bot + top
    for i in range(starts):
        s += coil(D, a, turns, phase=360*i/starts, l_free=l_free)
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


# ---------------------------------------------------------------------------
# Testaufbau V2: 3 Federn tangential um 45° geneigt (gleichmäßigere 6 Achsen)
# ---------------------------------------------------------------------------
V2_R_TOP = 21.0        # Radius der oberen Federaufnahme
V2_TILT = 45.0         # tangentiale Neigung der Federachse
V2_BZ = 9.6            # Höhe der unteren Sitzfläche (Mitte)
SPRING_LEN = 2*DISC_H + L_FREE   # Sitzfläche unten -> Sitzfläche oben

def _v2_frames():
    out = []
    for a in ANGLES:
        ar = math.radians(a)
        er = Vector(math.cos(ar), math.sin(ar), 0); et = Vector(-math.sin(ar), math.cos(ar), 0)
        ax = Vector(0, 0, 1)*math.cos(math.radians(V2_TILT)) + et*math.sin(math.radians(V2_TILT))
        top_xy = er*V2_R_TOP
        B = Vector(top_xy.X, top_xy.Y, 0) - ax*SPRING_LEN
        B = Vector(B.X, B.Y, V2_BZ)
        T = B + ax*SPRING_LEN
        out.append((B, T, ax))
    return out

def _along(ax, origin, solid):
    """Solid (entlang +Z gebaut) auf Achse ax an origin legen."""
    return Plane(origin=origin, z_dir=ax) * solid

def base_plate_v2(d=82.0, t=4.0):
    b = Cylinder(d/2, t, align=(Align.CENTER, Align.CENTER, Align.MIN))
    b = fillet(b.edges().group_by(Axis.Z)[-1], 1.5)
    for B, T, ax in _v2_frames():
        seat = _along(ax, B, Cylinder(DISC_D/2+1.5, 10, align=(Align.CENTER, Align.CENTER, Align.MAX)))
        seat -= _along(ax, B, Cylinder(DISC_D/2+0.2, 0.6, align=(Align.CENTER, Align.CENTER, Align.MAX)))
        b += seat
        b += _along(ax, B - ax*0.6, peg())
    b = b & Box(200, 200, 100, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return b

def dummy_knob_v2(d=60.0, h=16.0):
    fr = _v2_frames(); Tz = fr[0][1].Z
    z0 = Tz - 4.0
    k = Pos(0, 0, z0) * Cylinder(d/2, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k = fillet(k.edges().group_by(Axis.Z)[-1], 4.0)
    k = fillet(k.edges().group_by(Axis.Z)[0], 0.8)
    for B, T, ax in fr:
        k -= _along(ax, T, Cylinder(DISC_D/2+0.4, 30, align=(Align.CENTER, Align.CENTER, Align.MAX)))
        k -= _along(ax, T, Cylinder(HOLE_D/2, PEG_H+1.0, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    # Mitte entlasten
    k -= Pos(0, 0, z0) * Cylinder(d/2-12, h-5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return k

# ---------------------------------------------------------------------------
# Testaufbau V3: Knopf Ø50, Gehäuse-Ø66, 3 Federn 10° nach innen geneigt
# Federn F7/F8: Draht 2,0 mm (druckt sauber wie F3), Wendel Ø10, 24 mm frei
# ---------------------------------------------------------------------------
V3_R_TOP, V3_LEAN, V3_BZ = 17.0, 10.0, 7.0
V3_DISC, V3_LFREE = 13.5, 24.0
V3_LEN = 2*DISC_H + V3_LFREE

def _v3_frames():
    out = []
    for a in ANGLES:
        ar = math.radians(a)
        er = Vector(math.cos(ar), math.sin(ar), 0)
        ax = Vector(0, 0, 1)*math.cos(math.radians(V3_LEAN)) - er*math.sin(math.radians(V3_LEAN))
        top = er*V3_R_TOP
        B = Vector(top.X, top.Y, 0) - ax*V3_LEN
        B = Vector(B.X, B.Y, V3_BZ)
        out.append((B, B + ax*V3_LEN, ax))
    return out

def base_plate_v3(d=None, t=3.0):
    """Grundplatte so klein wie möglich: Außen-Ø = äußerster Punkt der Federsitze + 0,8 mm."""
    seats = []
    for B, T, ax in _v3_frames():
        # senkrechter Sockel unter dem Sitz, oben schräg (senkrecht zur Federachse) abgeschnitten
        seat = Pos(B.X, B.Y, 0) * Cylinder(V3_DISC/2+0.8, B.Z+5, align=(Align.CENTER, Align.CENTER, Align.MIN))
        seat -= _along(ax, B, Box(60, 60, 20, align=(Align.CENTER, Align.CENTER, Align.MIN)))
        seat -= _along(ax, B, Cylinder(V3_DISC/2+0.2, 0.6, align=(Align.CENTER, Align.CENTER, Align.MAX)))
        seats.append((seat, B, ax))
    if d is None:
        r = max((v.X**2 + v.Y**2)**0.5 for s_, B, ax in seats
                for v in (s_ & Box(200, 200, 100, align=(Align.CENTER, Align.CENTER, Align.MIN))).vertices())
        d = 2*(r + 0.8)
    b = Cylinder(d/2, t, align=(Align.CENTER, Align.CENTER, Align.MIN))
    b = fillet(b.edges().group_by(Axis.Z)[-1], 1.0)
    for seat, B, ax in seats:
        b += seat
        b += _along(ax, B - ax*0.6, peg())
    return b & Box(200, 200, 100, align=(Align.CENTER, Align.CENTER, Align.MIN))

def dummy_knob_v3(d=50.0, h=14.0):
    fr = _v3_frames(); Tz = fr[0][1].Z
    z0 = Tz - 3.0
    k = Pos(0, 0, z0) * Cylinder(d/2, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k = fillet(k.edges().group_by(Axis.Z)[-1], 4.0)
    k = fillet(k.edges().group_by(Axis.Z)[0], 0.8)
    for B, T, ax in fr:
        k -= _along(ax, T, Cylinder(V3_DISC/2+0.4, 30, align=(Align.CENTER, Align.CENTER, Align.MAX)))
        k -= _along(ax, T, Cylinder(HOLE_D/2, PEG_H+1.0, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    k -= Pos(0, 0, z0) * Cylinder(9, h-5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return k

PARTS = {
    'F1_Helix_weich_a1.4':   lambda: helix_spring(a=1.4),
    'F2_Helix_mittel_a1.7':  lambda: helix_spring(a=1.7),
    'F3_Helix_hart_a2.0':    lambda: helix_spring(a=2.0),
    'F4_Doppelhelix_a1.4':   lambda: helix_spring(a=1.4, turns=1.5, starts=2),
    'F5_Schlitzrohr':        lambda: slotted_tube(),
    'F6_Doppelhelix_a1.2':   lambda: helix_spring(a=1.2, turns=1.5, starts=2),
    'F7_Helix_a2.0_D10_n4':  lambda: helix_spring(D=10, a=2.0, turns=4, disc_d=V3_DISC, l_free=V3_LFREE),
    'F8_Helix_a2.0_D10_n5':  lambda: helix_spring(D=10, a=2.0, turns=5, disc_d=V3_DISC, l_free=V3_LFREE),
    'T1_Grundplatte':        base_plate,
    'T2_Dummy_Knopf':        dummy_knob,
    'T3_Grundplatte_V2_schraeg': base_plate_v2,
    'T4_Dummy_Knopf_V2_schraeg': dummy_knob_v2,
    'T5_Grundplatte_V3': base_plate_v3,
    'T6_Knopf_V3_D50': dummy_knob_v3,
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

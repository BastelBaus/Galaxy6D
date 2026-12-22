"""Galaxy6D V4: Doppel-Spiralfeder (zwei Spiralscheiben übereinander, gemeinsamer Stiel).
Rechnung (Steifigkeit_6D/flex.py): 3 Arme, 270°, Arm 2,0 x 2,0 mm, Abstand 20 mm
-> alle 6 Achsen 2,9-3,5 mm Weg bei 2 N (Faktor 1,2).
python spiralfeder.py <ausgabeordner> [teil ...]
"""
import math, sys
from build123d import *

ARMS, SWEEP = 3, 270.0           # Arme, Umschlingungswinkel je Arm
R_HUB, R_RING = 6.0, 25.0        # Spirale von Nabe bis Ring
W, T = 2.0, 2.0                  # Armbreite (in der Ebene) x Dicke (Schichtrichtung)
H = 20.0                         # Abstand untere/obere Spiralebene (Unterkante zu Unterkante)
RING_OUT = 29.5                  # Außenradius Rahmen/Ring
HEX = 7.0                        # Schlüsselweite Stiel
HEX_CL = 0.25                    # Spiel Sechskant (erster V4-Druck, zu locker)
HEX_N, HEX_W = 7.0, 9.0          # V4b Stufenstift: SW7 in den Naben und im (alten) Knopf, SW9 dazwischen als Anschlag
HEX_CL_N = 0.10                  # V4b: engerer Sitz SW7 in den Naben (Klemmsitz)
PIN_D, PIN_H, PIN_R = 3.0, 2.5, 27.25
STOP_GAP = 4.0                   # Luft Knopf-Unterseite über Rahmen = Überlastanschlag
KNOB_D, KNOB_H = 50.0, 14.0

def spiral_arm(phase_deg, sweep=SWEEP, n=60, ease=False):
    """ease: Radius als Smoothstep, der Arm läuft tangential in Nabe und Ring ein (keine Knicke)."""
    pts_c = []
    if ease: n = 120
    for k in range(n+1):
        f = k/n
        g = 3*f*f - 2*f**3 if ease else f
        r = (R_HUB-0.5) + (R_RING+0.5-(R_HUB-0.5))*g
        th = math.radians(phase_deg + sweep*f)
        pts_c.append((r*math.cos(th), r*math.sin(th)))
    left, right = [], []
    for k, (x, y) in enumerate(pts_c):
        x0, y0 = pts_c[max(k-1, 0)]; x1, y1 = pts_c[min(k+1, n)]
        dx, dy = x1-x0, y1-y0; L = math.hypot(dx, dy)
        nx, ny = -dy/L, dx/L
        left.append((x+nx*W/2, y+ny*W/2)); right.append((x-nx*W/2, y-ny*W/2))
    poly = left + right[::-1]
    with BuildSketch() as sk:
        Polygon(*poly, align=None)
    return extrude(sk.sketch, T)

def hex_prism(af, h):
    with BuildSketch() as sk:
        RegularPolygon(af/math.sqrt(3), 6)
    return extrude(sk.sketch, h)

def spiral_layer(sweep=SWEEP, hole=None, ease=False):
    s = Cylinder(R_HUB, T, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for a in range(ARMS):
        s += spiral_arm(360*a/ARMS, sweep, ease=ease)
    s -= hex_prism(hole or HEX+HEX_CL, T)
    return s

def ring(z0, h):
    r = Pos(0, 0, z0) * Cylinder(RING_OUT, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return r - Pos(0, 0, z0) * Cylinder(R_RING, h, align=(Align.CENTER, Align.CENTER, Align.MIN))

def pins_pos():
    return [(PIN_R*math.cos(math.radians(a)), PIN_R*math.sin(math.radians(a))) for a in (30, 150, 270)]

FOOT = 6.0                       # Fußring unter der unteren Spirale: Luft für den Stiel beim Drücken in Z
HOLE_CL = 0.15                   # Spiel Stift/Loch
SOCK = 3.0                       # Tiefe der Stiftlöcher unten im Zwischenring

PIN_D_LOOSE = 2.7               # lockere Stifte: passen mit ~0,5 mm Spiel in die vorhandenen Löcher Ø3,3

def pin(z0, h, d=PIN_D):
    return [Pos(x, y, z0) * Cylinder(d/2, h, align=(Align.CENTER, Align.CENTER, Align.MIN)) for x, y in pins_pos()]

def holes(z0, h, d=PIN_D+2*HOLE_CL):
    return [Pos(x, y, z0) * Cylinder(d/2, h, align=(Align.CENTER, Align.CENTER, Align.MIN)) for x, y in pins_pos()]

def frame_lower(sweep=SWEEP):
    """(alt, V4 erster Druck) Rahmen mit fest angebauter unterer Spirale."""
    f = spiral_layer(sweep) + ring(0, H)
    f = fillet(f.edges().filter_by(GeomType.CIRCLE).filter_by(lambda e: abs(e.radius-RING_OUT) < 0.01).group_by(Axis.Z)[-1], 1.0)
    for p in pin(H, PIN_H): f += p
    return f

FILLET_2D = 1.5                  # V4b: Ausrundung Arm/Nabe und Arm/Ring (2D-Schließen: +r, dann -r)

def spiral_layer_2d(sweep=SWEEP, rf=FILLET_2D, n=80, w=None):
    """Nabe + Arme + Ring als eine Fläche (shapely), konkave Übergänge per Schließen (+rf/-rf) mit Radius rf ausgerundet."""
    from shapely.geometry import Point, Polygon as SPoly
    from shapely.ops import unary_union
    shapes = [Point(0, 0).buffer(R_HUB, 128), Point(0, 0).buffer(RING_OUT, 256).difference(Point(0, 0).buffer(R_RING, 256))]
    for a in range(ARMS):
        pts = []
        for k in range(n+1):
            fr = k/n
            r = (R_HUB-0.5) + (R_RING+0.5-(R_HUB-0.5))*fr
            th = math.radians(360*a/ARMS + sweep*fr)
            pts.append((r*math.cos(th), r*math.sin(th)))
        L, R = [], []
        ww = w or W
        for k, (x, y) in enumerate(pts):
            x0, y0 = pts[max(k-1, 0)]; x1, y1 = pts[min(k+1, n)]
            dx, dy = x1-x0, y1-y0; l = math.hypot(dx, dy); nx, ny = -dy/l, dx/l
            L.append((x+nx*ww/2, y+ny*ww/2)); R.append((x-nx*ww/2, y-ny*ww/2))
        shapes.append(SPoly(L+R[::-1]))
    g = unary_union(shapes).buffer(rf, 32).buffer(-rf, 32).simplify(0.01)
    with BuildSketch() as sk:
        Polygon(*list(g.exterior.coords)[:-1], align=None)
        for hole in g.interiors:
            Polygon(*list(hole.coords)[:-1], align=None, mode=Mode.SUBTRACT)
    return sk.sketch

def spiral_disc(sweep=SWEEP, cable_groove=False, w=None, t=None):
    """Steckbare Spiralscheibe, oben und unten gleich: Ring mit 3 Löchern für die Stifte.
    cable_groove: Außennut 3 × 2,5 bei 90° für die Sensorlitzen."""
    t = t or T
    p = extrude(spiral_layer_2d(sweep, w=w), t)
    p -= hex_prism(HEX_N+HEX_CL_N, t)
    if PINS:
        for h in holes(0, t): p -= h
    if cable_groove:
        p -= cable_groove_cut(t)
    return p

def plate_upper(sweep=SWEEP):
    """(alt, erster V4-Druck) obere Scheibe mit SW7-Loch."""
    p = spiral_layer(sweep) + ring(0, T)
    for h in holes(0, T): p -= h
    return p

GROOVE_W, GROOVE_D = 3.0, 2.5     # Außennut für Sensorlitzen, mittig bei 90°

def cable_groove_cut(h, z=0):
    return Pos(0, RING_OUT - GROOVE_D + (GROOVE_D + 1)/2, z) * Box(GROOVE_W, GROOVE_D + 1, h, align=(Align.CENTER, Align.CENTER, Align.MIN))

def foot_ring(cable_slot=False, cable_groove=False, loose=False, t=None):
    """Fußring: hebt die untere Spirale um FOOT an. Lange Stifte gehen durch die untere Scheibe in den Zwischenring.
    cable_slot: Durchführung 4 breit × 3 hoch unten durch die Wand (bei 90°, Richtung XIAO) für das Kabel aus dem Stift."""
    f = ring(0, FOOT)
    if cable_slot:
        f -= Pos(0, (R_RING + RING_OUT)/2, 0) * Box(4.0, RING_OUT - R_RING + 2, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    if cable_groove:
        f -= cable_groove_cut(FOOT)
    f = fillet(f.edges().filter_by(GeomType.CIRCLE).filter_by(lambda e: abs(e.radius-RING_OUT) < 0.01).group_by(Axis.Z)[0], 0.8)
    for p in pin(FOOT, (t or T) + SOCK - 0.3, PIN_D_LOOSE if loose else PIN_D): f += p
    return f

PINS = True                      # False: keine Stifte/Löcher zwischen Ringen und Federn (Röhre: Führungsrippen reichen)
def spacer(h=H, loose=False, t=None):
    """Zwischenring zwischen den Scheiben (Höhe h - T). Unten Löcher, oben Stifte für die obere Scheibe.
    loose: dünnere Stifte und weitere Löcher, Teile lassen sich von Hand trennen."""
    hs = h - (t or T)
    r = ring(0, hs)
    if PINS:
        for x in holes(0, SOCK, PIN_D + 2*HOLE_CL + (0.2 if loose else 0)): r -= x
        for p in pin(hs, PIN_H, PIN_D_LOOSE if loose else PIN_D): r += p
    return r

def stem(h=H):
    """Sechskant-Stiel: unten in untere Nabe, durch obere Nabe, oben in den Knopf."""
    top = h + T + STOP_GAP + 6.0      # 6 mm im Knopf
    s = hex_prism(HEX, top)
    return chamfer(s.edges().group_by(Axis.Z)[-1], 0.4)

def stem_step(h=H):
    """V4b Stufenstift: SW7 unten (2 mm, in der unteren Nabe), SW9 bis zur oberen Nabe (Anschlag für beide Naben),
    SW7 durch die obere Nabe und 6 mm in den alten Knopf S6 (Stiftende = Lochgrund, hält 4 mm Luft). Druck stehend."""
    top = h + T + STOP_GAP + 6.0
    s = hex_prism(HEX_N, top)
    s += Pos(0, 0, T) * hex_prism(HEX_W, h - T)
    return chamfer(s.edges().group_by(Axis.Z)[-1], 0.4)

HEX_V4C = 7.0                    # SW7 wie V4b (SW6,9 hatte in Yaw spürbares Spiel)
GAP_V4C = 6.0                    # V4c: Knopf sitzt höher, Luft über der oberen Scheibe 6 statt 4 mm

def stem_v4c(h=H, gap=GAP_V4C, af=HEX_V4C, bore=0.0, t=None):
    """V4c Stufenstift: wie stem_step, aber SW6,9 und so lang, dass der Knopf gap über der oberen Scheibe sitzt.
    bore > 0: durchgehende axiale Bohrung (Kabel der MPU im Knopf nach unten)."""
    t = t or T
    top = h + t + gap + 6.0
    s = hex_prism(af, top)
    s += Pos(0, 0, t) * hex_prism(HEX_W, h - t)
    s = chamfer(s.edges().group_by(Axis.Z)[-1], 0.4)
    if bore > 0:
        s -= Cylinder(bore/2, top, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return s

def sleeve_v4c(gap=GAP_V4C):
    """V4c Distanzhülse: lose auf dem Stift zwischen oberer Nabe und Knopf (Bohrung rund Ø8,6, SW6,9-Ecken 7,97)."""
    s = Cylinder(5.75, gap, align=(Align.CENTER, Align.CENTER, Align.MIN))
    s -= Cylinder(4.3, gap, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return chamfer(s.edges(), 0.3)

def knob_step():
    """V4b Knopf: Zapfen Ø11,5 ragt STOP_GAP nach unten und liegt auf der oberen Nabe,
    so bleibt die Luft zum Ring (Überlastanschlag). SW6-Loch STOP_GAP+6 tief."""
    k = Cylinder(KNOB_D/2, KNOB_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k = fillet(k.edges().group_by(Axis.Z)[-1], 4.0)
    k = fillet(k.edges().group_by(Axis.Z)[0], 0.8)
    k -= Cylinder(KNOB_D/2-2.4, KNOB_H-5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k += Cylinder(7.5, KNOB_H-3, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k += Pos(0, 0, -STOP_GAP) * Cylinder(5.75, STOP_GAP, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k -= Pos(0, 0, -STOP_GAP) * hex_prism(HEX_N+HEX_CL_N, STOP_GAP+6.0)
    return k

def knob():
    k = Cylinder(KNOB_D/2, KNOB_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k = fillet(k.edges().group_by(Axis.Z)[-1], 4.0)
    k = fillet(k.edges().group_by(Axis.Z)[0], 0.8)
    k -= Cylinder(KNOB_D/2-2.4, KNOB_H-5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k += Cylinder(7.5, KNOB_H-3, align=(Align.CENTER, Align.CENTER, Align.MIN))   # Dom für den Stiel
    k -= hex_prism(HEX+HEX_CL, 6.0)
    return k

PARTS = {
    # erster V4-Druck (untere Spirale fest im Rahmen)
    'S1_Rahmen_untere_Spirale_270':  lambda: frame_lower(270),
    'S2_obere_Spirale_270':          lambda: spiral_disc(270),
    'S3_Rahmen_untere_Spirale_240':  lambda: frame_lower(240),
    'S4_obere_Spirale_240':          lambda: spiral_disc(240),
    'S5_Stiel_SW7':                  stem,
    'S6_Knopf_D50':                  knob,
    # V4b steckbar: Fußring + Scheibe + Zwischenring + Scheibe, beide Scheiben gleich
    'S7_Fussring':                   foot_ring,
    'S8_Zwischenring_H20':           lambda: spacer(20),
    'S9_Zwischenring_H24':           lambda: spacer(24),
    'S10_Spirale_270':               lambda: spiral_disc(270),
    'S11_Spirale_300':               lambda: spiral_disc(300),
    'S12_Stufenstift_H20':           lambda: stem_step(20),
    'S13_Stufenstift_H24':           lambda: stem_step(24),
    # V4c: Knopf höher, Stift dünner, Distanzhülse
    'S15_Stufenstift_H20_V4c':       lambda: stem_v4c(20),
    'S16_Distanzhuelse_6':           sleeve_v4c,
    'S17_Distanzhuelse_8':           lambda: sleeve_v4c(8.0),
    'S18_Stufenstift_H20_V4c_Bohrung3,2': lambda: stem_v4c(20, bore=3.2),
    'S19_Fussring_Kabel':            lambda: foot_ring(True),
    'S20_Fussring_Kabel_Nut':        lambda: foot_ring(True, True),
    'S21_Spirale_270_Nut':           lambda: spiral_disc(270, True),
    'S22_Fussring_locker':           lambda: foot_ring(loose=True),
    'S23_Zwischenring_H20_locker':   lambda: spacer(20, loose=True),
    # V4d: weicher in X/Y und Yaw (Arm 1,6 breit × 2,4 dick, Abstand 24), Z und Kippen etwa wie bisher
    'S24_Spirale_270_W1,6_T2,4':     lambda: spiral_disc(270, w=1.6, t=2.4),
    'S25_Zwischenring_H24_T2,4_locker': lambda: spacer(24, loose=True, t=2.4),
    'S26_Stufenstift_H24_T2,4':      lambda: stem_v4c(24, t=2.4),
    # V4e: Yaw noch weicher (360°, Arm 1,7 × 3,0, Abstand 24)
    'S27_Spirale_360_W1,7_T3':       lambda: spiral_disc(360, w=1.7, t=3.0),
    'S28_Zwischenring_H24_T3_locker': lambda: spacer(24, loose=True, t=3.0),
    'S29_Stufenstift_H24_T3':        lambda: stem_v4c(24, t=3.0),
    'S30_Fussring_locker_T3':        lambda: foot_ring(loose=True, t=3.0),
}

def assembly_v4c(sweep=270, h=20):
    z0 = FOOT
    return [foot_ring(), Pos(0, 0, z0)*spiral_disc(sweep), Pos(0, 0, z0+T)*spacer(h),
            Pos(0, 0, z0+h)*spiral_disc(sweep), Pos(0, 0, z0)*stem_v4c(h),
            Pos(0, 0, z0+h+T)*sleeve_v4c(), Pos(0, 0, z0+h+T+GAP_V4C)*knob()]

def assembly(sweep=270, h=H):
    """V4b steckbar."""
    z0 = FOOT
    return [foot_ring(), Pos(0, 0, z0)*spiral_disc(sweep), Pos(0, 0, z0+T)*spacer(h),
            Pos(0, 0, z0+h)*spiral_disc(sweep), Pos(0, 0, z0)*stem_step(h), Pos(0, 0, z0+h+T+STOP_GAP)*knob()]

# ---- V4e voll: Außenringe bündig mit dem Unterteil (Gesamtmodell_V4/unterteil.py) ----
FULL_OD = 72.4                      # wie Unterteil
FULL_SCREW_R, FULL_SCREW_ANG, FULL_SCREW_D = 33.2, (30, 150, 270), 2.9
ANT_A0, ANT_A1, ANT_R0, ANT_R1, ANT_TOP = 170.0, 250.0, 29.7, 30.9, 36.3 - 31.5   # Antenne ragt 4,8 mm ins Oberteil
CABLE_ANG, CABLE_W, CABLE_RAD = 90.0, 3.0, 2.5                     # ungenutzt: Litzen laufen innen bei 120°, R23,3

def _widen(p, h, screw_d=FULL_SCREW_D):
    """Außenring von RING_OUT auf FULL_OD verbreitern, Schraubenlöcher durch (Sensorlitzen laufen innen, kein Kabelkanal)."""
    p += Cylinder(FULL_OD/2, h, align=(Align.CENTER, Align.CENTER, Align.MIN)) - Cylinder(RING_OUT - 0.5, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for a in FULL_SCREW_ANG:
        p -= Pos(FULL_SCREW_R*math.cos(math.radians(a)), FULL_SCREW_R*math.sin(math.radians(a)), 0) * Cylinder(screw_d/2, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p

def _ant_groove(h):
    pts = [(ANT_R1*math.cos(math.radians(ANT_A0 + (ANT_A1-ANT_A0)*k/40)), ANT_R1*math.sin(math.radians(ANT_A0 + (ANT_A1-ANT_A0)*k/40))) for k in range(41)]
    pts += [(ANT_R0*math.cos(math.radians(ANT_A1 - (ANT_A1-ANT_A0)*k/40)), ANT_R0*math.sin(math.radians(ANT_A1 - (ANT_A1-ANT_A0)*k/40))) for k in range(41)]
    with BuildSketch() as sk:
        Polygon(*pts, align=None)
    return extrude(sk.sketch, h)

LITZE_ANG, LITZE_R0, LITZE_R1, LITZE_W = 125.0, 20.9, 26.2, 3.4    # Aussparung für das Sensorlitzen-Bündel Ø2,8 (wie oberteil.cable_notch)

def _litze_notch(h):
    a = LITZE_ANG
    return Pos((LITZE_R0+LITZE_R1)/2*math.cos(math.radians(a)), (LITZE_R0+LITZE_R1)/2*math.sin(math.radians(a)), -0.5) * Rot(0, 0, a) * \
        Box(LITZE_R1 - LITZE_R0, LITZE_W, h + 1, align=(Align.CENTER, Align.CENTER, Align.MIN))

def foot_ring_full(t=3.0):
    """Fußring Ø72,4, steht auf dem Unterteil. Unten Nut für das obere Ende der Folienantenne."""
    f = ring(0, FOOT)
    f = _widen(f, FOOT)
    f -= _ant_groove(ANT_TOP + 0.5)
    f -= _litze_notch(FOOT)
    for p in pin(FOOT, t + SOCK - 0.3, PIN_D_LOOSE): f += p
    return f

def spiral_disc_full(sweep=360, w=1.7, t=3.0):
    return _widen(spiral_disc(sweep, w=w, t=t), t) - _litze_notch(t)

def spacer_full(h=24, t=3.0, screw_d=2.2):
    """screw_d: 2,2 = Kernloch (Schraube endet hier), 2,9 = Durchgang (z. B. für den unteren Teil, wenn geteilt)."""
    return _widen(spacer(h, loose=True, t=t), h - t, screw_d)   # Kernloch: M2,5 von unten schraubt sich hier ein

PARTS.update({
    'S31_Fussring_D72': lambda: foot_ring_full(),
    'S32_Spirale_360_W1,7_T3_D72': lambda: spiral_disc_full(),
    'S33_Zwischenring_H24_T3_D72': lambda: spacer_full(),
})

if __name__ == '__main__':
    import os
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    os.makedirs(out, exist_ok=True)
    for n in (sys.argv[2:] or PARTS):
        p = PARTS[n]()
        print(f'{n}: solids={len(p.solids())} vol={p.volume:.0f} valid={p.is_valid}', flush=True)
        export_stl(p, f'{out}/{n}.stl', tolerance=0.02, angular_tolerance=0.15)
        export_step(p, f'{out}/{n}.step')

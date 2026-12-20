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
HEX_CL = 0.25                    # Spiel Sechskant (Presspassung ~0,1-0,25)
PIN_D, PIN_H, PIN_R = 3.0, 2.5, 27.25
STOP_GAP = 4.0                   # Luft Knopf-Unterseite über Rahmen = Überlastanschlag
KNOB_D, KNOB_H = 50.0, 14.0

def spiral_arm(phase_deg, sweep=SWEEP, n=60):
    pts_c = []
    for k in range(n+1):
        f = k/n
        r = (R_HUB-0.5) + (R_RING+0.5-(R_HUB-0.5))*f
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

def spiral_layer(sweep=SWEEP):
    s = Cylinder(R_HUB, T, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for a in range(ARMS):
        s += spiral_arm(360*a/ARMS, sweep)
    s -= hex_prism(HEX+HEX_CL, T)
    return s

def ring(z0, h):
    r = Pos(0, 0, z0) * Cylinder(RING_OUT, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return r - Pos(0, 0, z0) * Cylinder(R_RING, h, align=(Align.CENTER, Align.CENTER, Align.MIN))

def pins_pos():
    return [(PIN_R*math.cos(math.radians(a)), PIN_R*math.sin(math.radians(a))) for a in (30, 150, 270)]

def frame_lower(sweep=SWEEP):
    """Rahmen mit unterer Spirale (druckt flach, Spirale liegt auf dem Bett)."""
    f = spiral_layer(sweep) + ring(0, H)
    f = fillet(f.edges().filter_by(GeomType.CIRCLE).filter_by(lambda e: abs(e.radius-RING_OUT) < 0.01).group_by(Axis.Z)[-1], 1.0)
    for x, y in pins_pos():
        f += Pos(x, y, H) * Cylinder(PIN_D/2, PIN_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return f

def plate_upper(sweep=SWEEP):
    """Obere Spiralscheibe, liegt mit dem Ring auf dem Rahmen, Löcher für die Stifte."""
    p = spiral_layer(sweep) + ring(0, T)
    for x, y in pins_pos():
        p -= Pos(x, y, 0) * Cylinder(PIN_D/2+0.15, T, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p

def stem():
    """Sechskant-Stiel: unten in untere Nabe, durch obere Nabe, oben in den Knopf."""
    top = H + T + STOP_GAP + 6.0      # 6 mm im Knopf
    s = hex_prism(HEX, top)
    return chamfer(s.edges().group_by(Axis.Z)[-1], 0.4)

def knob():
    k = Cylinder(KNOB_D/2, KNOB_H, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k = fillet(k.edges().group_by(Axis.Z)[-1], 4.0)
    k = fillet(k.edges().group_by(Axis.Z)[0], 0.8)
    k -= Cylinder(KNOB_D/2-2.4, KNOB_H-5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k += Cylinder(7.5, KNOB_H-3, align=(Align.CENTER, Align.CENTER, Align.MIN))   # Dom für den Stiel
    k -= hex_prism(HEX+HEX_CL, 6.0)
    return k

PARTS = {
    'S1_Rahmen_untere_Spirale_270':  lambda: frame_lower(270),
    'S2_obere_Spirale_270':          lambda: plate_upper(270),
    'S3_Rahmen_untere_Spirale_240':  lambda: frame_lower(240),
    'S4_obere_Spirale_240':          lambda: plate_upper(240),
    'S5_Stiel_SW7':                  stem,
    'S6_Knopf_D50':                  knob,
}

def assembly(sweep=270):
    z_knob = H + T + STOP_GAP
    return [frame_lower(sweep), Pos(0, 0, H)*plate_upper(sweep), stem(), Pos(0, 0, z_knob)*knob()]

if __name__ == '__main__':
    import os
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    os.makedirs(out, exist_ok=True)
    for n in (sys.argv[2:] or PARTS):
        p = PARTS[n]()
        print(f'{n}: solids={len(p.solids())} vol={p.volume:.0f} valid={p.is_valid}', flush=True)
        export_stl(p, f'{out}/{n}.stl', tolerance=0.02, angular_tolerance=0.15)
        export_step(p, f'{out}/{n}.step')

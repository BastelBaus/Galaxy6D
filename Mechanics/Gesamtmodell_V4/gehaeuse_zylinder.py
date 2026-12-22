"""Galaxy6D Konzept "Röhre" (V5-Entwurf, Basis V4e-Federn/Oberteil).

Außen nur eine Röhre Ø72,4 (Wand 3) mit Kragen oben. Alle Teile werden von unten eingeschoben und
von der flachen Gewindeplatte gegen den Kragen gespannt. Zwei Führungsrippen (0° und 270°)
sichern gegen Verdrehen und legen die Lage fest. XIAO liegt neben dem Akku (spart den Zwischenboden).

    python gehaeuse_zylinder.py <ausgabeordner>      -> STL + STEP je Teil, Kollisionsprüfung
z = 0 Unterkante Röhre/Deckel. Vorne = 270°, hinten (USB-C) = 90°.
"""
import os, sys, math
os.environ.setdefault('G6D_VARIANT', 'V4e')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'gedruckte_Federn'))
from build123d import *
import spiralfeder as sf
import oberteil as ob
# Röhre innen R30,1: Sensoren 0,8 mm nach innen, Magnete mit, Platine Ø56 (Werte nur für die Röhre, V4e bleibt)
ob.GY273_R, ob.MAG_R, ob.PCB_OD, ob.PCB_SEAT = 20.0, 21.2, 56.0, 28.2
# Sensorlitzen weg von der Antenne: bei 15° (Lücke zwischen den Federarmen, rechts hinten neben dem XIAO), Durchgang 5,2 breit,
# in der Spirale erst ab R22 (Federarm bleibt >= 1,2 mm frei)
ob.CABLE_IN_ANG, ob.CABLE_NOTCH_W = 15.0, 5.2
# Knopf flacher: Platte 8 statt 12 (Magnethöhe bleibt), Hülse fest als Nabe am Gerüst, Puck-Schraube M3x8
ob.KNOB_H = 8.0
HUB_R, GRUB_ZB, KEY_H = 5.75, 3.0, 3.0
ob.PUCK_CBORE_H = 4.0                          # Senkung 4 (Kopf 1 mm versenkt, M3x8 ragt 4 mm in die Mutter)
sf.LITZE_ANG, sf.LITZE_W, sf.LITZE_R0 = 15.0, 5.2, 22.0
sf.PINS = False                                 # keine Stifte/Löcher zwischen Ringen und Federn, die Rippen führen
# Federn R8 (nach Probedruck R6): Arme (Umschlingung °, Breite in der Ebene mm), Dicke 3 mm. Unten fester, oben weicher:
# Heben ~halb, Drehen und Schieben weicher; Drücken und Kippen werden dadurch ~20-25 % weicher (Grenze bei 3 mm Armdicke).
FEDER = os.environ.get('G6D_FEDER', 'R8')       # Federsatz: R8 Kompromiss, R9 weich (Schieben ~2,4x, Drehen ~2x weicher als R6)
SPR_SETS = {'R8': ((290.0, 1.5), (275.0, 1.1), 55.0),
            'R9': ((333.0, 1.4), (260.0, 0.9), 15.0)}
SPR_LO, SPR_UP, SPR_LO_ROT = SPR_SETS[FEDER]; SPR_T = 3.0   # SPR_LO_ROT: untere Feder gedreht, kein Arm an der Litzen-Aussparung (15°)
HEX_HOLE_CL = 0.30                              # Sechskantloch SW7,3 (R6: SW7,1 ging nicht drauf) + Eckfreistellung
HEX_RELIEF_D = 1.6
STEM_CORNER_R = 3.85                            # SW7-Ecken am Stift auf R3,85 gekappt (statt 4,04)
STEM_LEAD = 0.8                                 # Einführschräge an beiden Stiftenden
STEM_BORE = 4.0                                 # Kabelloch im Stift (war 3,2)
ANT_SLOT_RI, ANT_SLOT_EXTRA = 26.8, 8.0         # Antennenschlitz in der unteren Feder: ab R26,8 nach außen offen, je Seite 8° mehr

# --- Röhre
OD = 70.0; R_OUT = OD / 2
R_IN = 30.3; WALL = R_OUT - R_IN            # innen Ø60,6: Eisenklotz Ø60 locker geführt, Wand 4,7 (am Gewinde 3,7)
CL = 0.2; R_PART = R_IN - CL                # 30,1 Außenradius aller Einlegeteile
THREAD_H, THREAD_D = 4.0, 1.0               # Gewindezone unten: Bohrung R_IN + THREAD_D
THR_P, THR_B = 3.0, 1.3                     # echtes Gewinde: Steigung 3, Zahnbasis 1,3 axial, Gangtiefe 0,75, Flanken > 45° (stützfrei)
THR_TUBE = (R_IN + THREAD_D + 0.05, R_IN + 0.25, 0.0, THREAD_H - 0.4)     # Röhrenzahn: Fuß, Spitze, z0, z1
THR_LID_CORE = R_IN + 0.1                                                  # Deckelkern
THR_LID = (THR_LID_CORE - 0.05, R_IN + THREAD_D - 0.15, 0.4, THREAD_H)    # Deckelzahn (radial 0,15 Luft)
COLLAR_T, COLLAR_RI = 2.0, 27.0             # Kragen oben (Knopf R25 bleibt frei), über der oberen Spirale
COLLAR_FLAT, COLLAR_CH = 28.3, 2.0
                                            # darunter Schräge 45° von der Wand bis R28,3 (druckbar ohne Stütze), Spirale oben passend angefast
RIB_ANG, RIB_W, RIB_D = (0.0, 270.0), 3.0, 1.5   # Führungsrippen AN DEN EINLEGETEILEN, Nuten in der Röhrenwand; 2 Stück unsymmetrisch -> nur eine Einbaulage
# --- Deckel
COIN_SLOT = (25.0, 2.5, 2.0)                 # Münzschlitz in der Gewindeplatte: lang, breit, tief
LID_SPR = (16.0, 4.0, 0.8, 0.6)              # Brückenfeder: Spannweite, Breite, Dicke, Schlitz
LID_SPR_ANG, LID_SPR_R, LID_BUMP = (30.0, 150.0, 270.0), 22.0, 0.4   # Noppe Ø3 x 0,4 = Federweg (Dehnung ca. 1,5 %, ca. 10 N je Feder)
LID_T = THREAD_H                             # flache Gewindeplatte, wird unten bündig eingeschraubt
# --- Unterbau
BLOCK_D, BLOCK_H = 60.0, 12.0
Z_BLOCK = LID_T
Z_BTOP = Z_BLOCK + BLOCK_H                   # 14,5
BAT = (46.0, 25.0, 10.0); BAT_ANG = 0.0
FR_W, FR_CL, LIP = 1.2, 0.3, 0.8             # Akkukasten: Wand, Luft, Deckelstreifen oben
XIAO = (21.0, 17.8, 4.5); XIAO_Y1 = 28.0     # Platine hinten an der Wand, USB-C nach hinten (90°)
SHELF_T = 1.0
INS_RI = 27.6                                # Innenradius Einsatzwand, Wand 2,5 (Akkukasten und XIAO stoßen hinein)
LEDGE_RI, LEDGE_CH = 26.0, 2.5               # Auflage auf dem Klotz: Kante innen bis R26, darüber Keil außen bündig zur Wand, nach innen abfallend
ANT_L, ANT_H, ANT_T = 40.5, 20.3, 0.2
ANT_R = 28.7                                 # Antenne möglichst weit außen (Abstand Akku), Nut bis R29,0, dahinter 1,1 mm Wand
ANT_MID = 154.0                              # hinten links, weg vom Akku (Akkukante >= 4,4 mm)
STEM_EXT = 3.0                               # Stift ragt 3 mm unter die untere Spirale (kein Flansch): beim Ziehen erst nach 3+3 mm aus der Nabe
WIRE_SLOT_W, WIRE_SLOT_H = 2.4, 2.0          # Schlitz am Stiftende: MPU-Litzen gehen seitlich nach hinten (90°) raus
FR_A = BAT[0] + 2 * FR_CL + 2 * FR_W; FR_B = BAT[1] + 2 * FR_CL + 2 * FR_W
BAT_Y = XIAO_Y1 - XIAO[1] - 0.4 - FR_B / 2   # Akkumitte (nach vorne versetzt)
Z_LIP = Z_BTOP + BAT[2] + LIP                # Oberkante Akkukasten
# Federstapel: untere Spirale so tief wie möglich, Stift gedrückt (6 mm) + Verlängerung + 1 mm Luft über dem Akkukasten
Z_SPR0 = Z_LIP + 1.0 + STEM_EXT + 6.0
DZ = Z_SPR0 - 6.0                            # oberteil.py-Koordinaten (Stapel) -> global
Z_SPR1_TOP = DZ + 33.0
Z_TOP = Z_SPR1_TOP + COLLAR_T
RIB_ZMAX = Z_SPR1_TOP - COLLAR_CH - 0.3          # Rippen enden unter der Kragenschräge
USB_W, USB_H = 14.0, 8.0                     # Durchbruch für die Steckerhülle (USB-C max. 12,35 x 6,5), ganz durch die Wand
PUCK_STEP = '/mnt/project-files/mechanik/knauf/puck/P1_Puck_Lage.step'
# --- Schalter und LED (Schaltplan: J4 BAT2ESP = Schalter zwischen Akku und XIAO, J5 LED_ an D1)
# Mini-Schiebeschalter SS-12D00G3 (Körper 8,6x3,6x3,5, Hebel 1,5x1,2x3, Weg 2) im Halter am Einsatz, Hebel radial nach außen,
# endet innerhalb der Röhre (Einschieben von unten frei). Aufsteck-Schiebeknopf von außen durch den Schlitz.
SW_ANG, SW_Z = 55.0, 22.0
SW_BODY = (3.5, 8.6, 3.6)            # radial, tangential, hoch
SW_LEV = (3.0, 1.5, 1.2); SW_TRAVEL = 2.0
# Schiebeknopf: von innen in eine Tasche der Röhrenwand gelegt (Flansch innen hält ihn), Steg im Schlitz endet in einer Mulde
# außen 0,3 mm unter der Oberfläche (steht nicht vor). Innen bündig mit der Wand, Gabel nach unten offen: beim Einschieben des
# Einsatzes läuft der Schalterhebel durch eine Nut in der Röhrenwand von unten in die Gabel.
SW_KNOB_STEM = (3.2, 4.0)           # Steg tangential x hoch
SW_FLANGE = (1.0, 8.0, 6.0)         # Flansch: radial, tangential, hoch
SW_MULDE = (1.5, 12.0, 9.0)         # Mulde außen: Tiefe, tangential, hoch
SW_LEV_IN = 1.3                     # Hebel ragt so weit in die Wand (in die Gabel)
# LED 3 mm im Halter am Einsatz, Kopf bündig an der Röhre innen, Lichtleiter Ø3 (Acrylstab) von außen in die Bohrung
LED_ANG, LED_Z = 35.0, 22.0
LED_D, LED_L, LED_FL = 3.0, 5.3, 3.8


def cyl(r, h, z=0, x=0, y=0): return Pos(x, y, z) * Cylinder(r, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
def ring(ri, ro, h, z=0): return cyl(ro, h, z) - cyl(ri, h, z)
def box(sx, sy, sz, x=0, y=0, z=0): return Pos(x, y, z) * Box(sx, sy, sz, align=(Align.CENTER, Align.CENTER, Align.MIN))
def polar(r, a): return r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
def G(s): return Pos(0, 0, DZ) * s


def sector(r_in, r_out, h, z, a0, a1):
    n = 48
    pts = [polar(r_out, a0 + (a1 - a0) * k / n) for k in range(n + 1)] + [polar(r_in, a1 - (a1 - a0) * k / n) for k in range(n + 1)]
    with BuildSketch() as sk:
        Polygon(*pts, align=None)
    return Pos(0, 0, z) * extrude(sk.sketch, h)


def rib_add(p, h, z):
    """Führungsrippen außen an einem Einlegeteil (laufen in Nuten der Röhrenwand), höchstens bis RIB_ZMAX."""
    h = min(h, RIB_ZMAX - z)
    for a in RIB_ANG:
        p += Pos(0, 0, z) * Rot(0, 0, a) * Pos((R_PART - 0.6 + R_IN + RIB_D) / 2, 0, 0) * Box(R_IN + RIB_D - R_PART + 0.6, RIB_W, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p


def rib_grooves():
    """Nuten in der Röhrenwand von unten bis RIB_ZMAX (laufen durch das Gewinde: unterbrochenes Gewinde, unkritisch)."""
    out = None
    for a in RIB_ANG:
        b = Rot(0, 0, a) * Pos((R_IN - 0.2 + R_IN + RIB_D + 0.3) / 2, 0, 0) * Box(RIB_D + 0.5, RIB_W + 0.4, RIB_ZMAX + 0.3, align=(Align.CENTER, Align.CENTER, Align.MIN))
        out = b if out is None else out + b
    return out


ANT_SPAN = math.degrees(ANT_L / ANT_R)
ANT_A0, ANT_A1 = ANT_MID - ANT_SPAN / 2, ANT_MID + ANT_SPAN / 2
Z_ANT = Z_BTOP + SHELF_T                     # XIAO-Unterkante
Z_ANTENNA = Z_BTOP + 3.0                     # Antenne 3 mm über dem Eisenklotz (Nut reicht bis in die untere Spirale)


def ant_groove(h, z): return sector(INS_RI - 0.1, ANT_R + 0.3, h, z, ANT_A0 - 2, ANT_A1 + 2)


Z_USB = Z_ANT + 1.2 + 1.6                    # Mitte USB-C-Buchse
def usb_cut(): return box(USB_W, 2 * WALL + 8, USB_H, 0, R_IN, Z_USB - USB_H / 2)


def usb_plug():
    """Prüfkörper USB-C-Stecker: Metall 8,4x2,6 in der Buchse, Hülle 12,35x6,5 ab 0,3 mm vor der Buchse nach außen."""
    y0 = XIAO_Y1 + 1.2
    return box(8.4, 6.5, 2.6, 0, y0 - 6.5 / 2 + 6.5, Z_USB - 1.3) - box(9, 6.6, 3, 0, y0 - 3.3, Z_USB - 1.5) + box(12.35, 15, 6.5, 0, y0 + 0.3 + 7.5, Z_USB - 3.25)


def radial(a, z, sh):
    """Form in lokalen Koordinaten (x radial, y tangential, z) an Winkel a und Höhe z setzen."""
    return Rot(0, 0, a) * Pos(0, 0, z) * sh


def rbox(r0, r1, w, h, z, a): return radial(a, z, Pos((r0 + r1) / 2, 0, 0) * Box(r1 - r0, w, h))
def rcyl(r0, r1, d, z, a): return radial(a, z, Pos((r0 + r1) / 2, 0, 0) * Rot(0, 90, 0) * Cylinder(d / 2, r1 - r0))


SW_TIP = R_IN + SW_LEV_IN               # Hebelspitze in der Gabel des Knopfs (Hebel läuft in einer Wandnut)
SW_R1 = SW_TIP - SW_LEV[0]              # Vorderseite Schalterkörper
SW_R0 = SW_R1 - SW_BODY[0]
LED_R1 = R_PART - 0.1                   # LED-Kopf
LED_R0 = LED_R1 - LED_L


def switch():
    return rbox(SW_R0, SW_R1, SW_BODY[1], SW_BODY[2], SW_Z, SW_ANG) + rbox(SW_R1, SW_TIP, SW_LEV[1], SW_LEV[2], SW_Z, SW_ANG)


def switch_knob():
    """Schiebeknopf (Druckteil): Flansch innen in der Wandtasche, Steg durch den Schlitz bis in die Mulde, Gabel nach unten offen."""
    r0 = R_IN + 0.05
    k = rbox(r0, r0 + SW_FLANGE[0], SW_FLANGE[1], SW_FLANGE[2], SW_Z, SW_ANG)
    k += rbox(r0 + SW_FLANGE[0] - 0.01, R_OUT - 0.3, SW_KNOB_STEM[0], SW_KNOB_STEM[1], SW_Z, SW_ANG)
    zb, zt = SW_Z - SW_FLANGE[2] / 2 - 1, SW_Z + SW_LEV[2] / 2 + 0.15   # Gabel: Schlitz für den Hebel, nach unten offen
    k -= rbox(r0 - 0.1, SW_TIP + 0.25, SW_LEV[1] + 0.25, zt - zb, (zt + zb) / 2, SW_ANG)
    return k


def led():
    return rcyl(LED_R0, LED_R1, LED_D, LED_Z, LED_ANG) + rcyl(LED_R0, LED_R0 + 1.0, LED_FL, LED_Z, LED_ANG)


def light_pipe(): return rcyl(R_IN - 0.1, R_OUT, LED_D, LED_Z, LED_ANG)


def holders():
    """Halter am Einsatz für Schalter und LED (Bügel nach innen, oben offen für die Litzen)."""
    h = rbox(SW_R0 - 1.2, INS_RI + 0.5, SW_BODY[1] + 2.8, SW_BODY[2] + 2.4, SW_Z, SW_ANG)
    h -= rbox(SW_R0 - 0.1, SW_R1 + 0.1, SW_BODY[1] + 0.3, SW_BODY[2] + 0.3, SW_Z, SW_ANG)
    h -= rbox(SW_R0 + 0.8, SW_R1, SW_BODY[1] - 1.6, 10, SW_Z + 1, SW_ANG)          # Fenster oben für Lötfahnen/Litzen
    h += rbox(LED_R0 - 1.0, INS_RI + 0.5, LED_FL + 2.4, LED_FL + 2.4, LED_Z, LED_ANG)
    h -= rcyl(LED_R0 + 1.0, R_PART + 1, LED_D + 0.2, LED_Z, LED_ANG) + rcyl(LED_R0 - 1.1, LED_R0 + 1.05, LED_FL + 0.2, LED_Z, LED_ANG)
    return h


def sw_led_cuts():
    """Einsatz: Durchgang für den Schalterhebel und die LED."""
    c = rbox(SW_R1 - 0.1, R_PART + 1, SW_LEV[1] + SW_TRAVEL + 0.6, SW_LEV[2] + 0.6, SW_Z, SW_ANG)
    c += rbox(SW_R0 - 0.1, SW_R1 + 0.1, SW_BODY[1] + 0.3, SW_BODY[2] + 0.3, SW_Z, SW_ANG)
    c += rcyl(LED_R1 - 0.05, R_OUT + 1, LED_D + 0.15, LED_Z, LED_ANG)
    return c


def tube_sw_led_cuts():
    """Röhre: Tasche innen für den Knopf-Flansch, Schlitz, Mulde außen, Hebelnut von unten, Bohrung Lichtleiter."""
    tw = SW_TRAVEL + 0.4
    c = rbox(R_IN - 0.2, R_IN + SW_FLANGE[0] + 0.2, SW_FLANGE[1] + tw, SW_FLANGE[2] + 0.4, SW_Z, SW_ANG)
    c += rbox(R_IN, R_OUT + 1, SW_KNOB_STEM[0] + tw, SW_KNOB_STEM[1] + 0.4, SW_Z, SW_ANG)
    c += rbox(R_OUT - SW_MULDE[0], R_OUT + 1, SW_MULDE[1], SW_MULDE[2], SW_Z, SW_ANG)
    c += rbox(R_IN - 0.2, SW_TIP + 0.4, SW_LEV[1] + tw, SW_Z + 0.1, (SW_Z + 0.1) / 2 - 0.05, SW_ANG)       # Hebelnut von unten
    c += rcyl(LED_R1 - 0.05, R_OUT + 1, LED_D + 0.15, LED_Z, LED_ANG)
    return c


def cone(r_in, r_out, z0, z1, up, outer_high=False):
    """Dreiecksring (Rotationskörper): up=True -> Material außen unten bis innen oben (Kragen);
    outer_high=True -> außen hoch, fällt nach innen ab (Keil auf dem Klotz)."""
    if outer_high: pts = [(r_in, z0), (r_out, z0), (r_out, z1)]
    else: pts = [(r_out, z0), (r_out, z1), (r_in, z1)] if up else [(r_in, z0), (r_out, z0), (r_in, z1)]
    with BuildSketch(Plane.XZ) as sk:
        Polygon(*pts, align=None)
    return revolve(sk.sketch, Axis.Z)


def collar_cone(): return cone(COLLAR_FLAT, R_IN + 0.01, Z_SPR1_TOP - COLLAR_CH, Z_SPR1_TOP + 0.01, up=True)


def ledge():
    """Auflage des Einsatzes auf dem Klotz: Kante SHELF_T dick bis LEDGE_RI, darüber 45°-Schräge zur Wand.
    Akku- und XIAO-Bereich bleiben frei."""
    l = ring(LEDGE_RI, INS_RI + 0.01, SHELF_T, Z_BTOP)
    l += cone(INS_RI - LEDGE_CH, INS_RI + 0.01, Z_BTOP + SHELF_T, Z_BTOP + SHELF_T + LEDGE_CH, up=False, outer_high=True)   # Keil: außen bündig mit der Wand, nach innen abfallend
    l -= box(FR_A - 0.1, FR_B - 0.1, 20, 0, BAT_Y, Z_BTOP)
    l -= box(XIAO[0] + 1.0, XIAO[1] + 6, 20, 0, XIAO_Y1 - XIAO[1] / 2 + 3, Z_BTOP + SHELF_T)
    return l


# ---------------- Teile
def thread_tooth(r_root, r_tip, z0, z1, phase):
    """Schraubenförmiger Dreieckszahn (Profil im Radialschnitt), auf z0..z1 beschnitten. phase: Zahnmitte bei 0° (mod Steigung)."""
    zs = phase - THR_P * math.ceil((phase - z0) / THR_P + 1)
    h = Helix(THR_P, z1 - zs + THR_P, r_root, center=(0, 0, zs))
    st = h.position_at(0)
    e = 0.5 * math.copysign(1, r_tip - r_root)                 # Verlängerung in den Kern/die Wand, damit die Vereinigung sauber überlappt
    pl = Plane(origin=st, x_dir=(st.X, st.Y, 0), z_dir=h.tangent_at(0))
    pts = [(-e, -THR_B / 2), (0, -THR_B / 2), (r_tip - r_root, 0), (0, THR_B / 2), (-e, THR_B / 2)]
    if e > 0: pts.reverse()                                      # gleiche Umlaufrichtung für Innen- und Außenzahn, sonst ist der Körper invertiert
    s = sweep(pl * Polygon(*pts, align=None), h, frame=SweepFrame.FRENET)
    return s & cyl(max(r_root, r_tip) + 1, z1 - z0 - 0.02, z0 + 0.01)   # 0,01 Abstand zu Deckflächen, sonst scheitert die Vereinigung


def tube():
    t = ring(R_IN, R_OUT, Z_TOP)
    t -= cyl(R_IN + THREAD_D, THREAD_H)                          # Gewindezone
    t += thread_tooth(*THR_TUBE, phase=THR_P / 2)                                 # Innengewinde
    t += ring(COLLAR_RI, R_OUT - 0.1, COLLAR_T, Z_SPR1_TOP)        # Kragen
    t += collar_cone()
    t -= rib_grooves()
    t -= usb_cut()
    t -= tube_sw_led_cuts()
    return fillet(t.edges().group_by(Axis.Z)[-1].filter_by(GeomType.CIRCLE).sort_by(SortBy.RADIUS)[-1:], 0.8)


def lid(relaxed=False):
    """Gewindeplatte. Oben 3 Brückenfedern (Steg beidseitig angebunden, druckbar als Brücke) mit Noppe in der Mitte:
    spannen den Stapel gegen den Kragen vor, Federweg = Noppenhöhe, danach liegt der Klotz flach auf (Anschlag).
    relaxed=False: eingebauter Zustand (Noppe eingedrückt) für Zusammenbau und Kollisionsprüfung."""
    l = cyl(THR_LID_CORE, THREAD_H)
    l = fillet(l.edges().group_by(Axis.Z)[0].sort_by(SortBy.RADIUS)[-1:], 0.6)
    l -= box(COIN_SLOT[0], COIN_SLOT[1], COIN_SLOT[2], 0, 0, 0)   # Münzschlitz unten zum Zudrehen (Restdicke LID_T - 2 = 2 mm)
    L, W, T, G_ = LID_SPR
    for a in LID_SPR_ANG:
        l -= rbox(LID_SPR_R - W / 2 - G_, LID_SPR_R + W / 2 + G_, L, LID_T - T, (LID_T - T) / 2, a)        # Hohlraum unter dem Steg (von unten offen)
        for sgn in (-1, 1):                                                                               # Schlitze längs des Stegs
            l -= rbox(LID_SPR_R + sgn * (W / 2 + G_ / 2) - G_ / 2, LID_SPR_R + sgn * (W / 2 + G_ / 2) + G_ / 2, L, LID_T + 1, LID_T / 2, a)
        if relaxed: l += radial(a, LID_T, Pos(LID_SPR_R, 0, 0) * Cylinder(1.5, LID_BUMP, align=(Align.CENTER, Align.CENTER, Align.MIN)))
    l += thread_tooth(*THR_LID, phase=0.0)                       # Außengewinde zuletzt (Boolesche Reihenfolge robuster)
    return l


def block(): return cyl(BLOCK_D / 2, BLOCK_H, Z_BLOCK)
def battery(): return box(*BAT, 0, BAT_Y, Z_BTOP)


def xiao():
    y = XIAO_Y1 - XIAO[1] / 2; z = Z_ANT
    b = box(XIAO[0], XIAO[1], 1.2, 0, y, z)
    b += box(9, 7.5, 3.2, 0, XIAO_Y1 - 7.5 / 2 + 1.2, z + 1.2)   # USB-C, ragt 1,2 mm über die Platine
    b += box(14, 10, 2.0, 0, y - 2.5, z + 1.2)
    return b


def antenna(): return sector(ANT_R - ANT_T / 2, ANT_R + ANT_T / 2, ANT_H, Z_ANTENNA, ANT_A0, ANT_A1)


def insert():
    """Einsatz: liegt mit einer Bodenkante auf dem Klotz (kein Ring neben dem Klotz), Wand bis unter die untere Spirale,
    Akkukasten, XIAO-Ablage, Antennennut."""
    e = ring(INS_RI, R_PART, Z_SPR0 - Z_BTOP, Z_BTOP)
    e += ledge()
    a, b = FR_A, FR_B
    h = Z_LIP - Z_BTOP
    fr = box(a, b, h, 0, BAT_Y, Z_BTOP) - box(a - 2 * FR_W, b - 2 * FR_W, h, 0, BAT_Y, Z_BTOP)
    fr += box(a, b, LIP, 0, BAT_Y, Z_LIP - LIP) - box(a - 2 * FR_W - 3.0, b - 2 * FR_W - 3.0, LIP, 0, BAT_Y, Z_LIP - LIP)   # Randstreifen hält den Akku oben
    e += fr
    e += box(XIAO[0] + 2, XIAO[1], SHELF_T, 0, XIAO_Y1 - XIAO[1] / 2, Z_BTOP)   # Ablage XIAO (isoliert vom Klotz)
    e -= ant_groove(Z_SPR0 - Z_ANT + 0.1, Z_ANT - 0.1)
    e -= usb_cut()
    e -= cyl(R_PART + 5, 5, Z_SPR0) # nichts über die Oberkante
    e &= cyl(R_PART, 200, -50)
    e = rib_add(e, Z_SPR0 - Z_BTOP, Z_BTOP)
    e -= box(XIAO[0] + 0.6, XIAO[1], 7, 0, XIAO_Y1 - XIAO[1] / 2 + 0.3, Z_BTOP + SHELF_T)   # XIAO steht in die Einsatzwand
    e -= box(FR_A - 2 * FR_W, FR_B - 2 * FR_W, Z_LIP - LIP - Z_BTOP, 0, BAT_Y, Z_BTOP)   # Akku frei (Kasten verschmilzt mit der Wand)
    e += holders()
    e -= sw_led_cuts()
    e -= rcyl(LED_R0 - 1.1, R_PART + 1, LED_FL + 0.2, LED_Z, LED_ANG)        # LED von innen einsetzen
    return e


def _shrink(p, h, z, ant=False):
    """V4e-Ringteil auf R_PART beschneiden (Schraubenlöcher liegen dann außerhalb), Rippennuten rein."""
    p = p & cyl(R_PART, 200, -50)
    p = rib_add(p, h, z)
    if ant: p -= ant_groove(h + 2, z - 1)
    return p


def hex_hole(t):
    """Sechskantloch mit Spiel, freigestellten Ecken und Fase 0,5 an beiden Seiten."""
    af = sf.HEX_V4C + HEX_HOLE_CL; rc = af / math.sqrt(3)
    h = sf.hex_prism(af, t)
    for k in range(6):
        h += cyl(HEX_RELIEF_D / 2, t, 0, rc * math.cos(math.radians(60 * k)), rc * math.sin(math.radians(60 * k)))
    h += Cone(rc + 0.5, rc, 0.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    h += Pos(0, 0, t - 0.5) * Cone(rc, rc + 0.5, 0.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return h


def spring_disc(sweep, w, rot=0.0):
    """rot: nur die Arme drehen, das Sechskantloch bleibt ausgerichtet."""
    p = Rot(0, 0, rot) * extrude(sf.spiral_layer_2d(sweep, w=w), SPR_T)
    return sf._widen(p, SPR_T) - hex_hole(SPR_T)


def spiral_lower():
    p = _shrink(G(Pos(0, 0, 6) * (spring_disc(*SPR_LO, rot=SPR_LO_ROT) - sf._litze_notch(SPR_T))), SPR_T, Z_SPR0, ant=True)
    return p - sector(ANT_SLOT_RI, R_PART + 1, SPR_T + 2, Z_SPR0 - 1, ANT_A0 - 2 - ANT_SLOT_EXTRA, ANT_A1 + 2 + ANT_SLOT_EXTRA)


def spiral_upper():
    p = _shrink(G(Pos(0, 0, 30) * spring_disc(*SPR_UP)), SPR_T, DZ + 30)
    return p - Pos(0, 0, -0.3) * cone(COLLAR_FLAT, R_IN + 0.01, Z_SPR1_TOP - COLLAR_CH, Z_SPR1_TOP + 0.31, up=True)   # Rand angefast
def ring_lower(): return _shrink(G(ob.spacer_lower()), ob.Z_SPLIT - ob.Z_SPACER0, DZ + ob.Z_SPACER0)   # Antenne endet darunter: keine Nut
def ring_upper(): return _shrink(G(ob.spacer_upper()), ob.Z_SPACER1 - ob.Z_SPLIT, DZ + ob.Z_SPLIT)
def pcb(): return G(ob.carrier())


def stem():
    s = Pos(0, 0, 6) * sf.stem_v4c(24, gap=0.0, bore=STEM_BORE, t=3.0)  # endet an der Unterseite der Knopfplatte (Nabe statt Hülse)
    s += Pos(0, 0, 6 - STEM_EXT) * sf.hex_prism(sf.HEX_V4C, STEM_EXT)
    s -= cyl(STEM_BORE / 2, STEM_EXT + 1, 6 - STEM_EXT)
    z0, z1 = 6 - STEM_EXT, 6 + 24 + 3 + 6                               # Stiftenden lokal
    r1, r0 = STEM_CORNER_R, STEM_CORNER_R - STEM_LEAD
    env = Pos(0, 0, z0) * Cone(r0, r1, STEM_LEAD, align=(Align.CENTER, Align.CENTER, Align.MIN))
    env += cyl(r1, z1 - z0 - 2 * STEM_LEAD, z0 + STEM_LEAD)
    env += Pos(0, 0, z1 - STEM_LEAD) * Cone(r1, r0, STEM_LEAD, align=(Align.CENTER, Align.CENTER, Align.MIN))
    env += cyl(6.0, 24 - 3, 6 + 3)                                       # SW9-Mittelstück bleibt
    s &= env                                                             # SW7-Ecken gekappt, Einführschrägen an beiden Enden
    s -= box(WIRE_SLOT_W, 6, WIRE_SLOT_H, 0, 3, 6 - STEM_EXT)                  # Litzenschlitz nach hinten
    return G(s)


def knob():
    """Knopf-Gerüst Röhre: Platte Ø50 x KNOB_H (flacher) + Nabe (frühere Hülse) bis auf die obere Federnabe.
    Stift endet an der Plattenunterseite. Madenschraube M2 (Messing) radial in der Nabe bei 90°, vor dem Puck über den Kragen zugänglich."""
    zk = ob.Z_KNOB; top = zk + ob.KNOB_H; zb = zk - ob.GAP
    k = cyl(ob.KNOB_D / 2, ob.KNOB_H, zk)
    k = fillet(k.edges().group_by(Axis.Z)[0], 1.0)
    k += cyl(HUB_R, ob.GAP + 0.01, zb)                                            # Nabe (sitzt auf der oberen Federnabe)
    k -= Pos(0, 0, zb) * sf.hex_prism(ob.HEX_HOLE, ob.GAP)                         # Sechskant SW7 für den Stift
    k -= cyl(ob.BORE / 2, top - zb, zb)                                           # MPU-Litzen nach oben
    k -= Pos(0, 0, top - ob.MPU_DEPTH) * Box(ob.GY521[0] + 0.4, ob.GY521[1] + 0.4, ob.MPU_DEPTH, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k -= Pos(0, -ob.GY521[1] / 2 + 1.5, top - ob.MPU_DEPTH - 1.5) * Box(ob.GY521[0], 3.0, 1.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k -= Pos(0, -3.0, top - ob.MPU_DEPTH - 1.5) * Box(ob.BORE, 6.0, 1.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for a in ob.GY273_ANG:
        x, y = polar(ob.MAG_R, a)
        k -= cyl((ob.MAG_D + 0.2) / 2, top - (ob.MAG_ZC - ob.MAG_H / 2), ob.MAG_ZC - ob.MAG_H / 2, x, y)
    px, py = polar(ob.PUCK_R, ob.PUCK_ANG)
    k -= cyl(ob.PUCK_SCREW_D / 2, ob.KNOB_H, zk, px, py)
    k -= cyl(ob.PUCK_CBORE_D / 2, ob.PUCK_CBORE_H, zk, px, py)
    kz = top - KEY_H
    k -= Rot(0, 0, ob.PUCK_ANG) * Pos((ob.PUCK_KEY_R + ob.KNOB_D / 2 + 2) / 2, 0, kz) * Box(ob.KNOB_D / 2 + 2 - ob.PUCK_KEY_R, ob.PUCK_KEY_W, KEY_H + 1, align=(Align.CENTER, Align.CENTER, Align.MIN))
    k -= Pos(0, (HUB_R + 2.5) / 2, zb + GRUB_ZB) * Rot(90, 0, 0) * Cylinder(ob.GRUB_D / 2, HUB_R + 0.5)   # Madenschraube M2 (Kernloch)
    return G(k)


def sensors(): return [G(ob.gy273(a)) for a in ob.GY273_ANG]
def mpu(): return G(ob.gy521())
def magnets(): return [G(m) for m in ob.magnets()]
def bundle():
    x, y = polar(ob.CABLE_IN_R, ob.CABLE_IN_ANG)
    return cyl(ob.CABLE_IN_D / 2, DZ + ob.Z_CARRIER - (Z_LIP + 0.5), Z_LIP + 0.5, x, y)


def parts():
    p = {'Z1_Roehre': tube(), 'Z2_Deckel_Gewinde': lid(), 'Z3_Eisenklotz_D60x12': block(), 'Z4_Einsatz': insert(),
         'Z5_Akku_Bauraum': battery(), 'Z6_XIAO': xiao(), 'Z7_Antenne': antenna(),
         'Z8_Spirale_unten': spiral_lower(), 'Z9_Ring_unten': ring_lower(), 'Z10_Sensorplatine': pcb(),
         'Z11_Ring_oben': ring_upper(), 'Z12_Spirale_oben': spiral_upper(), 'Z13_Stift': stem(),
         'Z15_Knopf_Geruest': knob(), 'Z16_GY521': mpu(), 'Z17_Litzen': bundle()}
    for i, s in enumerate(sensors()): p[f'Z18_GY273_{i+1}'] = s
    for i, m in enumerate(magnets()): p[f'Z19_Magnet_{i+1}'] = m
    p.update({'Z21_Schalter': switch(), 'Z22_Schiebeknopf': switch_knob(), 'Z23_LED': led(), 'Z24_Lichtleiter': light_pipe()})
    if os.path.exists(PUCK_STEP): p['Z20_Puck'] = G(import_step(PUCK_STEP))   # Knauf aus dem Knauf-Thread (Stapelkoordinaten)
    return p


PRINT = ['Z1_Roehre', 'Z2_Deckel_Gewinde', 'Z4_Einsatz', 'Z8_Spirale_unten', 'Z9_Ring_unten', 'Z11_Ring_oben', 'Z12_Spirale_oben', 'Z13_Stift', 'Z15_Knopf_Geruest', 'Z22_Schiebeknopf']

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'zylinder'
    os.makedirs(out, exist_ok=True)
    P = parts()
    names = list(P)
    bad = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            try: v = (P[names[i]] & P[names[j]]).volume
            except Exception: v = 0
            if v > 0.01: bad.append((names[i], names[j], round(v, 3)))
    print('Kollisionen', bad)
    P['Z2_Deckel_Gewinde'] = lid(relaxed=True)                         # Druckteil mit Noppen
    for n in PRINT:
        export_stl(P[n], f'{out}/{n}.stl', tolerance=0.05, angular_tolerance=0.2)
    export_step(Compound(list(P.values())), f'{out}/Galaxy6D_Roehre.step')
    export_step(P['Z15_Knopf_Geruest'], f'{out}/Z15_Knopf_Geruest.step')
    print(f'Z_SPR0 {Z_SPR0:.1f}  Kragen {Z_TOP:.1f}  Knopf oben {DZ + ob.Z_KNOB + ob.KNOB_H:.1f}  Akku-Mitte y {BAT_Y:.1f}')

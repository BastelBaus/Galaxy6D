# Gesamtmodell V4 (im Aufbau)

Untere Hälfte (`unterteil.py`), von unten:

| Teil | Maße | Hinweis |
|---|---|---|
| Deckel | Ø72,4 × 2 | 3 × M2,5 Senkkopf, schraubt den Sockel von unten zu |
| Eisenklotz | Ø60 × 12 | wird von unten eingesetzt, oben von der Haltekante (Ø56) gehalten |
| Akku HJ802540 | Bauraum 46 × 25 × 10 | wird vor dem Klotz von unten durch die Haltekante geschoben (Diagonale 52,4 < 56) und liegt auf dem Klotz |
| Unterteil | Ø72,4, Wand 6 mm | Haltekante, Akkuraum, Zwischenboden mit Kabeldurchführung, XIAO-Raum, USB-C-Ausschnitt |
| XIAO ESP32S3 | 21 × 17,8 | USB-C zur Wand (+Y) |
| Schrauben | 3 × M2,5 × 55 | bei 105°/225°/345° im Rand (120° symmetrisch, USB-C 90° und Antenne frei), gehen weiter ins Oberteil |
| Folienantenne XIAO | 40,5 × 20,3 | in einer Nut innen an der Wand bei 270° (gegenüber USB-C), z 16 bis 36,3, ragt 4,8 mm ins Oberteil, Anschluss in der Mitte, Kabel über den Zwischenboden zum XIAO |

Oberkante Unterteil z = 31,5 mm, dort liegt die Platine. Oberteil (Platine, Federmechanik, Knopf) folgt.
Außendurchmesser 72,4 statt 66: der Rand muss die Schrauben aufnehmen (Randbedingung Eisenblock, siehe ../README.md).

## Federmechanik auf dem Unterteil (V4e, Außenringe Ø72,4)

Steht direkt auf dem Unterteil (z 31,5): Fußring S31 (6 mm, unten Nut für die Antennenspitze bei 230°–310°),
Spirale S32 (360°, Arm 1,7 × 3,0), Zwischenring S33 (H24, innen Ø50, Kernlöcher Ø2,2 für die Schrauben),
Spirale S32, Stift S29 (SW7/SW9, T3), Hülse 6 mm, Knopf Ø50. Kabelkanal 3 × 2,5 bei 90° innen in den Ringwänden.
Schrauben 3 × M2,5 × 55 von unten bis in den Zwischenring. Gesamthöhe ca. 84,5 mm.

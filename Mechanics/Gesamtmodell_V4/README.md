# Gesamtmodell V4 (im Aufbau)

Untere Hälfte (`unterteil.py`), von unten:

| Teil | Maße | Hinweis |
|---|---|---|
| Deckel | Ø72,4 × 2 | 3 × M2,5 Senkkopf, schraubt den Sockel von unten zu |
| Eisenklotz | Ø60 × 12 | wird von unten eingesetzt, oben von der Haltekante (Ø56) gehalten |
| Akku HJ802540 | Bauraum 46 × 25 × 10 | wird vor dem Klotz von unten durch die Haltekante geschoben (Diagonale 52,4 < 56) und liegt auf dem Klotz |
| Unterteil | Ø72,4, Wand 6 mm | Haltekante, Akkuraum, Zwischenboden mit Kabeldurchführung, XIAO-Raum, USB-C-Ausschnitt |
| XIAO ESP32S3 | 21 × 17,8 | USB-C zur Wand (+Y) |
| Schrauben | 3 × M2,5 × 40 | bei 0°/120°/210° im Rand (USB-C 90° und Antenne frei), gehen weiter ins Oberteil |
| Folienantenne XIAO | 40,5 × 20,3 | in einer Nut innen an der Wand bei 270° (gegenüber USB-C), z 16 bis 36,3, ragt 4,8 mm ins Oberteil, Anschluss in der Mitte, Kabel über den Zwischenboden zum XIAO |

Oberkante Unterteil z = 31,5 mm, dort liegt die Platine. Oberteil (Platine, Federmechanik, Knopf) folgt.
Außendurchmesser 72,4 statt 66: der Rand muss die Schrauben aufnehmen (Randbedingung Eisenblock, siehe ../README.md).

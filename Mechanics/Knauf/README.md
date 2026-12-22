# Griffknauf über dem Knopf-Gerüst

## Gewählt: Puck, einteilig, eine Schraube von unten (`puck.py`)

![Montage](puck_montage.png)

- Ø61 × 15,2, 24,1 cm³, Oberseite geschlossen.
- **Passung:** Schürze zentriert auf dem Gerüst Ø50 (0,2 mm Luft, 6 Quetschrippen mit 0,1 mm Übermaß). Eine Nase vorne
  (270°, 6 mm breit) sitzt in einer Nut des Gerüsts und sperrt das Verdrehen, auch mit Quetschrippen. Klemmung noch nicht probegedruckt.
- **Schraube:** 1 × M3×12 Zylinderkopf von unten bei 270°/R12 in eine Einschmelzmutter M3 im Puck (höchstens 5 mm lang, Loch Ø4,0 × 5,5).
- **Gerüst:** statt der drei M2,5-Löcher ein Durchgang Ø3,4 mit Senkung Ø6,2 × 4,5 von unten bei 270°/R12, dazu die Nut bei 270°:
  6,2 breit, bis R23, z 44 bis 51. `O4_Vorschlag` zeigt das; maßgeblich ist `Gesamtmodell_V4/oberteil.py`.
- **Madenschraube M2×4** (Gerüst, 90°, z 41) bleibt: Die M3 läuft parallel zum Stift und kann ihn nicht klemmen.
- **Montage:** Puck und Gerüst verschrauben, zusammen auf den Stift stecken, Madenschraube von hinten mit Inbus 0,9 anziehen.
  Demontage umgekehrt; die MPU-Kabel brauchen dafür etwa 5 cm Reserve unter dem Stift.
- **Teile:** 1 × M3×12, 1 × Einschmelzmutter M3, 1 × Madenschraube M2×4, alles Messing (kein Stahl).
- **Druck:** Oberseite auf dem Bett (STL liegt schon so), ohne Stützen, größter Überhang 46°.
- **Geprüft** (`pruefung_puck.py`): keine Überschneidung außer den Rippen. Der Puckrand (z 42,8) berührt weder Spirale (z 33) noch
  Röhren-Kragen (z 35, ab R27) vor dem Gerüst. Mit dem Kragen setzt das Gerüst beim Kippen schon bei etwa 9° auf statt bei 13°
  (Näherung: Kippen um die Mitte zwischen den Federn).

## Erste Vorschläge (`knauf.py`)

![Varianten](knauf_varianten.png)

| | A Puck | B Mulden | C Pilz |
|---|---|---|---|
| Maße | Ø61 × 16 | Ø64 × 16 | Ø64 × 20 |
| Volumen Griff + Deckel | 21,8 cm³ | 26,5 cm³ | 32,0 cm³ |
| dünnste Schürzenwand | 2,8 mm | 2,7 mm | 4,3 mm |

- **Befestigung:** Griff mit 3 × M2,5×6 (Messing, Zylinderkopf) von oben in die Einschmelzmuttern des Gerüsts
  `O4_Knopf_Geruest` (V4e, R21, 30/150/270°). Der Deckel verdeckt die Schrauben, hält über 6 Quetschrippen
  (Übermaß 0,12 mm je Seite, noch nicht probegedruckt) und lässt sich an der Kerbe hinten (90°) aushebeln.
- **Anschläge:** Bis 25° Kippung, in jeder Richtung und auch gedrückt, erreicht immer das Gerüst zuerst die obere
  Spirale. Reserve beim Kipp-Anschlag (13,5°) mindestens 1,4 mm. Geprüft mit `pruefung.py`.
- **Druck:** Griff mit der Schürze nach unten; der innere Auflagering braucht Stützen (innen, später verdeckt).
  Deckel mit der Unterseite nach unten, ohne Stützen.
- **Material:** kein Filament mit Eisen/Stahl und keine Stahlschrauben, das stört die Magnetsensoren.

`python knauf.py stl`, `python pruefung.py stl <O4.stl>`, `python bilder.py ...` (braucht die Teile aus
`gedruckte_Federn` und `Gesamtmodell_V4`). Maße der Schnittstelle stehen oben in `knauf.py` und müssen zu
`Gesamtmodell_V4/oberteil.py` passen.

# Griffknauf über dem Knopf-Gerüst

## Gewählt: Puck, einteilig, von unten verschraubt (`puck.py`)

![Montage](puck_montage.png)

- Ø61 × 16, 24,5 cm³, Oberseite geschlossen. 3 × M2,5×12 Messing von unten durch das Gerüst in Einschmelzmuttern
  M2,5 (höchstens 5 mm lang, Loch Ø3,6 × 5,5) im Puck.
- **Gerüst:** braucht statt der Mutternlöcher Durchgang Ø2,9 und von unten eine Senkung Ø5,4 × 4 bei R21, 30/150/270°.
  Im Gerüst V4e umgesetzt; `O4_Vorschlag_Loecher` war der Vorschlag dazu, maßgeblich ist `Gesamtmodell_V4/oberteil.py`.
- **Montage:** Puck und Gerüst verschrauben, dann zusammen auf den Stift stecken. Demontage umgekehrt: Einheit
  abziehen und kippen. Dafür brauchen die MPU-Kabel etwa 5 cm Reserve unter dem Stift.
- **Sicherung nach oben:** Madenschraube M2×4 seitlich im Gerüst, drückt auf eine Fläche des Sechskants. Vorschlag: 90°,
  z 41 (2 mm über der Unterkante), dann bleibt sie unter dem Puckrand (z 41,8) mit Inbus 0,9 erreichbar. Lage in Abstimmung.
- **Teile:** 3 × M2,5×12 Zylinderkopf, 3 × Einschmelzmutter M2,5, 1 × Madenschraube M2×4, alles Messing (kein Stahl).
- **Druck:** Oberseite auf dem Bett (STL liegt schon so), ohne Stützen, größter Überhang 46°.
- **Geprüft** (`pruefung_puck.py`): keine Überschneidung, bis 25° Kippung setzt immer das Gerüst zuerst auf
  (Reserve bei 13,5°: 1,6 mm).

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

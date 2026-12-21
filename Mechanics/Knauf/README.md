# Griffknauf über dem Knopf-Gerüst (Vorschlag)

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

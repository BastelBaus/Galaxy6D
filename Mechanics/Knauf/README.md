# Griffknauf über dem Knopf-Gerüst

## Gewählt: Puck, einteilig, eine Schraube von unten (`puck.py`)

![Montage](puck_montage.png)

Flache Fassung für das Gerüst mit fester Nabe (Platte 8 mm, Stapel-z 39 bis 47). Die 15 mm hohe Fassung für das alte Gerüst steht in Commit 5417821.

- Ø61 × 11 (Stapel-z 41,5 bis 52,5), 18,4 cm³, Oberseite geschlossen, 5,5 mm dick.
- **Passung:** Schürze zentriert auf dem Gerüst Ø50 (0,2 mm Luft, 6 Quetschrippen mit 0,1 mm Übermaß). Nase vorne (270°, 6 mm breit)
  in einer Nut des Gerüsts gegen Verdrehen, auch mit Quetschrippen. Klemmung noch nicht probegedruckt.
- **Schraube:** 1 × M3×8 Zylinderkopf von unten bei 270°/R12 in eine Einschmelzmutter M3 im Puck (höchstens 4 mm lang, Loch Ø4,0 × 4,3,
  darüber 1,2 mm Decke). Die Senkung im Gerüst muss 4,0 mm tief sein: bei 4,5 stößt die Schraube am Lochgrund an.
- **Madenschraube M2×4** in der Nabe (90°, z 36) hält das Gerüst auf dem Stift, die M3 liegt parallel dazu und kann ihn nicht klemmen.
- Alle Schrauben und die Mutter aus Messing (kein Stahl).
- **Druck:** Oberseite auf dem Bett (STL liegt schon so), ohne Stützen, größter Überhang 47°.
- **Geprüft** (`pruefung_puck.py`, gegen Z15_Knopf_Geruest der Röhre): keine Überschneidung außer den Rippen. Ganz gedrückt (6 mm) bleibt der
  Rand 0,5 mm über dem Röhren-Kragen (z 35); beim Kippen setzt das Gerüst bei 9° auf, der Puck käme erst bei 12°.
  Nur ganz gedrückt und zugleich über etwa 6° gekippt berührt der Rand den Kragen bis zu 0,3 mm vor dem Gerüst.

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

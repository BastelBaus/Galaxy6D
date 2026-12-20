# Gedruckte Federn statt Metallfedern (Testmuster)

Nur mechanische Muster zum Ausprobieren, ohne Elektronik. Alles wird von
`federn.py` (build123d) erzeugt; Maße oben im Skript ändern und neu erzeugen:

```
pip install build123d
python federn.py stl/            # alle Teile
python federn.py stl/ F2_Helix_mittel_a1.7   # nur ein Teil
```

![Federn](federn.png)
![Testaufbau](testaufbau.png)

## Teile

| Datei | Was | Federrate (PETG, grob gerechnet) | Druck |
|---|---|---|---|
| F1_Helix_weich_a1.4 | Schraubenfeder, Vierkantdraht 1,4 mm, Ø8 (mittel), 3 Windungen | ≈ 0,35 N/mm | stehend, ohne Stützen |
| F2_Helix_mittel_a1.7 | wie F1, Draht 1,7 mm | ≈ 0,75 N/mm | stehend |
| F3_Helix_hart_a2.0 | wie F1, Draht 2,0 mm | ≈ 1,4 N/mm | stehend |
| F4_Doppelhelix_a1.4 | zwei verschränkte Wendeln (2-gängig), je 1,5 Windungen | ≈ 1,3 N/mm | stehend, druckt am saubersten (steilere Steigung) |
| F5_Schlitzrohr | Rohr Ø10 mit um 90° versetzten Querschlitzen | experimentell, härter | stehend, Schlitze werden gebrückt |
| T1_Grundplatte | Ø66 Platte mit 3 Zapfen Ø4 auf Federkreis R19 | – | flach |
| T2_Dummy_Knopf | Ø50 × 14, Griffkante R4, unten 3 Bohrungen Ø4,25 | – | kopfüber (Griffseite aufs Bett), ohne Stützen |

Zum Vergleich: die bisherige Metallfeder 25×6 liegt je nach Drahtstärke
(0,5–0,6 mm) bei etwa 0,5–1 N/mm. F1–F3 umschließen diesen Bereich.
Die Raten sind Handrechnung (`k ≈ G·a⁴ / (5,6·D³·n)`, G ≈ 750 MPa) und nur
zur Orientierung, PLA ist ca. 1,5× steifer, gedruckt real meist weicher.

Alle Federn: Endscheibe Ø11 unten mit Loch (steckt auf dem Zapfen der
Grundplatte), oben Zapfen Ø4 (steckt in den Knopf). Freie Länge 20 mm.
Passung zu eng/locker: `HOLE_D` in `federn.py` anpassen.

## Druckempfehlung

- PETG (zäher, kriecht weniger als PLA). PLA geht zum schnellen Testen.
- 0,2 mm Schicht, 100 % Infill bzw. 3–4 Perimeter, Federn langsam (≈ 30 mm/s),
  Kühlung an, keine Stützen. Brim hilft bei den schlanken Federn.
- Eine Feder pro Druckplatz mit Abstand, damit der Düsenweg nicht an der Wendel reißt.

## Vorschläge für die echte Mechanik

1. **Federkreis verkleinern.** Gedruckte Federn brauchen ca. Ø10 statt Ø6.
   Auf dem bisherigen Kreis R22,6 würden sie über den PCB-Rand (R25) bis an
   die Gehäuseinnenwand (R26,5) reichen. Vorschlag R19, dafür im PCB-Layout
   drei Freiflächen Ø11 vorsehen.
2. **Doppelhelix (F4) als Favorit:** symmetrisch, kippt beim Einfedern nicht
   seitlich weg, steilere Steigung druckt deutlich besser, gleiche Rate wie F3.
3. **Steckzapfen statt Löten/Kleben:** Federn lassen sich tauschen, um die
   Härte einzustellen.
4. **Wegbegrenzung beibehalten:** Kunststofffedern dürfen nicht überdehnt
   werden. Der Knopf sollte bei ca. 3–4 mm Weg am Gehäuse anschlagen
   (PadTop_Limit), sonst setzen sich die Federn mit der Zeit.
5. **Später einteilig:** Wenn eine Variante passt, kann man die drei Federn
   direkt an eine Ringscheibe anformen, die mit dem PCB verschraubt wird.

## Testaufbau V2: geneigte Federn

Nach der [6-Achsen-Rechnung](../Steifigkeit_6D/README.md) gleichen drei
tangential um 45° geneigte Doppelhelix-Federn die Achsen deutlich besser an
(Faktor 2,1 statt 3,4 bzw. 5,5 bei Version_08).

![Testaufbau V2](testaufbau_v2.png)

| Datei | Was | Druck |
|---|---|---|
| F6_Doppelhelix_a1.2 | Doppelhelix mit 1,2 mm Draht, 3 Stück | stehend, 3 Perimeter à 0,4 |
| T3_Grundplatte_V2_schraeg | Ø82 Platte mit drei 45°-Sitzen | flach, ohne Stützen |
| T4_Dummy_Knopf_V2_schraeg | Ø60 Knopf mit 45°-Aufnahmen | kopfüber, ggf. Stützen nur in den Schrägtaschen |

Alle Federn F1–F5 passen auch in V2, dann ändert sich nur die Härte.

## Testaufbau V3 (nach dem ersten Drucktest)

Ergebnis Drucktest: F1, F4, F6 zu filigran; F2 grenzwertig; F3 (2,0 mm Draht) druckt gut;
F5 zu steif. Schräge Federn fühlten sich besser an als senkrechte, mit F2/F3 aber etwas zu steif.
Knopf Ø60 zu groß, Knopf bleibt Ø50.

V3: Knopf Ø50, Grundplatte Ø60, drei Federn 10° nach innen geneigt,
Federköpfe auf R17. Neue Federn mit 2,0 mm Draht (wie F3), aber weicher durch Wendel Ø10
und 24 mm freie Länge:

| Datei | Was | Weg bei 2 N gegenüber V2+F2 |
|---|---|---|
| F7_Helix_a2.0_D10_n4 | 4 Windungen | ≈ 1,5× weicher |
| F8_Helix_a2.0_D10_n5 | 5 Windungen | ≈ 1,9× weicher |
| T5_Grundplatte_V3 | Ø60 (so klein wie die Sitze erlauben), drei 10°-Sitze auf senkrechten Sockeln | – |
| T6_Knopf_V3_D50 | Ø50 × 14, R4 | – |

![Testaufbau V3](testaufbau_v3.png)

Platte: `platten/Galaxy6D_Testplatte_V3.3mf` (Grundplatte, Knopf, je 3× F7 und F8).

## V4: Doppel-Spiralfeder (ganz anderes Prinzip)

Zwei flache Spiralscheiben (je 3 Arme, 2 × 2 mm) im Abstand von 20 mm, verbunden durch
einen Sechskant-Stiel, auf dem der Knopf Ø50 sitzt. Eine Spirale allein ist in Z und
beim Kippen weich, seitlich aber steif. Zwei Ebenen übereinander machen das Kippen
über den Abstand steif. So gleichen sich alle Achsen an: **Faktor 1,2**, bei 2 N
2,9–3,5 mm Weg in allen Achsen (Rechnung `Steifigkeit_6D/flex.py`).
Spannung im Arm bei 2 N ca. 10 MPa, der Knopf schlägt nach 4 mm am Rahmen an.

![V4](testaufbau_v4.png)

| Datei | Was | Druck |
|---|---|---|
| S1_Rahmen_untere_Spirale_270 | Rahmen Ø59 mit unterer Spirale (270°, weicher) | Spirale aufs Bett |
| S2_obere_Spirale_270 | obere Spiralscheibe 270° | flach |
| S3/S4 …_240 | dasselbe mit 240° (ca. 25 % steifer) | flach |
| S5_Stiel_SW7 | Sechskant SW7, in beide Naben und den Knopf gesteckt | stehend |
| S6_Knopf_D50 | Knopf Ø50 mit Sechskant-Aufnahme | kopfüber |

Platte: `platten/Galaxy6D_Testplatte_V4_Spirale.3mf`. Erzeugt mit `spiralfeder.py`.

## V4b: steckbare Doppel-Spiralfeder (Dezember 2026)

Ergebnis des V4-Tests: deutlich besser als die Schraubenfedern. Roll, Pitch und Yaw passen,
X/Y ist noch etwas schwer. Deshalb gibt es V4b, alles steckbar, damit sich Varianten tauschen lassen:

Fußring S7 (6 mm, Luft für den Stiel in Z) → Spirale → Zwischenring S8/S9 → Spirale → alter Knopf S6.

| Datei | Was |
|---|---|
| S7_Fussring | Ring 6 mm, 3 lange Stifte Ø3 durch die untere Scheibe in den Zwischenring |
| S8_Zwischenring_H20 / S9_Zwischenring_H24 | Abstand der Spiralen 20 bzw. 24 mm, unten Löcher, oben Stifte |
| S10_Spirale_270 / S11_Spirale_300 | Spiralscheibe, oben und unten gleich (je 2×), Arme mit R1,5 in Nabe und Ring ausgerundet, SW7-Loch mit 0,1 mm Spiel |
| S12_Stufenstift_H20 / S13_Stufenstift_H24 | SW7 (2 mm in der unteren Nabe), SW9 als Anschlag für beide Naben, SW7 durch die obere Nabe und 6 mm in den Knopf S6 |

Rechnung (Weg bei 2 N): 300° mit 24 mm Abstand macht X/Y etwa 20 % leichter, Roll/Pitch bleiben wie bei 270°/20.
Außen-Ø 59 mm, passt damit in die Grenze durch den Eisenblock (Ø60 + Wand).
Platte: `platten/Galaxy6D_Testplatte_V4b_steckbar.3mf` (ohne Brim drucken).

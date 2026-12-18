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

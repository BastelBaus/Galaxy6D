# 6-Achsen-Steifigkeit der Knopf-Aufhängung

![Ergebnis](sim6d.png)

`python sim6d.py` rechnet jede Feder als Wendel aus 3D-Balkenelementen
(unten eingespannt, oben starre Endscheibe) und setzt die drei Federn am Knopf
zu einer 6×6-Steifigkeit zusammen. Verglichen wird der Weg bei 2 N Fingerkraft;
Drehungen als Weg am Knopfrand (R 25) bei 2 N am Rand. Die Axialrate stimmt mit
der Handformel überein (F2: 0,74 N/mm).

| Aufhängung | X/Y | Z | Kippen | Drehen Z | Faktor max/min |
|---|---|---|---|---|---|
| Version_08, Metallfeder senkrecht R22,6 (Annahme 0,5 mm Draht, 10 Wdg.) | 9,8 | 1,8 | 4,3 | 8,9 | 5,5 |
| Druckfeder F2 senkrecht R19 | 3,3 | 1,0 | 2,9 | 3,0 | 3,4 |
| **V2: Doppelhelix F6, 45° tangential geneigt, R21** | 1,8 | 1,4 | 3,0 | 1,9 | **2,1** |

Erkenntnisse:
- Senkrechte Federn sind in Z immer deutlich steifer als seitlich. Mit drei
  senkrechten Federn kommt man bestenfalls auf Faktor ≈ 2,1.
- Neigt man die Federn tangential (wie ein Hexapod), wird Z weicher und
  Schieben/Drehen steifer. Das gleicht die Achsen an.
- Kippen bleibt die weichste Achse, weil die Federn nur bis zum Knopfrand
  reichen. Mit Federkopf auf R24 (Knopf Ø60 als Kappe) sinkt der Faktor auf 1,7.
- Nachteil der gleichsinnigen Neigung: Drücken koppelt leicht mit Drehen (≈ 0,35).
  Sechs Federn mit abwechselnder Neigung (Hexapod) heben das fast auf; bei
  Bedarf in `stiff.py` mit `six=True` nachrechenbar. Die Firmware-Kalibrierung
  trennt die Achsen ohnehin per Matrix.

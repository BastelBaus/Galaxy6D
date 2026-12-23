# Galaxy6DFieldModel

6D-Rechnung über das Magnetfeldmodell, gedacht für **V5** (Magnete nur ~15 mm über den Sensoren).
Für die heutige Version (R8, 27 mm Abstand) bleibt `Galaxy6DMotion` (linear + quadratische Korrektur) zuständig.

## Warum
Bei V5 ist das Feld über den Bewegungsweg stark nichtlinear. Simulation (magnetsim, Erdfeld, 2 mG Rauschen, ±8 G, 12-bit):

| Rechnung | Hauptachsen RMS | Zweierkombinationen RMS |
|---|---|---|
| linear + Korrektur (Galaxy6DMotion) | 1,9 – 14 % | bis 28 % |
| **Feldmodell (diese Bibliothek)** | **0,5 – 0,6 %** | **≤ 0,7 %** |
| Feldmodell, Option +3 mm, Ø2×1,5 | 0,3 – 0,5 % | ≤ 0,5 % |

(Prozent vom Vollausschlag; mit 2 Gauss-Newton-Schritten je Messung, warm gestartet, wie im Betrieb bei 100 Hz.)

## Modell
Jeder Magnet ein Dipol am Knopf, Knopfpose q (normiert −1…1) verschiebt und dreht die Magnete um `pivot`.
Gemessen wird `delta = raw − zero` (Ruhelage inkl. Erdfeld); gelöst wird `predict(q) = delta` mit
Gauss-Newton (numerische Jacobi-Matrix, Cholesky 6×6). Alles in `float` (ESP32-S3 hat nur eine float-FPU),
ca. 27 Modellauswertungen je Messung.

## Parameter
Alle Geometriewerte stehen in `FieldModelConfig`. `v5Default(distAdd, magD, magH, magR)` baut sie aus
`Mechanics/Gesamtmodell_V5/gehaeuse_v5.py` auf:
- `distAdd`: Magnete so viel mm höher (z. B. 3 für die Option „+3 mm Bauhöhe“)
- `magD`, `magH`: Magnetmaß (V5: Ø1,5×1; Option: Ø2×1,5)
- `magR`: Radius der Magnete im Knopf (V5: 20; Option: 22)
- `sensRot`: Lage jedes Sensors auf der Platine (Gerät → Sensorachsen), Standard Einheitsmatrix

## Kalibrierung
`fitGains(deltas, 12)` nimmt die 12 Posen der geführten Kalibrierung (+tx, −tx, +ty, … wie
`MotionCalibrator`) und schätzt eine Verstärkung je Kanal (Sensorstreuung, Magnetstärke).
Test mit ±10 % Streuung je Kanal: ohne Anpassung ~3,5 %, danach 0,7 %.

## Einbinden (Firmware/src/Motion.cpp)
```cpp
#include "FieldModel6D.h"
static Galaxy6D::FieldModel6D field;           // setup: field.setConfig(Galaxy6D::v5Default());
// loop: delta wie bisher aus Motion6D::update(raw, out, delta), dann
float q[6]; field.solve(delta, q, 2);          // q statt der linearen Rechnung, danach Totzone/Glättung wie bisher
```

## Test (nativ)
```
cd test
g++ -O2 -I../src test_fieldmodel.cpp ../src/FieldModel6D.cpp -o t
python make_testdata.py 0 1.5 1 20        | ./t 0 1.5 1 20     # V5
python make_testdata.py 3 2 1.5 22        | ./t 3 2 1.5 22     # Option +3 mm
python make_testdata.py 0 1.5 1 20 gain   | ./t 0 1.5 1 20     # mit Sensorstreuung
```
`make_testdata.py` braucht `magnetsim.py` (Projektordner elektronik/magnetsim).

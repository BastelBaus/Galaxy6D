# Galaxy6DMotion – 6D-Berechnung

Rechnet die 9 Magnetkanäle (3× QMC5883L) in 6 Achsen um:
`tx, ty, tz, rx, ry, rz`, jeweils -1..+1, Knopf-Koordinaten wie in
`Galaxy6DHID` (x rechts, y vom Benutzer weg, z hoch, Drehungen rechte Hand).

## Verfahren

1. **Nullpunkt**: Mittelwert über 50 Messungen in Ruhe. Enthält Magnet-Ruhelage,
   Sensor-Offsets und das Erdfeld (das Gerät steht still).
2. **Kalibrierung** (einmalig, im NVS gespeichert): 12 Posen, jede Achse ganz
   in + und in − Richtung auslenken. Daraus pro Achse
   `D = (plus − minus)/2` (lineare Antwort) und `E = (plus + minus)/2`
   (quadratischer Anteil des Magnetfelds).
3. **Laufzeit**: `q = A·(raw − zero)` mit der Pseudoinversen
   `A = (DᵀD)⁻¹Dᵀ`, danach eine Korrekturrunde mit `E·q²`. Das entkoppelt das
   Übersprechen zwischen den Achsen über alle 9 Kanäle.
4. **Aufbereitung**: Glättung (EMA), Totzone, Expo-Kurve, Verstärkung je Achse,
   Begrenzung.
5. **Drift**: In Ruhe wird der Nullpunkt langsam nachgeführt (Temperatur,
   Gerät auf dem Tisch gedreht). Bei Auslenkung nie.

## Bedienung über die serielle Konsole (115200 Baud)

| Taste | Funktion |
|---|---|
| `c` | geführte Kalibrierung starten (`n` = weiter/Pose aufnehmen, `q` = Abbruch) |
| `x` | Nullpunkt neu (Knopf loslassen) |
| `v` | 6D-Werte mit 10 Hz ausgeben (an/aus) |
| `i` | Kalibrierung, Nullpunkt und Parameter anzeigen |
| `R` | Kalibrierung löschen |

Ohne Kalibrierung liefert die Berechnung nur Nullen.

Nach der Kalibrierung zeigt die Konsole die Konditionszahl. Unter ~1000 sind die
Achsen gut trennbar; deutlich darüber heißt, dass zwei Bewegungen fast dasselbe
Signal erzeugen (Magnetanordnung/Abstand prüfen).

## Test

```
g++ -std=c++17 -I src test/test_motion.cpp src/Motion6D.cpp -o test_motion && ./test_motion
```

Der Test simuliert ein Gerät mit starkem Übersprechen, quadratischem Anteil und
Rauschen und prüft Entkopplung, Totzone, Drift-Nachführung und das Ablehnen
unbrauchbarer Kalibrierungen.

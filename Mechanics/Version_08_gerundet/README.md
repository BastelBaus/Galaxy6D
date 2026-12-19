# Version_08 abgerundet

![gerundet](gerundet.png)

Abgerundete Varianten von Mount_Front, Mount_Back und Top aus `Version_08.FCStd`.
Erzeugt mit `abrunden.py` (build123d) durch Schnitt mit einem rotierten Hüllprofil,
weil direkte Kanten-Fillets an den FreeCAD-Körpern scheitern:

| Kante | vorher | jetzt |
|---|---|---|
| Gehäuse Bodenkante außen | scharf | R2 |
| Gehäuse Oberkante außen | Fase 1 mm | R3 |
| Gehäuse Innenkante Öffnung (Spalt zum Knopf) | scharf | R1 |
| Top Bodenkante außen | scharf | R1,1 |
| Top Rand oben | scharf | R0,3 innen + außen |

```
python abrunden.py ../Version_08.FCStd .
```

Hinweis: Die STL von Mount_Front und Top haben ein paar offene Kanten aus der
Original-Geometrie (schon im Original vorhanden). Slicer reparieren das automatisch.
In FreeCAD lassen sich die STEP-Dateien direkt importieren und weiterbearbeiten.

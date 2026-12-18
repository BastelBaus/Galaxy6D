// 6D-Berechnung in der Firmware: Nullpunkt, Kalibrierung (NVS), Ausgabe.
// Rechenkern: lib/Galaxy6DMotion (plattformunabhängig, nativ getestet).
#ifndef __MOTION_H__
#define __MOTION_H__

#include "SpaceMouseReport.h"  // Galaxy6D::Axes6D

// Nach setup_sensors(): Kalibrierung aus dem NVS laden, Nullpunkt suchen.
void setup_Motion(void);

// Einmal pro Messzyklus nach readAllSensors(). Liefert die 6 Achsen
// (-1..+1, x rechts, y vom Benutzer weg, z hoch, Drehungen rechte Hand).
// Während Kalibrierung/Nullpunktsuche und ohne Kalibrierung: alles 0.
Galaxy6D::Axes6D loop_Motion(void);

// Serielle Befehle; true wenn das Zeichen verarbeitet wurde.
//   x  Nullpunkt neu (Knopf loslassen)
//   c  geführte Kalibrierung starten, n = Pose aufnehmen, q = abbrechen
//   v  6D-Werte fortlaufend ausgeben (an/aus)
//   i  Kalibrierung und Parameter anzeigen
//   R  Kalibrierung löschen
bool motionCommand(char c);

bool motionCalibrated(void);

#endif

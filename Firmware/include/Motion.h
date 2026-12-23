// 6D-Berechnung in der Firmware: Nullpunkt, Kalibrierung (NVS), Ausgabe.
// Rechenkern: lib/Galaxy6DMotion (plattformunabhängig, nativ getestet).
#ifndef __MOTION_H__
#define __MOTION_H__

#include "SpaceMouseReport.h"  // Galaxy6D::Axes6D

// Nach setup_sensors(): Kalibrierung aus dem NVS laden, Nullpunkt suchen.
void setup_Motion(void);

// Einmal pro Messzyklus nach readAllSensors(). Liefert die 6 Achsen
// (-1..+1, x rechts, y vom Benutzer weg, z hoch, Drehungen rechte Hand).
// Während Kalibrierung/Nullpunktsuche und ohne Kalibrierung (linear): alles 0.
// Das Feldmodell (V5) rechnet auch ohne Kalibrierung, dann mit Gains 1.
Galaxy6D::Axes6D loop_Motion(void);

// Serielle Befehle; true wenn das Zeichen verarbeitet wurde.
//   x  Nullpunkt neu (Knopf loslassen)
//   c  geführte Kalibrierung starten, n = Pose aufnehmen, q = abbrechen
//   v  6D-Werte fortlaufend ausgeben (an/aus)
//   m  Rechnung umschalten: linear (heute) <-> Feldmodell (V5), wird gespeichert
//   i  Kalibrierung, Parameter und Laufzeit anzeigen
//   R  Kalibrierung löschen
bool motionCommand(char c);

bool motionCalibrated(void);

#endif

// HID-Ausgabe an den PC (USB + BLE), SpaceMouse-kompatibel.
// Schnittstelle für die 6D-Berechnung: send6D() einmal pro Messzyklus.
// Details: lib/Galaxy6DHID/README.md
#ifndef __HID_H__
#define __HID_H__

#include <stdint.h>
#include "SpaceMouseReport.h"   // Galaxy6D::Axes6D (tx,ty,tz,rx,ry,rz in -1..+1)

class BLEServer;

// Nach setup_BLE() aufrufen; nutzt denselben GATT-Server.
void setup_HID(BLEServer* server);

// Achswerte normiert -1..+1, Knopf-Koordinaten: x rechts, y vom Benutzer weg,
// z nach oben, Drehungen rechte-Hand-Regel. buttons: Bit 0 = Taste 1.
void send6D(const Galaxy6D::Axes6D& axes, uint32_t buttons = 0);

bool hidConnected(void);

#endif

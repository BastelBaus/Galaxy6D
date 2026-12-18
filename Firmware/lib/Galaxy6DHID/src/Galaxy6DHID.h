// Galaxy6DHID - HID-Ausgabe der 6D-Werte an den PC (USB und/oder BLE).
//
// Schnittstelle zur 6D-Berechnung: genau EIN Aufruf pro Messzyklus
//
//     Galaxy6D::Axes6D a{tx, ty, tz, rx, ry, rz};   // normiert -1.0 .. +1.0
//     hid.send(a, buttons);
//
// Die Berechnung liefert bereits gefilterte, kalibrierte und um die
// Totzone bereinigte Werte im rechtshändigen Knopf-Koordinatensystem
//   x = rechts, y = vom Benutzer weg, z = nach oben,
//   rx/ry/rz = Drehung um x/y/z (rechte-Hand-Regel).
// Werte ausserhalb von -1..+1 werden begrenzt.
//
// Das Gerät meldet sich als 3Dconnexion-kompatible SpaceMouse (Multi-Axis
// Controller, Report 1 = Translation, 2 = Rotation, 3 = Tasten). Damit
// funktionieren 3DxWare (Windows/macOS), spacenavd (Linux) und Programme,
// die SpaceMice direkt per HID lesen (FreeCAD, Blender, Fusion, ...).
#pragma once

#include <stdint.h>
#include "SpaceMouseReport.h"

namespace Galaxy6D {

class HidTransport {
 public:
  virtual ~HidTransport() {}
  virtual bool begin() = 0;
  virtual bool connected() const = 0;
  // Sendet einen Report (ohne Report-ID-Byte im Puffer).
  virtual bool sendReport(uint8_t reportId, const uint8_t* data, uint8_t len) = 0;
};

struct HidConfig {
  AxisMapping mapping;            // Vorzeichen/Skalierung pro Achse
  uint16_t minIntervalMs = 8;     // max. ~125 Reports/s je Achsgruppe
  uint16_t keepAliveMs = 0;       // >0: unveränderte Werte periodisch wiederholen
};

// Verteilt die Werte auf bis zu zwei Transporte (z.B. USB und BLE).
class SpaceMouseHID {
 public:
  explicit SpaceMouseHID(HidTransport* primary, HidTransport* secondary = nullptr,
                         const HidConfig& cfg = HidConfig());

  bool begin();
  bool connected() const;

  // Haupt-Schnittstelle zur 6D-Berechnung. nowMs = millis().
  // Gibt true zurück, wenn mindestens ein Report gesendet wurde.
  bool send(const Axes6D& axes, uint32_t buttons, uint32_t nowMs);

  HidConfig& config() { return cfg_; }

 private:
  bool sendAll(uint8_t id, const uint8_t* data, uint8_t len);

  HidTransport* t_[2];
  HidConfig cfg_;
  ReportState state_;
  uint32_t lastSendMs_ = 0;
  uint8_t pending_ = 0;
  bool first_ = true;
};

}  // namespace Galaxy6D

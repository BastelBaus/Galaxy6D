// Plattformunabhängiger Teil: HID-Report-Deskriptor und Report-Aufbau.
// Ohne Arduino-Abhängigkeiten, damit nativ testbar (pio test -e native).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace Galaxy6D {

// Eingang von der 6D-Berechnung, normiert auf -1.0 .. +1.0.
struct Axes6D {
  float tx = 0, ty = 0, tz = 0;  // Translation
  float rx = 0, ry = 0, rz = 0;  // Rotation
};

// Logischer Wertebereich je Achse, wie bei 3Dconnexion-Geräten.
static const int16_t kAxisMax = 350;

// Standard-IDs: 3Dconnexion SpaceMouse Pro Wireless (USB-Kabelbetrieb).
// 3DxWare und spacenavd erkennen das Gerät nur an VID/PID.
#ifndef GALAXY6D_HID_VID
#define GALAXY6D_HID_VID 0x256F
#endif
#ifndef GALAXY6D_HID_PID
#define GALAXY6D_HID_PID 0xC631
#endif

enum : uint8_t {
  kReportTranslation = 1,
  kReportRotation = 2,
  kReportButtons = 3,
};

// Umrechnung Knopf-Koordinaten -> 3Dconnexion-Koordinaten
// (3Dconnexion: x rechts, y zum Benutzer hin, z nach unten).
// Pro Achse ein Faktor; negativ = invertiert. Index: tx,ty,tz,rx,ry,rz.
struct AxisMapping {
  float gain[6] = {1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f};
};

extern const uint8_t kSpaceMouseReportDescriptor[];
extern const size_t kSpaceMouseReportDescriptorSize;

// Payload-Puffer (ohne Report-ID): Translation/Rotation 6 Byte, Tasten 4 Byte.
struct ReportState {
  uint8_t trans[6] = {0};
  uint8_t rot[6] = {0};
  uint8_t buttons[4] = {0};
};

int16_t scaleAxis(float v, float gain);

// Füllt die Puffer; Rückgabe-Bitmaske: 1 = Translation geändert,
// 2 = Rotation geändert, 4 = Tasten geändert.
uint8_t buildReports(const Axes6D& a, uint32_t buttons, const AxisMapping& m,
                     ReportState& state);

}  // namespace Galaxy6D

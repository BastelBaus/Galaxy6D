#include "SpaceMouseReport.h"

#include <string.h>

namespace Galaxy6D {

// Aufbau wie SpaceNavigator / SpaceMouse Pro: getrennte Reports für
// Translation (1), Rotation (2) und Tasten (3), Achsen int16 -350..350.
const uint8_t kSpaceMouseReportDescriptor[] = {
    0x05, 0x01,              // Usage Page (Generic Desktop)
    0x09, 0x08,              // Usage (Multi-axis Controller)
    0xA1, 0x01,              // Collection (Application)
    // --- Translation ---
    0xA1, 0x00,              //   Collection (Physical)
    0x85, 0x01,              //     Report ID (1)
    0x16, 0xA2, 0xFE,        //     Logical Minimum (-350)
    0x26, 0x5E, 0x01,        //     Logical Maximum (350)
    0x36, 0x88, 0xFA,        //     Physical Minimum (-1400)
    0x46, 0x78, 0x05,        //     Physical Maximum (1400)
    0x09, 0x30,              //     Usage (X)
    0x09, 0x31,              //     Usage (Y)
    0x09, 0x32,              //     Usage (Z)
    0x75, 0x10,              //     Report Size (16)
    0x95, 0x03,              //     Report Count (3)
    0x81, 0x02,              //     Input (Data, Var, Abs)
    0xC0,                    //   End Collection
    // --- Rotation ---
    0xA1, 0x00,              //   Collection (Physical)
    0x85, 0x02,              //     Report ID (2)
    0x16, 0xA2, 0xFE,        //     Logical Minimum (-350)
    0x26, 0x5E, 0x01,        //     Logical Maximum (350)
    0x36, 0x88, 0xFA,        //     Physical Minimum (-1400)
    0x46, 0x78, 0x05,        //     Physical Maximum (1400)
    0x09, 0x33,              //     Usage (Rx)
    0x09, 0x34,              //     Usage (Ry)
    0x09, 0x35,              //     Usage (Rz)
    0x75, 0x10,              //     Report Size (16)
    0x95, 0x03,              //     Report Count (3)
    0x81, 0x02,              //     Input (Data, Var, Abs)
    0xC0,                    //   End Collection
    // --- Tasten ---
    0xA1, 0x02,              //   Collection (Logical)
    0x85, 0x03,              //     Report ID (3)
    0x05, 0x09,              //     Usage Page (Button)
    0x19, 0x01,              //     Usage Minimum (1)
    0x29, 0x20,              //     Usage Maximum (32)
    0x15, 0x00,              //     Logical Minimum (0)
    0x25, 0x01,              //     Logical Maximum (1)
    0x75, 0x01,              //     Report Size (1)
    0x95, 0x20,              //     Report Count (32)
    0x81, 0x02,              //     Input (Data, Var, Abs)
    0xC0,                    //   End Collection
    0xC0,                    // End Collection
};
const size_t kSpaceMouseReportDescriptorSize = sizeof(kSpaceMouseReportDescriptor);

int16_t scaleAxis(float v, float gain) {
  float s = v * gain;
  if (!(s == s)) s = 0;  // NaN
  if (s > 1.0f) s = 1.0f;
  if (s < -1.0f) s = -1.0f;
  float r = s * kAxisMax;
  return (int16_t)(r >= 0 ? r + 0.5f : r - 0.5f);
}

static void put16(uint8_t* p, int16_t v) {
  p[0] = (uint8_t)(v & 0xFF);
  p[1] = (uint8_t)((uint16_t)v >> 8);
}

uint8_t buildReports(const Axes6D& a, uint32_t buttons, const AxisMapping& m,
                     ReportState& st) {
  uint8_t t[6], r[6], b[4];
  put16(t + 0, scaleAxis(a.tx, m.gain[0]));
  put16(t + 2, scaleAxis(a.ty, m.gain[1]));
  put16(t + 4, scaleAxis(a.tz, m.gain[2]));
  put16(r + 0, scaleAxis(a.rx, m.gain[3]));
  put16(r + 2, scaleAxis(a.ry, m.gain[4]));
  put16(r + 4, scaleAxis(a.rz, m.gain[5]));
  for (int i = 0; i < 4; i++) b[i] = (uint8_t)(buttons >> (8 * i));

  uint8_t changed = 0;
  if (memcmp(t, st.trans, 6)) { memcpy(st.trans, t, 6); changed |= 1; }
  if (memcmp(r, st.rot, 6)) { memcpy(st.rot, r, 6); changed |= 2; }
  if (memcmp(b, st.buttons, 4)) { memcpy(st.buttons, b, 4); changed |= 4; }
  return changed;
}

}  // namespace Galaxy6D

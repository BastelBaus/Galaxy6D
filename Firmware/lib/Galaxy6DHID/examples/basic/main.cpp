// Minimalbeispiel: USB- und BLE-HID gleichzeitig. Die Achswerte kommen
// später aus der 6D-Berechnung; hier ein Testsignal (langsame Drehung um z).
#include <Arduino.h>

#include "BleSpaceMouse.h"
#include "Galaxy6DHID.h"
#include "UsbSpaceMouse.h"

#if GALAXY6D_HAS_USB_HID
static Galaxy6D::UsbSpaceMouse usbHid;
#endif
#if GALAXY6D_HAS_BLE_HID
static Galaxy6D::BleSpaceMouse bleHid;
#endif

static Galaxy6D::SpaceMouseHID mouse(
#if GALAXY6D_HAS_USB_HID
    &usbHid,
#else
    nullptr,
#endif
#if GALAXY6D_HAS_BLE_HID
    &bleHid
#else
    nullptr
#endif
);

void setup() {
  Serial.begin(115200);
  mouse.begin();
}

void loop() {
  Galaxy6D::Axes6D a;  // <- hier die Werte der 6D-Berechnung eintragen
  a.rz = 0.3f * sinf(millis() / 1000.0f);
  uint32_t buttons = 0;
  mouse.send(a, buttons, millis());
  delay(2);
}

// USB-HID-Transport über den nativen USB-OTG-Port des ESP32-S3 (TinyUSB).
// Voraussetzung im platformio.ini:
//   build_flags = -DARDUINO_USB_MODE=0 -DARDUINO_USB_CDC_ON_BOOT=1
// (Serial läuft dann über TinyUSB-CDC parallel zum HID.)
#pragma once

#include "Galaxy6DHID.h"

#if defined(ARDUINO_ARCH_ESP32)
#include <sdkconfig.h>
#endif

#if defined(ARDUINO_ARCH_ESP32) && defined(CONFIG_TINYUSB_HID_ENABLED) && \
    defined(ARDUINO_USB_MODE) && (ARDUINO_USB_MODE == 0)
#define GALAXY6D_HAS_USB_HID 1
#include "USB.h"
#include "USBHID.h"

namespace Galaxy6D {

class UsbSpaceMouse : public USBHIDDevice, public HidTransport {
 public:
  UsbSpaceMouse(const char* product = "Galaxy6D", const char* manufacturer = "BastelBaus");
  bool begin() override;
  bool connected() const override;
  bool sendReport(uint8_t reportId, const uint8_t* data, uint8_t len) override;
  uint16_t _onGetDescriptor(uint8_t* buffer) override;

 private:
  USBHID hid_;
  const char* product_;
  const char* manufacturer_;
};

}  // namespace Galaxy6D

#else
#define GALAXY6D_HAS_USB_HID 0
#endif

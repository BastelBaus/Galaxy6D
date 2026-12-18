#include "HID.h"

#include <Arduino.h>

#include "BleSpaceMouse.h"
#include "Galaxy6DHID.h"
#include "UsbSpaceMouse.h"
#include "defines.h"

#if GALAXY6D_HAS_USB_HID
static Galaxy6D::UsbSpaceMouse usbHid(BLE_DEVICE_NAME, "BastelBaus");
#endif
static Galaxy6D::BleSpaceMouse* bleHid = nullptr;
static Galaxy6D::SpaceMouseHID* mouse = nullptr;

void setup_HID(BLEServer* server) {
  Galaxy6D::BleOptions opt;
  opt.deviceName = BLE_DEVICE_NAME;
  opt.manageAdvertising = false;  // BLE.cpp startet Advertising nach Trennung neu
  bleHid = new Galaxy6D::BleSpaceMouse(opt, server);

#if GALAXY6D_HAS_USB_HID
  mouse = new Galaxy6D::SpaceMouseHID(&usbHid, bleHid);
#else
  mouse = new Galaxy6D::SpaceMouseHID(bleHid);
#endif
  mouse->begin();
}

void send6D(const Galaxy6D::Axes6D& axes, uint32_t buttons) {
  if (mouse) mouse->send(axes, buttons, millis());
}

bool hidConnected(void) { return mouse && mouse->connected(); }

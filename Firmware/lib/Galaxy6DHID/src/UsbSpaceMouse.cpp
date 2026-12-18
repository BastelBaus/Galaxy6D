#include "UsbSpaceMouse.h"

#if GALAXY6D_HAS_USB_HID
#include <string.h>

namespace Galaxy6D {

UsbSpaceMouse::UsbSpaceMouse(const char* product, const char* manufacturer)
    : product_(product), manufacturer_(manufacturer) {
  static bool added = false;
  if (!added) {
    added = true;
    hid_.addDevice(this, kSpaceMouseReportDescriptorSize);
  }
}

bool UsbSpaceMouse::begin() {
  USB.VID(GALAXY6D_HID_VID);
  USB.PID(GALAXY6D_HID_PID);
  USB.productName(product_);
  USB.manufacturerName(manufacturer_);
  hid_.begin();
  return USB.begin();
}

bool UsbSpaceMouse::connected() const {
  return const_cast<USBHID&>(hid_).ready();
}

bool UsbSpaceMouse::sendReport(uint8_t reportId, const uint8_t* data, uint8_t len) {
  return hid_.SendReport(reportId, data, len);
}

uint16_t UsbSpaceMouse::_onGetDescriptor(uint8_t* buffer) {
  memcpy(buffer, kSpaceMouseReportDescriptor, kSpaceMouseReportDescriptorSize);
  return kSpaceMouseReportDescriptorSize;
}

}  // namespace Galaxy6D
#endif

#include "BleSpaceMouse.h"

#if GALAXY6D_HAS_BLE_HID
#if !GALAXY6D_BLE_NEW_API
#include <BLESecurity.h>
#endif

namespace Galaxy6D {

static const uint16_t kAppearanceJoystick = 0x03C4;

BleSpaceMouse::BleSpaceMouse(const BleOptions& opt) : opt_(opt) {}

#if GALAXY6D_BLE_NEW_API
// ---------------------------------------------------------------- Core 4.x

bool BleSpaceMouse::begin() {
  if (!BLE.isInitialized() && !BLE.begin(opt_.deviceName)) return false;

  BLESecurity sec = BLE.getSecurity();
  sec.setIOCapability(BLEIOCapability::NoInputNoOutput);
  sec.setAuthenticationMode(true, false, true);  // Bonding, kein MITM, SC

  server_ = BLE.createServer();
  if (opt_.manageAdvertising) {
    server_.onDisconnect([](BLEServer, const BLEConnInfo&, uint8_t) { BLE.startAdvertising(); });
  }

  hid_ = new BLEHIDDevice(server_);
  hid_->manufacturer("BastelBaus");
  hid_->pnp(0x02, GALAXY6D_HID_VID, GALAXY6D_HID_PID, 0x0100);
  hid_->hidInfo(0x00, 0x01);
  hid_->reportMap(kSpaceMouseReportDescriptor, kSpaceMouseReportDescriptorSize);
  in_[0] = hid_->inputReport(kReportTranslation);
  in_[1] = hid_->inputReport(kReportRotation);
  in_[2] = hid_->inputReport(kReportButtons);

  if (opt_.startServer) {
    if (!server_.start()) return false;
    BLEAdvertising adv = BLE.getAdvertising();
    adv.setAppearance(kAppearanceJoystick);
    adv.setScanResponse(true);
    adv.start();
  }
  return true;
}

bool BleSpaceMouse::connected() const { return server_ && server_.getConnectedCount() > 0; }

bool BleSpaceMouse::sendReport(uint8_t reportId, const uint8_t* data, uint8_t len) {
  if (reportId < 1 || reportId > 3) return false;
  BLECharacteristic& c = in_[reportId - 1];
  c.setValue(data, len);
  return static_cast<bool>(c.notify());
}

#else
// ---------------------------------------------------------- Core 2.x / 3.x

namespace {
class RestartAdvertising : public BLEServerCallbacks {
  void onConnect(BLEServer*) override {}
  void onDisconnect(BLEServer* s) override { s->getAdvertising()->start(); }
};
}  // namespace

bool BleSpaceMouse::begin() {
  if (!BLEDevice::getInitialized()) BLEDevice::init(opt_.deviceName);
  if (!server_) server_ = BLEDevice::createServer();
  if (opt_.manageAdvertising) server_->setCallbacks(new RestartAdvertising());

  hid_ = new BLEHIDDevice(server_);
  in_[0] = hid_->inputReport(kReportTranslation);
  in_[1] = hid_->inputReport(kReportRotation);
  in_[2] = hid_->inputReport(kReportButtons);
  hid_->manufacturer()->setValue("BastelBaus");
  hid_->pnp(0x02, GALAXY6D_HID_VID, GALAXY6D_HID_PID, 0x0100);
  hid_->hidInfo(0x00, 0x01);
  hid_->reportMap((uint8_t*)kSpaceMouseReportDescriptor, kSpaceMouseReportDescriptorSize);
  hid_->startServices();

  BLESecurity* sec = new BLESecurity();
  sec->setAuthenticationMode(ESP_LE_AUTH_BOND);

  if (opt_.startServer) {
    BLEAdvertising* adv = server_->getAdvertising();
    adv->setAppearance(kAppearanceJoystick);
    adv->addServiceUUID(hid_->hidService()->getUUID());
    adv->start();
  }
  return true;
}

bool BleSpaceMouse::connected() const { return server_ && server_->getConnectedCount() > 0; }

bool BleSpaceMouse::sendReport(uint8_t reportId, const uint8_t* data, uint8_t len) {
  if (reportId < 1 || reportId > 3 || !in_[reportId - 1]) return false;
  in_[reportId - 1]->setValue(const_cast<uint8_t*>(data), len);
  in_[reportId - 1]->notify();
  return true;
}
#endif

}  // namespace Galaxy6D
#endif

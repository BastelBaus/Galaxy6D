// BLE-HID-Transport (HID over GATT).
// Unterstützt die BLE-API von Arduino-ESP32 4.x (BLE.h) und die klassische
// API von 2.x/3.x (BLEDevice.h). Ein vorhandener GATT-Server (z.B. der
// bisherige Rohdaten-Service) wird mitbenutzt.
#pragma once

#include "Galaxy6DHID.h"

#if defined(ARDUINO_ARCH_ESP32)
#include <esp_arduino_version.h>
#include <sdkconfig.h>
#endif

#if defined(ARDUINO_ARCH_ESP32) && defined(CONFIG_BT_ENABLED)
#define GALAXY6D_HAS_BLE_HID 1

#if ESP_ARDUINO_VERSION_MAJOR >= 4
#include <BLE.h>
#define GALAXY6D_BLE_NEW_API 1
#else
#include <BLEDevice.h>
#include <BLEHIDDevice.h>
#include <BLEServer.h>
#define GALAXY6D_BLE_NEW_API 0
#endif

namespace Galaxy6D {

struct BleOptions {
  const char* deviceName = "Galaxy6D";
  // true: nach Trennung Advertising neu starten (onDisconnect-Handler).
  // false, wenn die übrige Firmware das selbst erledigt.
  bool manageAdvertising = true;
  // true: GATT-Server und Advertising in begin() starten. false, wenn die
  // übrige Firmware danach noch eigene Services anlegt und selbst startet.
  bool startServer = true;
};

class BleSpaceMouse : public HidTransport {
 public:
  explicit BleSpaceMouse(const BleOptions& opt = BleOptions());
#if !GALAXY6D_BLE_NEW_API
  // Klassische API: vorhandenen Server mitbenutzen (nullptr = eigener).
  BleSpaceMouse(const BleOptions& opt, BLEServer* server) : opt_(opt), server_(server) {}
#endif
  bool begin() override;
  bool connected() const override;
  bool sendReport(uint8_t reportId, const uint8_t* data, uint8_t len) override;

 private:
  BleOptions opt_;
#if GALAXY6D_BLE_NEW_API
  BLEServer server_;
  BLEHIDDevice* hid_ = nullptr;
  BLECharacteristic in_[3];
#else
  BLEServer* server_ = nullptr;
  BLEHIDDevice* hid_ = nullptr;
  BLECharacteristic* in_[3] = {nullptr, nullptr, nullptr};
#endif
};

}  // namespace Galaxy6D

#else
#define GALAXY6D_HAS_BLE_HID 0
#endif

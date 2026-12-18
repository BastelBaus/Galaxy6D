# Galaxy6DHID

HID-Ausgabe der Galaxy6D-Achswerte an den PC, per **USB** (nativer USB-Port
des XIAO ESP32-S3, TinyUSB) und/oder **BLE** (HID over GATT).

## Schnittstelle zur 6D-Berechnung

```cpp
#include "Galaxy6DHID.h"
#include "UsbSpaceMouse.h"
#include "BleSpaceMouse.h"

Galaxy6D::UsbSpaceMouse usb;
Galaxy6D::BleSpaceMouse ble;            // BleOptions: Name, Advertising, Serverstart
Galaxy6D::SpaceMouseHID mouse(&usb, &ble);

void setup() { mouse.begin(); }

void loop() {
  Galaxy6D::Axes6D a;                    // tx, ty, tz, rx, ry, rz in -1.0 .. +1.0
  // ... a = Ergebnis der 6D-Berechnung ...
  mouse.send(a, buttons, millis());      // buttons: Bitmaske, Bit 0 = Taste 1
}
```

* Eingangswerte: gefiltert, kalibriert, Totzone schon abgezogen, normiert auf
  -1..+1 (Vollausschlag). Größere Werte werden begrenzt.
* Koordinaten des Knopfs: x rechts, y vom Benutzer weg, z nach oben,
  Drehungen nach der rechten-Hand-Regel. Die Umrechnung auf die
  3Dconnexion-Konvention (y zum Benutzer, z nach unten) macht
  `HidConfig::mapping`; dort lassen sich Achsen auch invertieren/skalieren.
* `send()` sendet nur Änderungen, Achsen höchstens alle `minIntervalMs`
  (Standard 8 ms), Tasten sofort. Zurückgehaltene Änderungen gehen nicht
  verloren.

## Kompatibilität

Das Gerät meldet sich als Multi-Axis-Controller mit dem Report-Aufbau der
3Dconnexion SpaceMouse (Report 1 Translation, 2 Rotation, 3 Tasten,
je Achse int16 ±350) und standardmäßig mit **VID 0x256F / PID 0xC631**
(SpaceMouse Pro Wireless, Kabelbetrieb), weil 3DxWare und spacenavd das
Gerät nur über diese IDs erkennen. Überschreibbar per
`-DGALAXY6D_HID_VID=… -DGALAXY6D_HID_PID=…`. Produkt-/Herstellername sind
„Galaxy6D“/„BastelBaus“.

| Weg | Windows/macOS 3DxWare | Linux spacenavd | Direkt-HID (z.B. FreeCAD, Blender) |
|-----|----------------------|-----------------|------------------------------------|
| USB | ja (erwartet)        | ja (erwartet)   | ja                                 |
| BLE | eher nein¹           | möglich²        | möglich                            |

¹ 3DxWare unterstützt Funk-SpaceMice nur über den eigenen Empfänger.
² spacenavd erkennt per VID/PID; BLE-HID erscheint unter Linux als hidraw/evdev.
Alles noch nicht am echten Gerät geprüft.

## Build-Voraussetzungen (platformio.ini der Firmware)

```ini
lib_ldf_mode = deep            ; damit BLE/USB-Bibliotheken gefunden werden
build_unflags = -DARDUINO_USB_MODE=1
build_flags = -DARDUINO_USB_MODE=0 -DARDUINO_USB_CDC_ON_BOOT=1
```

`ARDUINO_USB_MODE=0` schaltet von Hardware-CDC auf TinyUSB um; `Serial` läuft
dann als TinyUSB-CDC parallel zum HID. Ohne diese Flags wird nur BLE gebaut.
Hinweis: Nach dem Umschalten muss der Upload ggf. einmal per BOOT-Taste
erfolgen.

BLE: Beide APIs werden gebaut, die klassische (`BLEDevice.h`, Core 2.0.14
wie die Firmware) und die neue von Arduino-ESP32 4.x (`BLE.h`). Läuft der bisherige Rohdaten-Service auf demselben GATT-Server,
`BleOptions::startServer = false` setzen und den Server nach dem Anlegen aller
Services selbst starten.

## Test

```
cd firmware/lib/Galaxy6DHID
pio test -e native          # Unit-Tests
pio run  -e xiao_esp32s3    # Beispiel bauen (Core 2.0.14)
pio run  -e xiao_esp32s3_core4
```

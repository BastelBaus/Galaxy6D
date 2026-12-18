
#ifndef __BLE_H__
#define __BLE_H__

void setup_BLE(void);
void loop_BLE(void);

extern bool deviceConnected;

class BLEServer;
extern BLEServer* pServer;   // wird von setup_HID() mitbenutzt


#endif

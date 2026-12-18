#include "BLE.h"
#include "defines.h"

#include <Arduino.h>
#include "Sensors.h"

//Server Code
#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEServer.h>
#include <BLE2902.h>


#define SERVICE_UUID        "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
//#define CHARACTERISTIC_UUID "beb5483e-36e1-4688-b7f5-ea07361b26a8"
#define ALIVE_UUID "beb5483e-36e1-4688-b7f5-ea07361b26a8"

#define SENSORDATA_UUID "0627c3d7-fd46-45d6-b716-7755afeae35d"

#define LED_UUID "63ebea22-0290-4e10-8421-b918b78da8e3"



void printBLEaddress(esp_bd_addr_t mac_arr) {
  for(int i = 0; i < ESP_BD_ADDR_LEN-1; i++){
    Serial.print(mac_arr[i], HEX); Serial.print(":");
  }
  Serial.println(mac_arr[ESP_BD_ADDR_LEN-1], HEX);
}

bool deviceConnected = false;


//Setup callbacks onConnect and onDisconnect
class MyServerCallbacks: public BLEServerCallbacks {
  //void onConnect(BLEServer* pServer) {
  void onConnect(BLEServer* pServer, esp_ble_gatts_cb_param_t *param) {
    // updateConnParams(esp_bd_addr_t remote_bda, uint16_t minInterval, uint16_t maxInterval, uint16_t latency, uint16_t timeout);
    Serial.print("Min con: ");
    
    // ESP_BLE_CONN_INT_MIN = 6
    // 6*1.25 = 7.5ms

    pServer->updateConnParams( param->connect.remote_bda, ESP_BLE_CONN_INT_MIN, ESP_BLE_CONN_INT_MIN, 0x0, 2000 );
    deviceConnected = true;
    Serial.print("...Connected - my addr: ");
    printBLEaddress(param->connect.remote_bda);
  };
  void onDisconnect(BLEServer* pServer) {
    deviceConnected = false;
    Serial.println("...disconnected");
    BLEDevice::startAdvertising();
  };
};



BLECharacteristic* aliveCharacteristic;

BLECharacteristic* sensor_char;

BLECharacteristic* led;

BLEServer *pServer ;
BLEService *pService;

 
#include <BLE2902.h>


void setup_BLE() {
  Serial.println("Starting ... ");

  BLEDevice::init(BLE_DEVICE_NAME); 

  pServer  = BLEDevice::createServer();
  pServer->setCallbacks(new MyServerCallbacks());


  //pService = pServer->createService( BLEUUID(SERVICE_UUID),25); // number of Handles!
  pService = pServer->createService( BLEUUID(SERVICE_UUID) ); 

  aliveCharacteristic = pService->createCharacteristic( BLEUUID(ALIVE_UUID), BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_NOTIFY);
  sensor_char         = pService->createCharacteristic( BLEUUID(SENSORDATA_UUID), BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_NOTIFY);

  // create two descriptors with the same UUID                                     
  //BLEDescriptor *pDescriptor1 = new BLEDescriptor((uint16_t)0x2904); // Characteristic Presentation Format
  //sensor_char->addDescriptor(pDescriptor1);
  sensor_char->addDescriptor(new BLE2902());
  aliveCharacteristic->addDescriptor(new BLE2902());
  
  //ratez = pService ->createCharacteristic(RATEZ_UUID, BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);

  //accx = pService ->createCharacteristic(ACCX_UUID, BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  //accy = pService ->createCharacteristic(ACCY_UUID, BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  //accz = pService ->createCharacteristic(ACCZ_UUID, BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  
  //led = pService ->createCharacteristic(LED_UUID, BLECharacteristic::PROPERTY_WRITE |  BLECharacteristic::PROPERTY_READ);
  
  
  
  //BLEDevice::setEncryptionLevel(ESP_BLE_SEC_NONE);  
  //BLEDevice::setEncryptionLevel(ESP_BLE_SEC_ENCRYPT);
  //BLESecurity *pSecurity = new BLESecurity();
  //pSecurity->setStaticPIN(1234);

  // https://forum.arduino.cc/t/achieving-del-and-connection-interval-of-your-choice/1111005 
  //esp_err_t err = esp_ble_gap_set_pkt_data_len(remote_bda, 30);
  //pServer->updateConnParams(remote_bda, 100, 100, 0, 1000);

  //static uint8_t remote_bda[6] = {0xc0, 0x49, 0xEF, 0xCD, 0xCB, 0x22};

  pService->start();
  //pServer->updateConnParams(remote_bda, 100, 100, 0, 1000);

  BLEAdvertising *pAdvertising = BLEDevice::getAdvertising();
  pAdvertising->addServiceUUID(pService->getUUID());
  pAdvertising->setScanResponse(true);
  pAdvertising->setMinPreferred(0x06);  // functions that help with iPhone connections issue
  //pAdvertising->setMinPreferred(0x12);
  BLEDevice::startAdvertising();
  
  

  //int val = 25; aliveCharacteristic->setValue(val);
  //aliveCharacteristic->notify();


  Serial.println("... done ");
}


uint32_t counter = 0;
long long counter_time = 0;
#define BLE_ALIVE_COUNTER_MS 1000

long long sensor_time = 0;
#define BLE_SENSOR_COUNTER_MS 20


// Arduino; https://arduino.stackexchange.com/questions/76979/write-a-struct-using-arduinoble-library
// Python: https://stackoverflow.com/questions/71260043/asyncio-arduino-ble-and-not-reading-characteristic-updates


void writeSensorData(void){
  // writeValue((uint8_t *)&myStruct, sizeof(myStruct));

}

typedef struct __attribute__ ((__packed__)) {
    uint64_t tm;
    int16_t wx,wy,wz;
    int16_t ax,ay,az;
    int16_t m[3*3];
} sensordata_t;

void loop_BLE() {

  if ( (millis()-sensor_time) > BLE_SENSOR_COUNTER_MS) {
    sensordata_t sensordata;
    int16_t x,y,z;
    uint64_t last;
    
    last = sensor_time;
    sensor_time = millis();

    Serial.println(sensor_time-last);

    sensordata.tm = sensor_time;
    /*
    x = getRateX()* 1000; y = getRateY()* 1000; z = getRateZ()* 1000;    
    sensordata.wx = x; sensordata.wy = y;  sensordata.wz = z; 
    x = getAccX()* 1000; y = getAccY()* 1000; z = getAccZ()* 1000;    
    sensordata.ax = x; sensordata.ay = y;  sensordata.az = z; 
    */
    sensordata.wx = getRawRateX(); sensordata.wy =  getRawRateY();  sensordata.wz =  getRawRateZ(); 
    sensordata.ax = getRawAccX(); sensordata.ay =  getRawAccY();  sensordata.az =  getRawAccZ(); 
    for(int k = 0; k<9;k++) sensordata.m[k] = getMag(k);

    sensor_char->setValue( (uint8_t *)& sensordata, sizeof(sensordata) );
    sensor_char->notify();


    


    //Serial.print("RateX:");Serial.println(x);
    //x = getRateY()* 100; ratey->setValue( x ); ratey->notify();
    //x = getRateZ()* 100; ratez->setValue( x ); ratez->notify();
    //x = getAccX() * 100; accx->setValue( x ); accx->notify();
    //x = getAccX()* 100; accy->setValue( x ); accy->notify();
    //x = getAccX()* 100; accz->setValue( x ); accz->notify();
  }




  if ( (millis()-counter_time) > BLE_ALIVE_COUNTER_MS) {
    counter_time = millis(); counter++;
    aliveCharacteristic->setValue(counter);
    aliveCharacteristic->notify();
    //Serial.println(counter);
  }
}




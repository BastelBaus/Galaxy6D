#include <Arduino.h>


// ESP32 S3 Dataseeht (as example) https://www.elecrow.com/download/product/DLC35010R/esp32-s3_datasheet_en.pdf
// Example i2c driver: https://github.com/espressif/esp-idf/blob/master/components/driver/i2c/i2c.c


#include "BLE.h"
#include "HID.h"
#include "Motion.h"

#include <Wire.h>










// Infos:
//   10.000GAUS = 1T
//   Earth Field: 0.05mT = 50uT

// Sensitivity @ ±2G 
//   12000 LSB/G 
//   120.000 LSB / mT
//   120 LSB / uT
// ==> Earch Field 6000LSB

// Sensitivity @ ±8G 
//  3000 LSB/G
//   30.000 LSB / mT
//   30 LSB / uT
// ==> Earch Field 1500LSB

// add failure handfling !!
// https://github.com/keepworking/Mecha_QMC5883L/blob/master/MechaQMC5883.cpp

//       setRange(QMC5883_RANGE_8GA);
//      setMeasurementMode(QMC5883_CONTINOUS);
//      setDataRate(QMC5883_DATARATE_50HZ);
//      setSamples(QMC5883_SAMPLES_8);

#include "defines.h"

#include "Sensors.h"


//#define setSleepMode()      setMeasurementMode(QMC5883_CONTINOUS);
//#define setContinousMode()  setMeasurementMode(QMC5883_SINGLE);






#include "OTA.h"
void setup() {

  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_IMU_INT, INPUT_PULLUP);
  LED_OFF();

  Serial.begin(115200);  
  
  setup_sensors();
  setup_Motion();

  //setup_OTA();
  //setup_Web();
  setup_BLE();
  setup_HID(pServer);

  Serial.println("Setup finished");
}




long alive = millis();
#define ALIVE_COUNTER  1000

long read_sensors = millis();

#define READ_SENSOR_COUNTER  10

//#include "semphor.h"
// Globals
//static SemaphoreHandle_t mutex =  xSemaphoreCreateMutex();

  
void loop() {

  if ( (millis() - alive ) > ALIVE_COUNTER) {
    alive = millis();
    if ( deviceConnected )
      Serial.println("ALIVE!! (connected)");
    else 
      Serial.println("ALIVE (no BLE)");
  }

  //loop_OTA();  
  //loop_Web();
  loop_BLE();

  //Serial.print( digitalRead(PIN_IMU_INT) ) ;

  if (millis() - read_sensors >= READ_SENSOR_COUNTER) {
    read_sensors = millis();
    //xSemaphoreTake(mutex,0);
    readAllSensors();
    //xSemaphoreGive(mutex);
    readIMU();  

    // 6D-Berechnung (lib/Galaxy6DMotion) -> HID-Ausgabe, Werte -1..+1
    Galaxy6D::Axes6D axes = loop_Motion();
    send6D(axes, 0);


    //Serial.print("/*");
    //Serial.print(read_sensors);
    //Serial.print(",");    
    //printAllSensors();
    //printIMU();
    //Serial.println("*/");
    
  }

  //for(int i=0;i<9;i++) { meas[i] -= ofs[i]; }
  //printAllSensors();

  float yawProjection[]   = { 0.39410531,-0.38401193, 0.04692966,-0.36874959, 0.42228259,-0.08940235,-0.27006162,-0.38179323,-0.39245698 };
  float rollProjection[]  = { 0.01719734, 0.45359011, 0.46164923,-0.37915548,-0.32766896, 0.14042306, 0.13698227, 0.42620954,-0.33102427 };
  float pitchProjection[] = { 0.48275685, 0.50830306,-0.25506044, 0.10938029, 0.39299253, 0.17496627, 0.26342755,-0.41754643, 0.05252164 };
  float v;



/*
  v = 13400;
  for(uint8_t i=0;i<9;i++) v += yawProjection[i] * (float)meas[i];
  Serial.print(v);Serial.print(",");
  v = -23490;
  for(uint8_t i=0;i<9;i++) v += rollProjection[i] * (float)meas[i];
  Serial.print(v);Serial.print(",");
  v = +1500;
  for(uint8_t i=0;i<9;i++) v += pitchProjection[i] * (float)meas[i];
  Serial.print(v);Serial.print(",");



  // AD       BAT    MEAS        RATIO
  // 3075LSB  3.771V 2.536V  ==> 0.67250066295 
  // 3085LSB  3.778V 2.542V  ==> 0.67284277395 
  // 3125LSB  3.829V 2.576V  ==> 0.67276051188 
  // 3120LSB  3.822V 2.572V
  // 3140 3837 2581
  // 3130 3835 2580
  // 3325 4037 2714
  // 3155 3856 2594 
  // 4.1002.759
  // Resistor devider
  // 33k || 68k ==> 0.67326732673

  readIMU();
  printIMU();

  v = analogRead(PIN_BAT_MON);
  Serial.print(v);Serial.print(",");
*/



  if (Serial.available()) {
    char ch = Serial.read();
    if (!motionCommand(ch)) switch (ch) {   // x, c, n, q, v, m, i, R: siehe Motion.h
      case 'a' : Serial.println("serial alive"); break;
      case '1' : LED_ON(); break;
      case '2' : LED_OFF();  break;
    }
  
  }
}

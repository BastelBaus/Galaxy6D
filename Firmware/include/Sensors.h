#ifndef __SENSORS_H__
#define __SENSORS_H__

#include <Arduino.h>

// imu
// 3x magnetic sensors
// battery
// 2xbuttons


void setup_sensors();
void loop_sensors();
void zeroSensors();
void readIMU();
void printIMU();

void printAllSensors();
void readAllSensors();

int16_t getRawAccX();
int16_t getRawAccY();
int16_t getRawAccZ();
int16_t getRawRateX();
int16_t getRawRateY();
int16_t getRawRateZ();
int16_t getRawTemp();


float getAccX();
float getAccY();
float getAccZ();
float getRateX();
float getRateY();
float getRateZ();
int16_t getMag(int ind);



#include <DFRobot_QMC5883.h>
//#include "C:\Users\pagantroll\Dokumente\GitHub\DFRobot_QMC5883\DFRobot_QMC5883.h"

#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

extern DFRobot_QMC5883 compass;
extern Adafruit_MPU6050 imu;

#endif

#define PIN_I2C_SDA  D5 
#define PIN_I2C_SCL1 D6
#define PIN_I2C_SCL2 D8
#define PIN_I2C_SCL3 D4

#define PIN_I2C_SCL_IMU D9
#define PIN_I2C_SDA_IMU D10

#define PIN_BAT_MON     A0
#define PIN_LED         D1
#define PIN_IMU_INT     D7

#define LED_ON() digitalWrite(PIN_LED, HIGH)
#define LED_OFF() digitalWrite(PIN_LED, LOW)


// Global variables
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
extern Adafruit_MPU6050 imu;

#define BLE_DEVICE_NAME "Galaxy6D"
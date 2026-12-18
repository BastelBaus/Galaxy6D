#include "Sensors.h"
#include "defines.h"

#include <Wire.h>
#include <driver/i2c.h>
#include <esp_rom_gpio.h>
//#include "C:\Users\pagantroll\Dokumente\GitHub\DFRobot_QMC5883\DFRobot_QMC5883.cpp"
#include <DFRobot_QMC5883.h>

DFRobot_QMC5883 compass(&Wire, QMC5883_ADDRESS );

Adafruit_MPU6050 imu;
int16_t meas[9];
int16_t ofs[9];

int16_t getMag(int ind) { return meas[ind%9]; };


uint8_t fail_count = 0;
#define MAX_FAILS 5

void activate_I2C_GPIO_1() {
  i2c_set_pin(I2C_NUM_0, (gpio_num_t)PIN_I2C_SDA, (gpio_num_t)PIN_I2C_SCL1, GPIO_PULLUP_ENABLE,GPIO_PULLUP_ENABLE,I2C_MODE_MASTER);
  esp_rom_gpio_connect_out_signal(PIN_I2C_SCL2, SIG_GPIO_OUT_IDX, false, false);
  esp_rom_gpio_connect_out_signal(PIN_I2C_SCL3, SIG_GPIO_OUT_IDX, false, false);
}
void activate_I2C_GPIO_2() {
  i2c_set_pin(I2C_NUM_0, (gpio_num_t)PIN_I2C_SDA, (gpio_num_t)PIN_I2C_SCL2, GPIO_PULLUP_ENABLE,GPIO_PULLUP_ENABLE,I2C_MODE_MASTER);
  esp_rom_gpio_connect_out_signal(PIN_I2C_SCL1, SIG_GPIO_OUT_IDX, false, false);
  esp_rom_gpio_connect_out_signal(PIN_I2C_SCL3, SIG_GPIO_OUT_IDX, false, false);
}
void activate_I2C_GPIO_3() {
  i2c_set_pin(I2C_NUM_0, (gpio_num_t)PIN_I2C_SDA, (gpio_num_t)PIN_I2C_SCL3, GPIO_PULLUP_ENABLE,GPIO_PULLUP_ENABLE,I2C_MODE_MASTER);
  esp_rom_gpio_connect_out_signal(PIN_I2C_SCL2, SIG_GPIO_OUT_IDX, false, false);
  esp_rom_gpio_connect_out_signal(PIN_I2C_SCL1, SIG_GPIO_OUT_IDX, false, false);
}


void readMagSensor(int16_t* meas) {
  sVector_t mag = compass.readRaw();
  *(meas+0) = mag.XAxis; *(meas+1) = mag.YAxis; *(meas+2) = mag.ZAxis;
}


void readAllSensors() {
  activate_I2C_GPIO_1();
  readMagSensor(&(meas[0]))    ;
  activate_I2C_GPIO_2();
  readMagSensor(&(meas[3]))    ;
  activate_I2C_GPIO_3();
  readMagSensor(&(meas[6]))    ;
}

void printAllSensors() {
  for(int i=0;i<9;i++) { 
    Serial.print(*(meas+i));Serial.print(",");
  }
}


sensors_event_t a, g, temp;

void readIMU() {
  /* Get new sensor events with the readings */
  imu.getEvent(&a, &g, &temp);
  imu.getRawAccX();
}

int16_t getRawAccX() { return imu.getRawAccX(); };
int16_t getRawAccY() { return imu.getRawAccY(); };
int16_t getRawAccZ() { return imu.getRawAccZ(); };
int16_t getRawRateX() { return imu.getRawGyroX(); };
int16_t getRawRateY() { return imu.getRawGyroY(); };
int16_t getRawRateZ() { return imu.getRawGyroZ(); };
int16_t getRawTemp()  { return imu.getRawTemp(); };

float getAccX() { return a.acceleration.x; }
float getAccY() { return a.acceleration.y; }
float getAccZ() { return a.acceleration.z; }
float getRateX() { return g.gyro.x; }
float getRateY() { return g.gyro.y; }
float getRateZ() { return g.gyro.z; }

void printIMU() {
  /* Print out the values */
  Serial.print(a.acceleration.x);
  Serial.print(",");
  Serial.print(a.acceleration.y);
  Serial.print(",");
  Serial.print(a.acceleration.z);
  Serial.print(",");
  Serial.print(g.gyro.x);
  Serial.print(",");
  Serial.print(g.gyro.y);
  Serial.print(",");
  Serial.print(g.gyro.z);
  Serial.print(",");
  Serial.print(temp.temperature);
  Serial.print(",");
}



void zeroSensors() {
  readAllSensors();
  for(int i=0;i<9;i++) { ofs[i] = meas[i]; }
}


void setup_sensors() {
  Wire1.begin(PIN_I2C_SDA_IMU, PIN_I2C_SCL_IMU);
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL3);

  activate_I2C_GPIO_1();
  while (!compass.begin()) {
    Serial.println("Could not find a valid 5883 sensor on port #1, check wiring!");
    delay(1000);
    fail_count++;if (fail_count>MAX_FAILS) ESP.restart();
  } Serial.println("Sensor #1 initialized");
  compass.setDataRate(QMC5883_DATARATE_100HZ);
  compass.setRange(QMC5883_RANGE_8GA); // QMC5883_RANGE_2GA   

  activate_I2C_GPIO_2();
  while (!compass.begin()) {
     Serial.println("Could not find a valid 5883 sensor on port #2, check wiring!");
     delay(1000);
     fail_count++;if (fail_count>MAX_FAILS) ESP.restart();
   } Serial.println("Sensor #2 initialized");
  compass.setDataRate(QMC5883_DATARATE_100HZ);
  compass.setRange(QMC5883_RANGE_8GA); // QMC5883_RANGE_2GA   

  activate_I2C_GPIO_3();
  while (!compass.begin()) {
    Serial.println("Could not find a valid 5883 sensor on port #3, check wiring!");
    delay(1000);
    fail_count++;if (fail_count>MAX_FAILS) ESP.restart();
  } Serial.println("Sensor #3 initialized");
  compass.setDataRate(QMC5883_DATARATE_100HZ);
  compass.setRange(QMC5883_RANGE_8GA); // QMC5883_RANGE_2GA   


   while (!imu.begin(MPU6050_I2CADDR_DEFAULT, &Wire1) )  {
    Serial.println("Could not find a valid MPU5050 sensor - check wiring!");
    delay(100);
  } Serial.println("IMU initialized");



  delay(100);
  zeroSensors();

  imu.setHighPassFilter( MPU6050_HIGHPASS_UNUSED ) ; // MPU6050_HIGHPASS_0_63_HZ);
  imu.setFilterBandwidth(MPU6050_BAND_21_HZ);
  imu.setMotionDetectionThreshold(1); 
  imu.setMotionDetectionDuration(20);
  imu.setInterruptPinLatch(true);	// Keep it latched.  Will turn off when reinitialized.
  imu.setInterruptPinPolarity(true);
  imu.setMotionInterrupt(true);


}

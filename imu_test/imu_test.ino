/*
  imu_test.ino — Raw I2C IMU check (no Adafruit library).
  Reads gyro + accel directly from ICM-20948 registers.
  Prints to Serial Monitor at 10 Hz.

  Hardware: SDA=4, SCL=5, ICM-20948 at 0x69
*/

#include <Wire.h>

#define SDA_PIN   4
#define SCL_PIN   5
#define ICM_ADDR  0x69

#define REG_WHO_AM_I     0x00
#define REG_PWR_MGMT_1   0x06
#define REG_BANK_SEL     0x7F
#define REG_GYRO_CONFIG  0x01   // USER BANK 2
#define REG_ACCEL_XOUT   0x2D   // 6 bytes: ax(h,l), ay(h,l), az(h,l)
#define REG_GYRO_XOUT    0x33   // 6 bytes: gx(h,l), gy(h,l), gz(h,l)

uint8_t readReg(uint8_t reg) {
  Wire.beginTransmission(ICM_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(ICM_ADDR, (uint8_t)1);
  return Wire.read();
}

void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(ICM_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

void readBytes(uint8_t reg, uint8_t* buf, uint8_t len) {
  Wire.beginTransmission(ICM_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(ICM_ADDR, len);
  for (uint8_t i = 0; i < len; i++) buf[i] = Wire.read();
}

int16_t combine(uint8_t h, uint8_t l) { return (int16_t)((h << 8) | l); }

void setup() {
  Serial.begin(115200);
  delay(1000);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  Serial.println("Looking for ICM-20948 at 0x69 (raw I2C)...");

  uint8_t whoami = readReg(REG_WHO_AM_I);
  Serial.printf("WHO_AM_I = 0x%02X (expect 0xEA)\n", whoami);
  if (whoami != 0xEA) {
    Serial.println("FAILED — wrong chip or bad connection.");
    while (true) delay(1000);
  }

  writeReg(REG_PWR_MGMT_1, 0x01);
  delay(50);

  // Set gyro range to ±1000 dps (bank 2, GYRO_CONFIG_1)
  writeReg(REG_BANK_SEL, 0x20);           // bank 2
  writeReg(REG_GYRO_CONFIG, 0x04);        // FS_SEL=10 → ±1000 dps, DLPF off
  writeReg(REG_BANK_SEL, 0x00);           // back to bank 0
  delay(10);

  Serial.println("OK! Gyro +/-1000 dps, Accel +/-2g.\n");
  Serial.println("ms\t\tgx\tgy\tgz\t\tax\tay\taz");
  Serial.println("---\t\t------\t------\t------\t\t------\t------\t------");
}

void loop() {
  uint8_t buf[12];

  // Read accel (6 bytes) then gyro (6 bytes)
  readBytes(REG_ACCEL_XOUT, buf, 6);
  readBytes(REG_GYRO_XOUT, buf + 6, 6);

  // ±2g = 16384 LSB/g,  ±1000 dps = 32.8 LSB/°/s
  float ax = combine(buf[0], buf[1]) / 16384.0;
  float ay = combine(buf[2], buf[3]) / 16384.0;
  float az = combine(buf[4], buf[5]) / 16384.0;
  float gx = combine(buf[6], buf[7]) / 32.8;
  float gy = combine(buf[8], buf[9]) / 32.8;
  float gz = combine(buf[10], buf[11]) / 32.8;

  Serial.printf("%lu\t\t%.2f\t%.2f\t%.2f\t\t%.2f\t%.2f\t%.2f\n",
    millis(), gx, gy, gz, ax, ay, az);

  delay(100);
}

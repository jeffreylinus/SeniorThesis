/*
  imu_stream.ino — ESP32-S3 + ICM-20948 WiFi UDP streamer (raw I2C)

  Reads gyro (rad/s) and accel (m/s²) from the ICM-20948 at ~200 Hz
  and sends each sample as a CSV line over UDP to a PC listener.

  Packet format (ASCII):
    millis,gx,gy,gz,ax,ay,az\n

  Hardware:
    SDA = GPIO 4
    SCL = GPIO 5
    ICM-20948 I2C address = 0x69
*/

#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>

// ─── USER CONFIG ────────────────────────────────────────────
const char* WIFI_SSID     = "iPhone (281)";
const char* WIFI_PASSWORD = "12345678";

const char* PC_IP   = "172.20.10.5";
const uint16_t PC_PORT = 4210;

#define SDA_PIN 4
#define SCL_PIN 5
#define ICM_ADDR 0x69

// Target sample interval (microseconds). 5000 µs = 200 Hz.
const unsigned long SAMPLE_INTERVAL_US = 5000;
// ────────────────────────────────────────────────────────────

#define REG_WHO_AM_I     0x00
#define REG_PWR_MGMT_1   0x06
#define REG_BANK_SEL     0x7F
#define REG_GYRO_CONFIG  0x01   // USER BANK 2
#define REG_ACCEL_XOUT   0x2D
#define REG_GYRO_XOUT    0x33

// ±1000 dps → 32.8 LSB/°/s.  Gives headroom up to ~1000 °/s.
const float GYRO_SCALE  = 1.0 / 32.8 * (PI / 180.0);   // raw → rad/s
const float ACCEL_SCALE = 9.80665 / 16384.0;            // raw → m/s² (±2g)

WiFiUDP udp;
char pktBuf[128];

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

  // ── WiFi ──────────────────────────────────────────────────
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print(".");
  }
  Serial.printf("\nConnected – IP: %s\n", WiFi.localIP().toString().c_str());

  // ── I2C + IMU ─────────────────────────────────────────────
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  uint8_t whoami = readReg(REG_WHO_AM_I);
  Serial.printf("WHO_AM_I = 0x%02X (expect 0xEA)\n", whoami);
  if (whoami != 0xEA) {
    Serial.println("ICM-20948 not found – halting.");
    while (true) delay(1000);
  }

  writeReg(REG_PWR_MGMT_1, 0x01);
  delay(50);

  // Switch to User Bank 2 to configure gyro range
  writeReg(REG_BANK_SEL, 0x20);           // bank 2
  writeReg(REG_GYRO_CONFIG, 0x04);        // GYRO_FS_SEL = 10 → ±1000 dps, DLPF off
  writeReg(REG_BANK_SEL, 0x00);           // back to bank 0
  delay(10);

  Serial.println("ICM-20948 ready — gyro +/-1000 dps, accel +/-2g.");

  udp.begin(0);
  Serial.printf("Streaming to %s:%u at ~200 Hz\n", PC_IP, PC_PORT);
}

void loop() {
  static unsigned long lastSampleUs = 0;
  unsigned long nowUs = micros();

  if (nowUs - lastSampleUs < SAMPLE_INTERVAL_US) return;
  lastSampleUs = nowUs;

  uint8_t buf[12];
  readBytes(REG_ACCEL_XOUT, buf, 6);
  readBytes(REG_GYRO_XOUT, buf + 6, 6);

  float ax = combine(buf[0], buf[1]) * ACCEL_SCALE;
  float ay = combine(buf[2], buf[3]) * ACCEL_SCALE;
  float az = combine(buf[4], buf[5]) * ACCEL_SCALE;
  float gx = combine(buf[6], buf[7]) * GYRO_SCALE;
  float gy = combine(buf[8], buf[9]) * GYRO_SCALE;
  float gz = combine(buf[10], buf[11]) * GYRO_SCALE;

  unsigned long ms = millis();

  int len = snprintf(pktBuf, sizeof(pktBuf),
    "%lu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
    ms, gx, gy, gz, ax, ay, az);

  udp.beginPacket(PC_IP, PC_PORT);
  udp.write((const uint8_t*)pktBuf, len);
  udp.endPacket();
}

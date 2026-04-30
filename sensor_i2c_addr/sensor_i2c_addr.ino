#include <Wire.h>

#define SDA_PIN 4
#define SCL_PIN 5

void setup() {
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000); // 400 kHz

  Serial.begin(115200);
  delay(1000);

  // simple scan
}


void loop(){
    Serial.println("Scanning...");
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.print("Found device at 0x");
      Serial.println(addr, HEX);
    }
  }
  delay(1000);



}
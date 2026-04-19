#include <Arduino_RouterBridge.h>
#include <Arduino_Modulino.h>

const int EMITTER_LED_PIN = 4;
const int TURBIDITY_PIN = A0;
const unsigned long REPORT_INTERVAL_MS = 300;

ModulinoThermo thermo;
unsigned long lastReportMs = 0;

void setup() {
  pinMode(EMITTER_LED_PIN, OUTPUT);
  digitalWrite(EMITTER_LED_PIN, HIGH);

  Monitor.begin();
  Monitor.setTimeout(50);

  Modulino.begin(Wire1);
  thermo.begin();

  delay(1500);
}

void loop() {
  unsigned long now = millis();
  if (now - lastReportMs < REPORT_INTERVAL_MS) {
    return;
  }
  lastReportMs = now;

  int turbidity = analogRead(TURBIDITY_PIN);
  float temperatureC = thermo.getTemperature();

  // Python / Streamlit expects exactly: turbidity,temperature
  Monitor.print(turbidity);
  Monitor.print(",");
  Monitor.println(temperatureC, 2);
}

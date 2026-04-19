#include <Arduino_RouterBridge.h>
#include <math.h>

const int EMITTER_LED_PIN = 9;
const int TURBIDITY_PIN = A0;
const int THERMISTOR_PIN = A1;
const int STATUS_LED_PIN = LED_BUILTIN;
const int BUZZER_PIN = 6;

const unsigned long REPORT_INTERVAL_MS = 300;

const float SERIES_RESISTOR = 10000.0;
const float THERMISTOR_NOMINAL = 100000.0;
const float TEMPERATURE_NOMINAL_C = 25.0;
const float B_COEFFICIENT = 3950.0;

int currentPhase = 0;
int previousPhase = 0;
unsigned long lastReportMs = 0;

float readTemperatureC() {
  int raw = analogRead(THERMISTOR_PIN);
  if (raw <= 0) {
    return -273.15;
  }
  if (raw >= 1023) {
    raw = 1022;
  }

  // Wiring is thermistor to 5V, fixed 10k to GND, ADC at the midpoint.
  float resistance = SERIES_RESISTOR * ((1023.0 / raw) - 1.0);
  float steinhart = resistance / THERMISTOR_NOMINAL;
  steinhart = log(steinhart);
  steinhart /= B_COEFFICIENT;
  steinhart += 1.0 / (TEMPERATURE_NOMINAL_C + 273.15);
  steinhart = 1.0 / steinhart;
  return steinhart - 273.15;
}

void applyPhaseFeedback() {
  if (currentPhase <= 0) {
    digitalWrite(STATUS_LED_PIN, LOW);
  } else if (currentPhase == 1) {
    digitalWrite(STATUS_LED_PIN, HIGH);
  } else {
    digitalWrite(STATUS_LED_PIN, (millis() / 200) % 2);
  }
}

void beepOnEscalation() {
  if (currentPhase > previousPhase) {
    tone(BUZZER_PIN, 1760, 120);
  }
}

void handleIncomingPhase() {
  if (Monitor.available() <= 0) {
    return;
  }

  int parsed = Monitor.parseInt();
  if (parsed < 0 || parsed > 2) {
    while (Monitor.available() > 0) {
      Monitor.read();
    }
    return;
  }

  previousPhase = currentPhase;
  currentPhase = parsed;
  beepOnEscalation();
  applyPhaseFeedback();

  while (Monitor.available() > 0) {
    Monitor.read();
  }
}

void setup() {
  pinMode(EMITTER_LED_PIN, OUTPUT);
  pinMode(STATUS_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  digitalWrite(EMITTER_LED_PIN, HIGH);
  digitalWrite(STATUS_LED_PIN, LOW);

  Monitor.begin();
  Monitor.setTimeout(50);
  delay(1500);
}

void loop() {
  handleIncomingPhase();

  unsigned long now = millis();
  if (now - lastReportMs < REPORT_INTERVAL_MS) {
    return;
  }
  lastReportMs = now;

  int turbidity = analogRead(TURBIDITY_PIN);
  float temperatureC = readTemperatureC();

  Monitor.print(turbidity);
  Monitor.print(",");
  Monitor.println(temperatureC, 2);
}

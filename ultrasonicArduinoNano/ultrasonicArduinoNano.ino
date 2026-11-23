#include <Servo.h>

// Set to false to silence all Serial output (speeds up the loop)
const bool DEBUG = true;

// ---- Ultrasonic sensor ----
const int trigPin = 7;
const int echoPin = 8;
float distance;  // raw distance for this sample (cm)

// Reference distance (cm) from the sensor face to BARE ground (no snow).
// The sensor must point straight at the surface it measures (see loop()).
const float floorDist = 130;

// Median-filter window (improvement 4): rejects spiky / outlier readings.
// Larger = smoother but slower to respond. 1 = filter disabled.
const int US_FILTER_SIZE = 5;

// Plow deadband (improvement 5). snowDepth = floorDist - distance (cm).
// Two thresholds leave a "do nothing" band so the plow doesn't chatter.
const float plowDownSnow = 10; // snowDepth >= this -> lower the plow
const float plowUpSnow   = 5;  // snowDepth <= this -> raise the plow

// Non-blocking ultrasonic state machine. pulseIn() blocks the whole sketch
// when the echo is weak or missing (e.g. a badly-angled sensor), which can
// make the program appear to freeze and spew garbage on Serial. Polling the
// echo pin with micros() instead means the loop can never hang.
enum US_STATE { US_IDLE, US_WAIT_ECHO_HIGH, US_WAIT_ECHO_LOW };
US_STATE usState = US_IDLE;
unsigned long usPingMicros = 0;
unsigned long echoStartMicros = 0;
const unsigned long usTimeoutMicros = 30000; // 30 ms = ~5 m max range

// Define things related to the servo
Servo plow;
const int upPos = 180;
const int downPos = 93;
const int servoPin = 11;
bool plowDown = false;

// Define LED pins
const int whiteLEDPin = 4;
const int redLEDPin = 2;
const int orangeLEDPin = 3;
int LEDState = 0;

// Define camera light things
const int photoResistorPin = A7; // Should be an analog pin
const int threshold = 40;    // Midpoint between "dark" and "bright"
const int hysteresis = 5;    // Half-width of the do-nothing band (prevents flicker)
//const int cameraLEDPin = 7;
const int cameraLEDPin = 5;  // Active-LOW: LOW = camera light ON
bool cameraLightOn = false;

// Timing variables
const unsigned long sensorInterval = 200;
const unsigned long LEDInterval = 750;

unsigned long prevSensorMillis = 0;
unsigned long prevLedMillis = 0;

// Median filter: returns the median of the last US_FILTER_SIZE samples.
// A median drops single-sample spikes (e.g. a stray 290 cm echo) so the plow
// reacts to the typical distance rather than the noisiest one.
float medianFilter(float sample) {
  static float window[US_FILTER_SIZE];
  static int index = 0;
  static bool full = false;

  window[index] = sample;
  index++;
  if (index >= US_FILTER_SIZE) {
    index = 0;
    full = true;
  }

  int n = full ? US_FILTER_SIZE : index; // samples collected so far

  // Copy and sort the window, then take the middle value
  float sorted[US_FILTER_SIZE];
  for (int i = 0; i < n; i++) sorted[i] = window[i];
  for (int i = 1; i < n; i++) {
    float key = sorted[i];
    int j = i - 1;
    while (j >= 0 && sorted[j] > key) {
      sorted[j + 1] = sorted[j];
      j--;
    }
    sorted[j + 1] = key;
  }

  return sorted[n / 2];
}

// Advance the ultrasonic reading without blocking. Returns the echo duration
// in microseconds when a full measurement completes, 0 on a timeout (no echo),
// or -1 while a measurement is still in progress.
long ultrasonicRead() {
  switch (usState) {
    case US_WAIT_ECHO_HIGH:
      if (digitalRead(echoPin) == HIGH) {
        echoStartMicros = micros();
        usState = US_WAIT_ECHO_LOW;
      } else if (micros() - usPingMicros > usTimeoutMicros) {
        usState = US_IDLE;   // no echo within range -> give up
        return 0;
      }
      return -1;

    case US_WAIT_ECHO_LOW:
      if (digitalRead(echoPin) == LOW) {
        usState = US_IDLE;
        return (long)(micros() - echoStartMicros);
      } else if (micros() - echoStartMicros > usTimeoutMicros) {
        usState = US_IDLE;   // echo never ended -> discard
        return 0;
      }
      return -1;

    default: // US_IDLE: no ping in flight
      return -1;
  }
}

void setup() {
  // Initialize US sensor pins
  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);

  // Initialize servo pin
  plow.attach(servoPin);

  // Initialize LED pins
  pinMode(whiteLEDPin, OUTPUT);
  pinMode(redLEDPin, OUTPUT);
  pinMode(orangeLEDPin, OUTPUT);

  // Initialize camera light pins
  pinMode(cameraLEDPin, OUTPUT);
  pinMode(photoResistorPin, INPUT);

  // Initialize serial monitor
  Serial.begin(9600);
}

void loop() {
  unsigned long currentMillis = millis();

  // LED task
  if (currentMillis - prevLedMillis >= LEDInterval) {
    prevLedMillis = currentMillis;

    if (LEDState == 0) {
      digitalWrite(whiteLEDPin, HIGH);
      digitalWrite(redLEDPin, LOW);
      digitalWrite(orangeLEDPin, LOW);
      LEDState++;
    } else if (LEDState == 1) {
      digitalWrite(whiteLEDPin, LOW);
      digitalWrite(redLEDPin, HIGH);
      digitalWrite(orangeLEDPin, LOW);
      LEDState++;
    } else {
      digitalWrite(whiteLEDPin, LOW);
      digitalWrite(redLEDPin, LOW);
      digitalWrite(orangeLEDPin, HIGH);
      LEDState = 0;
    }
  }

  // Periodic task every sensorInterval: sample the photoresistor (camera
  // light) and fire a fresh, NON-BLOCKING ultrasonic ping.
  if (currentMillis - prevSensorMillis >= sensorInterval) {
    prevSensorMillis = currentMillis;

    // Camera light code
    int lightValue = analogRead(photoResistorPin);
    if (DEBUG) {
      Serial.print("Light value: ");
      Serial.println(lightValue);
    }

    // Photoresistor divider: dark -> low value, bright -> high value.
    // Camera light is active-LOW: LOW = ON, HIGH = OFF.
    // Hysteresis: only switch when clearly dark or clearly bright, so the
    // light doesn't flicker when lightValue hovers near the threshold.
    if (!cameraLightOn && lightValue < threshold - hysteresis) {
      cameraLightOn = true;    // clearly dark  -> light ON
    } else if (cameraLightOn && lightValue > threshold + hysteresis) {
      cameraLightOn = false;   // clearly bright -> light OFF
    }
    digitalWrite(cameraLEDPin, cameraLightOn ? LOW : HIGH);

    // Fire the ultrasonic trigger AFTER the Serial prints above, so the echo
    // window falls during the fast polling phase (not while printing).
    digitalWrite(trigPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(trigPin, LOW);
    usPingMicros = micros();
    usState = US_WAIT_ECHO_HIGH;
  }

  // Poll the ultrasonic state machine every loop pass (never blocks).
  long echoDuration = ultrasonicRead();
  if (echoDuration > 0) {
    // Calculate distance in cm
    distance = (echoDuration * 0.0343) / 2;

    // Discard physically impossible readings: below the ~2 cm blind zone or
    // beyond ~5 m. These are noise on the echo line, not real echoes.
    if (distance >= 2.0 && distance <= 500.0) {
      // Median-filter the distance (improvement 4)
      float filteredDistance = medianFilter(distance);

      if (DEBUG) {
        Serial.print("Raw: ");
        Serial.print(distance);
        Serial.print(" cm   Filtered: ");
        Serial.println(filteredDistance);
      }

      // Plow logic (improvement 5)
      // snowDepth = floorDist - filteredDistance = depth of snow in cm.
      // Two thresholds create a deadband so the plow does not oscillate.
      float snowDepth = floorDist - filteredDistance;

      if (!plowDown && snowDepth >= plowDownSnow) {
        plow.write(downPos);   // snow present -> lower plow
        plowDown = true;
      } else if (plowDown && snowDepth <= plowUpSnow) {
        plow.write(upPos);     // snow cleared -> raise plow
        plowDown = false;
      }
    }
  }
}

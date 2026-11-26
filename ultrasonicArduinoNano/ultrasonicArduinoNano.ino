#include <Servo.h>
#include <math.h>    // for sqrt()
#include <avr/wdt.h> // watchdog timer: auto-reset if the loop hangs

// Changelog (recent fixes):
// 1. Watchdog timer -> the Nano resets itself on a freeze (no manual reset).
// 2. Auto-calibration -> clean-ground reference measured at startup, so
//    sawdust detection survives remounting the sensor.
// 3. Periodic plow re-assert -> re-commands the plow target every second,
//    fixing a plow left physically "down" by a missed command.
// 4. Plow state moved into setPlow() with a single "Plow -> UP/DOWN" debug line.
// 5. Minimum dwell time between plow moves -> stops the servo chattering on
//    unstable sawdust, which was drawing current spikes (freeze/brownout).
// 6. Auto-calibration rejects unstable readings -> won't lock onto sawdust as
//    the "clean" reference if the robot is powered on over material.

// Set to false to silence all Serial output (speeds up the loop)
const bool DEBUG = true;

// ---- Ultrasonic sensor ----
const int trigPin = 7;
const int echoPin = 8;
float distance;  // raw distance for this sample (cm)

// ---- Stability / loose-material detection ----
// The sensor points horizontally at a fixed reference surface a few cm away.
// On clean, flat ground the readings are tightly clustered around
// referenceDistance; loose material (sawdust / snow) makes them shift closer
// and/or jump around. So we drive the plow off how much the recent readings
// DEVIATE from the reference, not off an absolute distance.

// Tune to your setup (read "Dist" on the Serial monitor):
float referenceDistance = 7.4; // clean-ground distance (cm); auto-calibrated at startup
const float MIN_DISTANCE_CM = 2.0;   // reject readings below the ~2 cm blind zone
const float MAX_DISTANCE_CM = 20.0;  // reject spurious far echoes (~2-3x reference)

// Rolling window used to estimate the deviation.
const int STABILITY_WINDOW = 8;      // samples in the window

// RMS-deviation thresholds (cm), with a deadband so the plow doesn't chatter.
//  deviation >= plowDownDeviation -> material present -> lower plow
//  deviation <= plowUpDeviation   -> stable again     -> raise plow
const float plowDownDeviation = 1.0;
const float plowUpDeviation   = 0.5;

float sampleWindow[STABILITY_WINDOW];
int sampleIndex = 0;
int sampleCount = 0;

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
// Absolute servo shaft angles (0..180 deg), NOT relative offsets. Which value
// maps to physically "up" vs "down" depends on the servo's mounting and the
// horn/linkage orientation - confirm empirically, then set these accordingly.
const int upPos = 170;
const int downPos = 90;
const int servoPin = 11;
bool plowDown = false;

// Define LED pins
const int whiteLEDPin = 4;
const int redLEDPin = 2;
const int orangeLEDPin = 3;
int LEDState = 0;

// Define camera light things
const int photoResistorPin = A7; // Should be an analog pin
const int threshold = 45;    // Midpoint between "dark" and "bright"
const int hysteresis = 5;    // Half-width of the do-nothing band (prevents flicker)
//const int cameraLEDPin = 7;
const int cameraLEDPin = 5;  // Active-LOW: LOW = camera light ON
bool cameraLightOn = false;

// Timing variables
const unsigned long sensorInterval = 200;
const unsigned long LEDInterval = 750;
const unsigned long plowReassertInterval = 1000; // re-command plow position (ms)
const unsigned long plowMinDwellMs = 1500;       // min time between plow moves (anti-chatter)

unsigned long prevSensorMillis = 0;
unsigned long prevLedMillis = 0;
unsigned long prevPlowAssertMillis = 0;
unsigned long lastPlowChangeMillis = 0;

// Push a new sample into the rolling window and return the root-mean-square
// (RMS) deviation of the window from referenceDistance, in cm. This one number
// grows both when readings jump around AND when they shift consistently closer
// (material piled up). Returns -1 until the window is full, so the plow only
// reacts after STABILITY_WINDOW good samples have been collected.
float updateDeviation(float sample) {
  sampleWindow[sampleIndex] = sample;
  sampleIndex = (sampleIndex + 1) % STABILITY_WINDOW;
  if (sampleCount < STABILITY_WINDOW) sampleCount++;

  if (sampleCount < STABILITY_WINDOW) return -1.0; // window not full yet

  float sqSum = 0.0;
  for (int i = 0; i < STABILITY_WINDOW; i++) {
    float d = sampleWindow[i] - referenceDistance;
    sqSum += d * d;
  }
  return sqrt(sqSum / STABILITY_WINDOW);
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

// Move the plow and remember its state. Only writes the servo on a real change
// so we don't spam it with repeated commands.
void setPlow(bool down) {
  if (down == plowDown) return;
  plow.write(down ? downPos : upPos);
  plowDown = down;
  if (DEBUG) {
    Serial.print("Plow -> ");
    Serial.println(down ? "DOWN" : "UP");
  }
}

// Take a few quick readings at startup and return their average as the
// clean-ground reference distance. Assumes the area in front is clear on boot.
// Blocking pulseIn() is used here only because setup() runs once; the main
// loop still uses the non-blocking state machine.
float calibrateReference() {
  const int CAL_SAMPLES = 8;
  const float CAL_MAX_SPREAD = 2.0; // reject calibration if readings jump more than this
  float sum = 0.0;
  float lo = 100000.0, hi = -100000.0;
  int count = 0;
  for (int i = 0; i < CAL_SAMPLES; i++) {
    digitalWrite(trigPin, LOW);
    delayMicroseconds(2);
    digitalWrite(trigPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(trigPin, LOW);
    long d = pulseIn(echoPin, HIGH, usTimeoutMicros);
    if (d > 0) {
      float dist = (d * 0.0343) / 2;
      if (dist >= MIN_DISTANCE_CM && dist <= MAX_DISTANCE_CM) {
        sum += dist;
        if (dist < lo) lo = dist;
        if (dist > hi) hi = dist;
        count++;
      }
    }
    delay(30); // settle between pings
  }
  // Only adopt the average if the surface looked stable (clean ground). If the
  // readings were jumpy, material is probably already in front, so keep the
  // existing reference instead of locking onto sawdust.
  if (count > 0 && (hi - lo) <= CAL_MAX_SPREAD) {
    return sum / count;
  }
  return referenceDistance;
}

void setup() {
  wdt_disable();   // make sure the watchdog is off during the (slow) init

  // Initialize US sensor pins
  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);

  // Initialize servo pin and raise the plow to its start position.
  // Note: attach() drives the servo to its default (center, 90 deg), which is
  // exactly downPos here, so we must explicitly command upPos to start raised.
  plow.attach(servoPin);
  plow.write(upPos);   // start with the plow raised
  delay(500);          // allow time to physically reach the raised position

  // Initialize LED pins
  pinMode(whiteLEDPin, OUTPUT);
  pinMode(redLEDPin, OUTPUT);
  pinMode(orangeLEDPin, OUTPUT);

  // Initialize camera light pins
  pinMode(cameraLEDPin, OUTPUT);
  pinMode(photoResistorPin, INPUT);

  // Initialize serial monitor
  Serial.begin(9600);

  // Auto-calibrate the clean-ground reference distance.
  referenceDistance = calibrateReference();
  if (DEBUG) {
    Serial.print("Reference: ");
    Serial.print(referenceDistance);
    Serial.println(" cm");
  }

  // Enable the watchdog LAST: if the loop ever hangs >2 s, the Nano resets
  // itself instead of needing a manual reset-button press.
  wdt_enable(WDTO_2S);
}

void loop() {
  wdt_reset();   // feed the watchdog: proof the loop is still running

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

    // Discard physically impossible readings (blind zone / spurious echoes).
    if (distance >= MIN_DISTANCE_CM && distance <= MAX_DISTANCE_CM) {
      // How far the recent readings deviate from the clean-ground reference.
      float deviation = updateDeviation(distance);

      if (DEBUG) {
        Serial.print("Dist: ");
        Serial.print(distance);
        Serial.print(" cm   Dev: ");
        Serial.println(deviation);
      }

      // Plow logic: lower on deviation (material present), raise when stable.
      if (deviation >= 0.0) {  // window is full
        // Minimum dwell between moves: unstable sawdust readings otherwise
        // make the servo chatter (rapid down/up), which draws current spikes
        // and can brown-out the Nano (the freeze you saw).
        if (currentMillis - lastPlowChangeMillis >= plowMinDwellMs) {
          if (!plowDown && deviation >= plowDownDeviation) {
            setPlow(true);   // material present -> lower plow
            lastPlowChangeMillis = currentMillis;
          } else if (plowDown && deviation <= plowUpDeviation) {
            setPlow(false);  // stable again -> raise plow
            lastPlowChangeMillis = currentMillis;
          }
        }
      }
    }
  }

  // Re-assert the plow position periodically. This self-corrects any missed
  // command (e.g. a power glitch at boot that left the plow physically down
  // while the code still thinks it is up).
  if (currentMillis - prevPlowAssertMillis >= plowReassertInterval) {
    prevPlowAssertMillis = currentMillis;
    plow.write(plowDown ? downPos : upPos);
  }
}

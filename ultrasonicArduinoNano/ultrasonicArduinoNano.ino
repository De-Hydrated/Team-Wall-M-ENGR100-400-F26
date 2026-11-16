#include <Servo.h>

// Define pins and variables relating to the ultrasonic sensor
const int trigPin = /*TODO*/;
const int echoPin = /*TODO*/;
long duration;
float distance;
float floorDist = /*TODO*/;
float tolerance = /*TODO*/;

// Define things related to the servo
Servo plow;
const int upPos = /*TODO*/;
const int downPos = /*TODO*/;
const int servoPin = /*TODO*/;
bool plowDown = false;

// Define LED pins
const int whiteLEDPin = /*TODO*/;
const int redLEDPin = /*TODO*/;
const int orangeLEDPin = /*TODO*/;
int LEDState = 0;

// Define camera light things
const int photoResistorPin = /*TODO*/; // Should be an analog pin
const int cameraLEDPin = /*TODO*/;
const int threshold = 400; // Adjust based on room lighting

// Timing variables
const unsigned long sensorInterval = 200;
const unsigned long LEDInterval = 750;

unsigned long prevSensorMillis = 0;
unsigned long prevLedMillis = 0;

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
  if (currentMillis - prevLEDMillis >= LEDInterval) {
    prevLEDMillis = currentMillis;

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

  // US sensor and camera LED task
  if (currentMillis - prevSensorMillis >= SensorInterval) {
    prevSensorMillis = currentMillis;

    // Reset trig pin
    digitalWrite(trigPin, LOW);
    delayMicroseconds(2);

    // Send pulse
    digitalWrite(trigPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(trigPin, LOW);

    // Get the duration of the return
    duration = pulseIn(echoPin, HIGH);

    // Calculate distance in cm
    distance = (duration * 0.0343) / 2;

    // TODO: Add the filter for the ultrasonic sensor data

    // Logic for lowering and raising the plow based on the US sensor reading

    // If the distance of the reading is above the tolerance (there is snow) and the plow is up, then raise
    if (((floorDist - distance) > tolerance) && (plowDown == false)) {
      plow.write(downPos);
      plowDown = true;

    // If the distance of the reading is within tolerance (there is no snow) and the plow is down, then raise
    } else if (((floorDist - distance) < tolerance) && (plowDown == true)) {
      plow.write(upPos);
      plowDown = false;
    }

    // Camera light code
    int lightValue = analogRead(photoResistorPin);

    if (lightValue < threshold) {
      digitalWrite(cameraLEDPin, HIGH);
    } else {
      digitalWrite(cameraLEDPin, LOW);
    }
  }
}

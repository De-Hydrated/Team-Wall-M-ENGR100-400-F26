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
int upPos = /*TODO*/;
int downPos = /*TODO*/;
int servoPin = /*TODO*/;
bool plowDown = false;

void setup() {
  // Initialize US sensor pins
  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);

  // Initialize servo pin
  plow.attach(servoPin);

  // Initialize serial monitor
  Serial.begin(9600);
}

void loop() {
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

  // Wait a bit before the next reading
  delay(200);


}

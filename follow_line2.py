import cv2
import socket
import threading
import time
import urllib.request

import numpy as np

LINE_FOLLOW_IP = '192.168.50.201'
TCP_PORT = 5005

line_follow_url = 'http://' + LINE_FOLLOW_IP + '/stream'

# Orange tape colour in HSV (H, S, V). The old range ([0,0,20] - [70,255,255])
# had no saturation floor, so bright white/grey floor pixels (which land on a
# random low hue) were detected as tape and drove the rover in circles.
# Measured on saved_frames: the tape is a pale orange at hue 20-50 (S ~20-50);
# the course floor is greenish (hue ~70-90); a no-tape scene is white and lands
# on hue ~90-110 plus a false bump at hue 10-20. The hue 20-50 band with a low
# saturation floor separates them.
low_orange = np.array([5, 5, 40], dtype=np.uint8)
high_orange = np.array([50, 255, 255], dtype=np.uint8)

# Smallest contour (in pixels) that counts as tape. A QVGA frame is 320x240 =
# 76800 px, so this rejects any blob under ~2% of the frame. Anything smaller is
# treated as "no line" and the rover is told to STOP.
MIN_CONTOUR_AREA = 1500

# Morphological kernel used to fill small holes in the tape mask. Created once
# at import time instead of re-allocating it on every frame.
HOLE_KERNEL = np.ones((5, 5), np.uint8)

# Cross-track error is measured at a lookahead row this fraction of the way down
# the frame (0.0 = top, 0.5 = centre, 1.0 = bottom). Measuring near the bottom
# (the part of the tape closest to the rover) means a slanted tape produces a
# non-zero error even when it passes through the frame centre, so the rover
# actually reacts to the tape's angle instead of driving straight off it.
LOOKAHEAD_FRACTION = 1.0

# Legacy knob: extra weight on the tape's slope. The bottom lookahead already
# accounts for the angle, so this is normally left at 0.
angle_weight = 0

# PID control constants, moved here from pid_esp32.ino. The PID loop now runs
# on the laptop; the ESP32 just forwards the finished motor command.
K_P = 1.6
K_I = 0.15               # small integral; large values cause oscillation/windup
K_D = 0.15               # small derivative; large values amplify frame noise
BASE_SPEED = 75          # steady-state speed; >= 95 needed to push through sawdust
MIN_SPEED = 75           # inner wheel never drops below this (avoids stalling)
TOP_SPEED = 255          # full PWM range gives the outer wheel strong turn authority
INFLECTION_POINT = 30.0
PID_DT = 0.2   # fallback dt, used only on the very first frame

# Steering direction. +1 = "tape on the left -> turn left". If the rover turns
# AWAY from the tape (camera or motor wiring mirrored), flip this to -1.
STEER_SIGN = -1

# --- Curve handling --------------------------------------------------------
# On a tight curve (or when the rover drifts far off the line), continuous PID
# tends to overshoot and lose the line. When enabled, we switch to a hard turn
# that keeps turning toward the tape until it is roughly centred, at a separate
# speed, instead of the smooth proportional correction.
ENABLE_CURVE = False            # toggle: False = always use normal PID

CURVE_SLOPE_THRESHOLD = 0.6    # |angle_error| above this = the line is curved
CURVE_ERROR_THRESHOLD = 90.0   # |error| above this = drifted too far off centre
CURVE_CENTER_THRESHOLD = 30.0  # |error| below this = tape ~centred (exit curve)
CURVE_SPEED = BASE_SPEED       # separate speed used during the hard turn

# --- Stuck detection -------------------------------------------------------
# If the camera view stays nearly identical for several frames, the rover is
# wedged (motors spinning but not moving). We send a brief full-speed pulse to
# push it free. Tune STUCK_DIFF_THRESHOLD and STUCK_FRAMES if it mis-fires.
STUCK_DIFF_W = 64            # downsample width used for frame comparison
STUCK_DIFF_H = 48            # downsample height used for frame comparison
STUCK_DIFF_THRESHOLD = 1.1   # mean abs grayscale diff below which frames = same
STUCK_FRAMES = 20            # consecutive "same" frames before it's stuck (~2 s)
STUCK_PULSE_SECONDS = 0.75    # how long the push lasts
STUCK_COOLDOWN_SECONDS = 1.0 # wait after a push before it can trigger again
PUSH_SPEED = 150             # strong straight push to break free of sawdust

# The camera stream is read by a background thread. If the ESP32 stops
# sending in the middle of a frame, cv2.VideoCapture(...).read() blocks
# forever and the whole program appears frozen after the first frame.
STREAM_TIMEOUT = 2.0        # seconds of silence before the reader reconnects
STREAM_LOST_STOP = 3.0      # seconds without a new frame before we send STOP
WINDOW_NAME = 'Line Follower'

# The multipart boundary the ESP32 camera server uses to delimit each JPEG
# frame (see pid_esp32/apphttpd.cpp). Each part is:
#   "--<boundary>\r\nContent-Type: image/jpeg\r\nContent-Length: N\r\n...\r\n\r\n<JPEG>"
# Parsing by Content-Length is robust; scanning for SOI/EOI bytes can split a
# JPEG at a stray 0xffd9 inside the image data and produce "Corrupt JPEG data".
PART_BOUNDARY = b'--123456789000000000000987654321'


def _parse_content_length(buffer, hstart, hend):
    """Return the integer Content-Length from the header bytes [hstart:hend],
    or -1 if the header is missing or malformed."""
    headers = bytes(buffer[hstart:hend])
    idx = headers.find(b'Content-Length:')
    if idx < 0:
        return -1
    idx += len(b'Content-Length:')
    while idx < len(headers) and headers[idx] in b' \t':
        idx += 1
    num_start = idx
    while idx < len(headers) and 48 <= headers[idx] <= 57:
        idx += 1
    if idx == num_start:
        return -1
    return int(headers[num_start:idx])


class MJPEGStream:
    """Continuously reads an MJPEG-over-HTTP stream on a daemon thread.

    The newest decoded frame is kept and handed to the control loop. The
    socket has a timeout and the connection is re-opened automatically, so a
    stalled camera can never freeze the loop.
    """

    def __init__(self, url, timeout=STREAM_TIMEOUT):
        self.url = url
        self.timeout = timeout
        # Ignore any system / Windows proxy for the camera's LAN address.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='mjpeg-reader', daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                with self._opener.open(self.url, timeout=self.timeout) as response:
                    buffer = bytearray()
                    while not self._stop.is_set():
                        try:
                            chunk = response.read1(8192)
                        except (AttributeError, TypeError):
                            chunk = response.read(8192)
                        if not chunk:
                            break
                        buffer.extend(chunk)

                        # Pull complete JPEGs out of the multipart stream using
                        # the Content-Length header, so each frame is delimited
                        # exactly (the old SOI/EOI scan could cut a JPEG at a
                        # stray 0xffd9 byte and produce "Corrupt JPEG data").
                        while True:
                            bidx = buffer.find(PART_BOUNDARY)
                            if bidx < 0:
                                # No boundary yet; keep a tail in case it is
                                # split across two reads.
                                if len(buffer) > len(PART_BOUNDARY) + 32:
                                    del buffer[:-(len(PART_BOUNDARY) + 32)]
                                break

                            hstart = bidx + len(PART_BOUNDARY)
                            if buffer[hstart:hstart + 2] == b'\r\n':
                                hstart += 2
                            hend = buffer.find(b'\r\n\r\n', hstart)
                            if hend < 0:
                                break  # headers not fully received yet

                            length = _parse_content_length(buffer, hstart, hend)
                            if length < 0:
                                # Malformed part: skip past this boundary and
                                # look for the next one.
                                del buffer[:hstart]
                                continue

                            jstart = hend + 4
                            jend = jstart + length
                            if len(buffer) < jend:
                                break  # JPEG body not fully received yet

                            jpeg = bytes(buffer[jstart:jend])
                            del buffer[:jend]
                            frame = cv2.imdecode(
                                np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                            if frame is not None:
                                with self._lock:
                                    self._frame = frame
                                    self._seq += 1

                        if len(buffer) > 2_000_000:      # runaway guard
                            del buffer[:-2]
            except Exception:
                # Timeout, connection reset, camera rebooted, ... just retry.
                pass

            if not self._stop.is_set():
                time.sleep(0.2)

    def read(self):
        """Return (sequence_number, frame_copy). seq stays unchanged until a
        new frame arrives, so the caller can tell fresh frames from repeats."""
        with self._lock:
            if self._frame is None:
                return 0, None
            return self._seq, self._frame.copy()

    def release(self):
        self._stop.set()


class ControlLink:
    """TCP link to the ESP32 control port, with automatic reconnect.

    A camera stream or an ESP32 reset must not kill the program, so a lost
    connection is reported once and retried in the background instead of
    raising ConnectionAbortedError / ConnectionResetError up the stack.
    """

    RECONNECT_DELAY = 1.0

    def __init__(self, ip, port):
        self.ip = ip
        self.port = port
        self.sock = None
        self._next_try = 0.0
        self.connect()

    def connect(self):
        self._drop(quiet=True)
        try:
            sock = socket.create_connection((self.ip, self.port), timeout=2.0)
            # Disable Nagle's algorithm so each motor command is sent immediately
            # rather than being delayed/coalesced (the ESP32 reads line-by-line).
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setblocking(False)
            self.sock = sock
            print(f"Control link up ({self.ip}:{self.port}).")
            return True
        except OSError as exc:
            print(f"Control link down ({exc}); retrying...")
            self._next_try = time.time() + self.RECONNECT_DELAY
            return False

    def _drop(self, quiet=False):
        if self.sock is not None:
            if not quiet:
                print("Control link lost; retrying...")
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        self._next_try = time.time() + self.RECONNECT_DELAY

    def keepalive(self):
        if self.sock is None and time.time() >= self._next_try:
            self.connect()

    def send(self, text):
        """Send one newline-terminated command; never raise."""
        if self.sock is None:
            return False
        try:
            self.sock.sendall(text.encode('utf-8'))
            return True
        except (BlockingIOError, InterruptedError):
            return True
        except OSError:
            self._drop()
            return False

    def drain(self):
        """Discard the PID debug lines the ESP32 writes back to us.

        Nobody used to read them, so the laptop's TCP receive buffer eventually
        filled and the ESP32's client.println() blocked. Never raises.
        """
        if self.sock is None:
            return False
        try:
            while True:
                if not self.sock.recv(4096):
                    self._drop()
                    return False
        except (BlockingIOError, InterruptedError):
            return True
        except OSError:
            self._drop()
            return False

    def close(self):
        self._drop(quiet=True)


def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


class PIDController:
    """PID loop that used to run on the ESP32, now running on the laptop.

    The ESP32 version accumulated the integral with no limit and used a hard-
    coded dt, so a brief loss of the tape let the integral wind up and drive the
    rover in a circle. This version measures real time, clamps the integral, and
    can be reset when the line disappears.
    """

    def __init__(self, kp=K_P, ki=K_I, kd=K_D, integral_limit=30.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.integral = 0.0
        self.last_error = 0.0
        self.last_time = None

    def update(self, error):
        now = time.time()
        if self.last_time is None:
            dt = PID_DT
        else:
            dt = now - self.last_time
            if dt <= 0.0:
                dt = PID_DT
        self.last_time = now

        # error integral with anti-windup clamping
        self.integral += self.ki * error * dt
        self.integral = max(-self.integral_limit,
                            min(self.integral_limit, self.integral))

        # error derivative (finite-difference approximation)
        derivative = self.kd * ((error - self.last_error) / dt)

        # output is the sum of the scaled P, I, D terms
        output = (self.kp * error) + self.integral + derivative

        self.last_error = error
        return output

    def reset(self):
        """Forget accumulated error; call this when the tape is lost."""
        self.integral = 0.0
        self.last_error = 0.0
        self.last_time = None


class StuckDetector:
    """Detects when the camera view stops changing, i.e. the rover is stuck.

    Consecutive frames are downsampled to grayscale and compared. If they stay
    nearly identical for several frames, the rover is assumed to be wedged and a
    brief full-speed pulse is requested to break it free.
    """

    def __init__(self, diff_threshold=STUCK_DIFF_THRESHOLD,
                 frames=STUCK_FRAMES, pulse_seconds=STUCK_PULSE_SECONDS,
                 cooldown_seconds=STUCK_COOLDOWN_SECONDS):
        self.diff_threshold = diff_threshold
        self.frames = frames
        self.pulse_seconds = pulse_seconds
        self.cooldown_seconds = cooldown_seconds
        self._prev_small = None
        self._similar = 0
        self._pulse_until = 0.0
        self._next_pulse_at = 0.0

    def update(self, frame_bgr):
        """Feed the latest (BGR) frame; returns True while a pulse is active."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (STUCK_DIFF_W, STUCK_DIFF_H),
                           interpolation=cv2.INTER_AREA)

        if self._prev_small is not None:
            a = small.astype(np.float32)
            b = self._prev_small.astype(np.float32)

            # Align the previous frame's brightness/gain to the current one so
            # the camera's auto-exposure settling (a global brightness shift,
            # especially right after startup) is not mistaken for motion. The
            # difference stays in 0-255 units, so STUCK_DIFF_THRESHOLD keeps its
            # meaning; only a real structural change (the scene actually moving)
            # now counts as "different".
            a_mean, a_std = a.mean(), a.std()
            b_mean, b_std = b.mean(), b.std()
            if a_std > 1.0 and b_std > 1.0:
                b = (b - b_mean) * (a_std / b_std) + a_mean

            diff = float(np.mean(np.abs(a - b)))
            if diff < self.diff_threshold:
                self._similar += 1
            else:
                self._similar = 0

            now = time.time()
            if self._similar >= self.frames and now >= self._next_pulse_at:
                self._pulse_until = now + self.pulse_seconds
                self._next_pulse_at = now + self.pulse_seconds + self.cooldown_seconds
                self._similar = 0
                print("Stuck detected - pulsing motors to break free.")

        self._prev_small = small
        return time.time() < self._pulse_until


def determine_direction(cte):
    """Map the cross-track error to a turn command, exactly as the ESP32 did."""
    if cte >= INFLECTION_POINT:
        return 'a'   # turn left
    if cte <= -INFLECTION_POINT:
        return 'd'   # turn right
    return 'w'       # go forward


def build_display(frame, mask):
    """Camera view and tape mask side by side in a single window."""
    mask_panel = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask_panel = cv2.copyMakeBorder(
        mask_panel, 0, 0, 6, 0, cv2.BORDER_CONSTANT, value=(0, 200, 255))
    cv2.putText(mask_panel, 'TAPE MASK', (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
    cv2.putText(mask_panel, 'TAPE MASK', (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
    return np.hstack([frame, mask_panel])


def follow_line(link):
    stream = MJPEGStream(line_follow_url)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass

    # Show the window immediately so it is visible even if the camera link is
    # still coming up (and so an early control-link loss cannot hide it).
    waiting = np.zeros((240, 480, 3), np.uint8)
    cv2.putText(waiting, "Waiting for camera stream...", (12, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imshow(WINDOW_NAME, waiting)
    cv2.waitKey(1)

    last_seq = 0
    last_frame_at = time.time()
    stop_sent = False
    window_ready = True      # the placeholder above already created the window
    pid = PIDController()    # PID state lives here now, not on the ESP32
    stuck = StuckDetector()  # watches for a wedged rover
    in_curve = False         # whether the hard curve turn is currently active

    try:
        while True:
            seq, frame = stream.read()

            # No new frame yet: keep the GUI alive and the control socket
            # drained instead of blocking inside cv2.read().
            if frame is None or seq == last_seq:
                link.keepalive()
                link.drain()
                if not stop_sent and time.time() - last_frame_at > STREAM_LOST_STOP:
                    print("No camera frames - sending STOP.")
                    link.send("STOP\n")
                    stop_sent = True
                    cv2.imshow(WINDOW_NAME, waiting)
                time.sleep(0.01)        # don't busy-spin while waiting for a frame
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or (window_ready and window_closed()):
                    link.send("STOP\n")
                    break
                continue

            last_seq = seq
            last_frame_at = time.time()
            stop_sent = False

            # Blur the frame to reduce noise
            frame = cv2.GaussianBlur(frame, (5, 5), 0)

            # Detect orange tape in HSV
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            gray_threshold = cv2.inRange(
                hsv_frame,
                low_orange,
                high_orange
            )

            # Fill small holes in detection
            gray_threshold = cv2.morphologyEx(gray_threshold, cv2.MORPH_CLOSE, HOLE_KERNEL)

            # Detect contours
            gray_threshold_contours, _ = cv2.findContours(
                gray_threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

            # Take the largest contour, but only if it is big enough to be tape.
            # This rejects the random specks that appear when there is no tape.
            if gray_threshold_contours:
                bestContour = max(gray_threshold_contours, key=cv2.contourArea)
                if cv2.contourArea(bestContour) < MIN_CONTOUR_AREA:
                    bestContour = None
            else:
                bestContour = None

            # Get frame center
            center_of_frame = np.array([frame.shape[1] / 2, frame.shape[0] / 2], int)

            try:
                if bestContour is not None:
                    # Fit a line to the tape contour (per-row centre, vectorized).
                    mask = np.zeros_like(gray_threshold)
                    cv2.drawContours(mask, [bestContour], -1, 255, -1)
                    valid = mask.any(axis=1)                     # rows that hit tape
                    left = np.argmax(mask, axis=1)               # leftmost tape pixel
                    right = (mask.shape[1] - 1
                             - np.argmax(mask[:, ::-1], axis=1))  # rightmost tape pixel
                    xs = ((left + right) / 2.0)[valid]
                    ys = np.where(valid)[0].astype(np.float64)

                    slope, intercept = np.polyfit(ys, xs, 1)

                    # Cross-track error at the lookahead row (near the bottom of
                    # the frame, the part of the tape closest to the rover).
                    y_ref = LOOKAHEAD_FRACTION * (frame.shape[0] - 1)
                    x_ref = y_ref * slope + intercept
                    offset_error = center_of_frame[0] - x_ref

                    # Angle error (slope relative to vertical), shown for
                    # diagnostics only; the lookahead CTE already accounts for it.
                    angle_error = slope

                    # Combined error
                    error = offset_error + angle_weight * angle_error

                    # Run the PID loop and build the motor command.
                    if ENABLE_CURVE:
                        # Hysteresis: enter curve mode when the line is curved or
                        # far off-centre, and stay in it (turning hard) until the
                        # tape is roughly centred again.
                        if not in_curve:
                            in_curve = (abs(angle_error) > CURVE_SLOPE_THRESHOLD
                                        or abs(error) > CURVE_ERROR_THRESHOLD)
                            if in_curve:
                                print("Curve triggered")
                        else:
                            in_curve = abs(error) > CURVE_CENTER_THRESHOLD
                    else:
                        in_curve = False

                    if in_curve:
                        # Hard turn in the correct direction until the tape is
                        # centred. Freeze the PID so its integral can't wind up.
                        pid.reset()
                        turn_dir = 1.0 if error > 0 else (-1.0 if error < 0 else 0.0)
                        steer = STEER_SIGN * turn_dir * TOP_SPEED
                        base = CURVE_SPEED
                    else:
                        # Positive error = tape to the LEFT, so turn left (slow
                        # the left wheels, speed up the right). STEER_SIGN flips
                        # this if the camera or motor wiring is mirrored.
                        speed_correction = pid.update(error)
                        steer = STEER_SIGN * speed_correction
                        base = BASE_SPEED

                    # If the camera has been static (rover wedged in sawdust),
                    # do a strong straight push to break free.
                    pulsing = stuck.update(frame)

                    if pulsing:
                        # Full straight push: ignore steering while stuck, so both
                        # wheels actually get above the sawdust threshold.
                        print("Stuck pulse active")
                        left_side_speed = right_side_speed = PUSH_SPEED
                        direction = 'w'
                    else:
                        left_side_speed = min(TOP_SPEED, max(MIN_SPEED, base - steer))
                        right_side_speed = min(TOP_SPEED, max(MIN_SPEED, base + steer))
                        direction = determine_direction(error)

                    pid_cmd = f"{left_side_speed:.2f},{right_side_speed:.2f},{direction}"

                    # Draw detected contour
                    status_text = "Line: FOUND - CURVE" if in_curve else "Line: FOUND"
                    if in_curve:
                        print("Line: FOUND-CURVE")
                    cv2.putText(frame, status_text, (0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    cv2.drawContours(frame, [bestContour], -1, (0, 255, 0), 2)

                    # Draw fitted line across image
                    y1 = 0
                    x1 = int(y1 * slope + intercept)
                    y2 = frame.shape[0] - 1
                    x2 = int(y2 * slope + intercept)
                    cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)

                    # Display errors
                    cv2.putText(frame, f"Offset error: {offset_error:.1f}  Angle error: {angle_error:.2f}", (0, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255))
                    cv2.putText(frame, f"Combined error: {error:.1f}", (0, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255))
                    #print(f"Offset error: {offset_error:.1f}, Angle error: {angle_error:.3f}, Combined error: {error:.1f}") #don't let it block real useful info
                    #print(f"  -> PID cmd: {pid_cmd}" + ("  [CURVE]" if curved else "") + ("  [PUSH]" if pulsing else ""))

                    link.send(pid_cmd + "\n")
                else:
                    cv2.putText(frame, "Line: NOT FOUND", (0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    link.send("STOP\n")
                    pid.reset()      # drop any accumulated error while the tape was lost
                    in_curve = False
            except Exception as e:
                print(f"Exception incurred: {e}")
                link.send("STOP\n")
                pid.reset()
                in_curve = False

            # Draw the x-axis median line and frame center
            cv2.circle(frame, (center_of_frame[0], center_of_frame[1]), 7, (255, 255, 255), -1)
            cv2.line(frame, (center_of_frame[0], 0), (center_of_frame[0], frame.shape[0]), (0, 255, 255), 2)

            # Display the camera view and the mask side by side
            cv2.imshow(WINDOW_NAME, build_display(frame, gray_threshold))
            window_ready = True
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or window_closed():
                link.send("STOP\n")
                break

            # If the ESP32 rebooted or dropped us, keep the camera running and
            # reconnect in the background instead of exiting.
            link.drain()
            link.keepalive()
    finally:
        stream.release()
        link.send("STOP\n")
        link.close()
        cv2.destroyAllWindows()


def main():
    time.sleep(5)
    # Connect to the line following ESP32 (retries itself if it is booting)
    control_link = ControlLink(LINE_FOLLOW_IP, TCP_PORT)

    # start following the line
    follow_line(control_link)


if __name__ == "__main__":
    main()

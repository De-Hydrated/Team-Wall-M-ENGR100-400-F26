import cv2
import os
import re
import urllib.request

# ESP32-CAM serves an MJPEG stream at this endpoint (same as follow_line.py).
ESP32_IP = '192.168.50.201'
STREAM_URL = 'http://' + ESP32_IP + '/stream'

# Drives the on-board flash LED (GPIO 4). Served by the custom firmware in
# pid_esp32/apphttpd.cpp on port 81 (a separate httpd instance so the blocking
# /stream handler can't starve it). `val` is PWM brightness: 0 = off, 255 = full.
CONTROL_URL = 'http://' + ESP32_IP + ':81/control'

# Directory where saved frames are written.
SAVE_DIR = 'saved_frames'

# Button geometry (drawn on top of the video window, not saved).
BUTTON_W, BUTTON_H = 180, 44
SAVE_BTN_POS = (10, 10)
LED_BTN_POS = (10, 60)

# Shared flags set by the mouse callback when a button is clicked.
save_pressed = False
led_pressed = False
led_on = False


def point_in_rect(x, y, pos):
    bx, by = pos
    return bx <= x <= bx + BUTTON_W and by <= y <= by + BUTTON_H


def on_mouse(event, x, y, flags, param):
    """Detect clicks inside either on-screen button."""
    global save_pressed, led_pressed
    if event == cv2.EVENT_LBUTTONDOWN:
        if point_in_rect(x, y, SAVE_BTN_POS):
            save_pressed = True
        elif point_in_rect(x, y, LED_BTN_POS):
            led_pressed = True


def draw_button(frame, pos, text):
    """Draw a button and its centered label onto the display frame."""
    bx, by = pos

    cv2.rectangle(frame, (bx, by), (bx + BUTTON_W, by + BUTTON_H), (0, 120, 255), -1)
    cv2.rectangle(frame, (bx, by), (bx + BUTTON_W, by + BUTTON_H), (0, 0, 0), 2)

    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    tx = bx + (BUTTON_W - text_size[0]) // 2
    ty = by + (BUTTON_H + text_size[1]) // 2
    cv2.putText(frame, text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def next_filename():
    """Return the next sequential Saved_frame_xx.jpg path, skipping gaps."""
    os.makedirs(SAVE_DIR, exist_ok=True)

    existing = []
    for name in os.listdir(SAVE_DIR):
        match = re.match(r'Saved_frame_(\d+)\.jpg$', name)
        if match:
            existing.append(int(match.group(1)))

    next_num = max(existing) + 1 if existing else 0
    return os.path.join(SAVE_DIR, 'Saved_frame_{:02d}.jpg'.format(next_num))


def save_frame(frame):
    """Write a clean (no overlay) frame to disk."""
    filename = next_filename()
    cv2.imwrite(filename, frame)
    print('Saved frame: ' + filename)


# urllib can route LAN IPs through the system proxy on some machines; disable it.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def set_led(on):
    """Turn the ESP32 flash LED on/off via the firmware control endpoint."""
    val = 255 if on else 0
    url = CONTROL_URL + '?var=flash&val=' + str(val)
    try:
        _opener.open(url, timeout=5).close()
        print('LED ' + ('on' if on else 'off'))
        return True
    except Exception as e:
        print('Failed to control LED: ' + str(e))
        return False


def main():
    global save_pressed, led_pressed, led_on

    print('Connecting to ESP32 camera at ' + STREAM_URL + ' ...')
    vid = cv2.VideoCapture(STREAM_URL)

    if not vid.isOpened():
        print('Failed to open the camera stream. Check the IP address and Wi-Fi.')
        return

    window_name = 'ESP32 Camera - Tape Sampling'
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        # Capture the current frame from the ESP32.
        ret, raw_frame = vid.read()
        if not ret:
            print("Couldn't read frame. Retrying...")
            continue

        # Draw buttons on a copy so they never appear in saved images.
        frame = raw_frame.copy()
        draw_button(frame, SAVE_BTN_POS, 'SAVE FRAME')
        draw_button(frame, LED_BTN_POS, 'LED: ON' if led_on else 'LED: OFF')

        # Handle button clicks using the clean frame.
        if save_pressed:
            save_frame(raw_frame)
            save_pressed = False

        if led_pressed:
            led_on = not led_on
            set_led(led_on)
            led_pressed = False

        cv2.imshow(window_name, frame)

        # 'q' quits, 's' also saves the current (clean) frame.
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            save_frame(raw_frame)

    vid.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

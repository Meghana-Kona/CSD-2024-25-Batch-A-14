import cv2
import numpy as np
import time
import datetime
import requests
import RPi.GPIO as GPIO
import sys
import lcd

sys.path.append("/home/pi/.local/lib/python3.9/site-packages")
from tflite_runtime.interpreter import Interpreter

print("Smart IOT enabled street light system")
lcd.display("Smart IOT enabled", "street light system")

# ==============================
# MANUAL TIME INPUT
# ==============================
print("\n⏰ SET WORKING TIME")
START_TIME = input("Enter ON time (HH:MM): ")
END_TIME   = input("Enter OFF time (HH:MM): ")

CONF_THRESHOLD = 0.60
MOTION_THRESHOLD = 7000

# ==============================
# THINGSPEAK
# ==============================
WRITE_API_KEY = "PWFY50VJULFQ8T6G"


# ==============================
# CLASS GROUPING
# ==============================
VEHICLE_CLASSES = [
    "ambulance", "auto", "bicycle", "bus", "fire_truck",
    "motorcycle", "tractor", "truck", "van", "car", "scooter"
]

HUMAN_CLASSES = ["humans"]

ANIMAL_CLASSES = [
    "cat", "cows", "dog", "elephant",
    "fox", "hen", "horse", "sheep"
]

OBJECT_CLASSES = [
    "ball", "camera", "cellphone", "lamp",
    "laptop", "scissor", "umbrella", "headphone"
]

# ==============================
# LOAD CLASS NAMES
# ==============================
with open("class_names.txt") as f:
    class_names = [x.strip().lower() for x in f]

# ==============================
# LOAD TFLITE MODEL
# ==============================
interpreter = Interpreter(model_path="street_detection_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
IMG_SIZE = input_details[0]['shape'][1:3]

# ==============================
# LED SETUP
# ==============================
LED_PINS = [5, 6, 13, 19, 26, 21]

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

pwms = []
for pin in LED_PINS:
    GPIO.setup(pin, GPIO.OUT)
    pwm = GPIO.PWM(pin, 300)
    pwm.start(0)
    pwms.append(pwm)

def set_leds(value):
    for pwm in pwms:
        pwm.ChangeDutyCycle(value)

# ==============================
# FAST CAMERA SETTINGS 🔥
# ==============================
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("\n📷 Fast Camera Running | Press Q to quit")

# ==============================
# MOTION SETUP
# ==============================
ret, prev_frame = cap.read()
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.GaussianBlur(prev_gray, (15, 15), 0)

# ==============================
# COUNTERS
# ==============================
vehicle_count = 0
human_count = 0
animal_count = 0

last_upload = time.time()
last_label = None
last_lcd_text = ""
display_label = "No Detection"

FRAME_SKIP = 2   # Faster inference
frame_count = 0

LED_HOLD_TIME = 10.0
last_led_time = 0
current_led_value = 10

def active_time():
    now = datetime.datetime.now().time()
    start = datetime.datetime.strptime(START_TIME, "%H:%M").time()
    end = datetime.datetime.strptime(END_TIME, "%H:%M").time()
    return start <= now <= end

# ==============================
# MAIN LOOP
# ==============================
while True:

    ret, frame = cap.read()
    if not ret:
        continue

    frame_count += 1

    # -------- LED HOLD --------
    if time.time() - last_led_time < LED_HOLD_TIME:
        set_leds(current_led_value)
    else:
        set_leds(10 if active_time() else 0)

    # -------- MOTION DETECTION --------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (15, 15), 0)

    frame_delta = cv2.absdiff(prev_gray, gray)
    thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
    motion_pixels = np.sum(thresh)
    prev_gray = gray.copy()

    motion_detected = motion_pixels > MOTION_THRESHOLD

    text = "No Detection"
    color = (0, 0, 255)

    # -------- FRAME SKIP --------
    if frame_count % FRAME_SKIP == 0 and motion_detected and active_time():

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)

        interpreter.set_tensor(input_details[0]['index'], img)
        interpreter.invoke()

        preds = interpreter.get_tensor(output_details[0]['index'])[0]
        idx = int(np.argmax(preds))
        conf = float(np.max(preds))
        label = class_names[idx]

        if conf > CONF_THRESHOLD:
            text = f"{label.upper()} ({conf:.2f})"
            color = (0, 255, 0)

            if label != last_label:
                if label in VEHICLE_CLASSES:
                    vehicle_count += 1
                    current_led_value = 100
                    display_label = "Vehicle Detected"
                    print("vehicle detected")

                elif label in HUMAN_CLASSES:
                    human_count += 1
                    current_led_value = 45
                    display_label = "Human Detected"
                    print("Human detected")

                elif label in ANIMAL_CLASSES:
                    animal_count += 1
                    current_led_value = 10
                    display_label = "Animal Detected"
                    print("Animal detected")

                elif label in OBJECT_CLASSES:
                    display_label = "Object Detected"
                    print("object detected")
                    current_led_value = 10

                last_led_time = time.time()
                last_label = label

    # -------- LCD UPDATE --------
    lcd_text = f"{display_label}|V:{vehicle_count} H:{human_count} A:{animal_count}"
    if lcd_text != last_lcd_text:
        lcd.display(
            display_label[:16],
            f"V:{vehicle_count} H:{human_count} A:{animal_count}"[:16]
        )
        last_lcd_text = lcd_text

    # -------- DISPLAY --------
 
    cv2.putText(frame, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.putText(frame, f"Vehicle: {vehicle_count}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.putText(frame, f"Human: {human_count}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.putText(frame, f"Animal: {animal_count}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("Smart Street Detection (TFLite)", frame)

    # -------- THINGSPEAK --------
    if time.time() - last_upload > 20:
        try:
            requests.get(
                f"https://api.thingspeak.com/update?api_key={WRITE_API_KEY}"
                f"&field1={vehicle_count}&field2={human_count}&field3={animal_count}",
                timeout=3
            )
            last_upload = time.time()
        except:
            pass

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# CLEANUP
# ==============================
cap.release()
cv2.destroyAllWindows()
set_leds(0)
GPIO.cleanup()
print("🛑 System stopped safely")

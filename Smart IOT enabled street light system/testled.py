import RPi.GPIO as GPIO
import time

PIN = 13
GPIO.setmode(GPIO.BCM)
GPIO.setup(PIN, GPIO.OUT)

while True:
    GPIO.output(PIN, 1)
    time.sleep(1)
    GPIO.output(PIN, 0)
    time.sleep(1)

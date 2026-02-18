import RPi.GPIO as GPIO
import time

# ==============================
# GPIO SETUP
# ==============================
LED_PIN = 13       # GPIO pin number
GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
GPIO.setup(LED_PIN, GPIO.OUT)

# PWM setup (1000Hz)
pwm = GPIO.PWM(LED_PIN, 1000)
pwm.start(0)

print("🔆 LED Brightness Test Started")

try:
    while True:
        print("Brightness: 100%")
        pwm.ChangeDutyCycle(100)
        time.sleep(2)

        print("Brightness: 80%")
        pwm.ChangeDutyCycle(80)
        time.sleep(2)

        print("Brightness: 50%")
        pwm.ChangeDutyCycle(50)
        time.sleep(2)

        print("Brightness: 20%")
        pwm.ChangeDutyCycle(20)
        time.sleep(2)

        print("LED OFF")
        pwm.ChangeDutyCycle(0)
        time.sleep(2)

except KeyboardInterrupt:
    print("\n🛑 Test stopped by user")

finally:
    pwm.stop()
    GPIO.cleanup()
    print("GPIO cleaned up")

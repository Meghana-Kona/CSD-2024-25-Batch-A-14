import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ==============================
# LOAD TRAINED MODEL
# ==============================
model = load_model("best_model.h5")

# LOAD CLASS NAMES
with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f]

IMG_SIZE = (224, 224)
CONF_THRESHOLD = 0.60   # you can change (0.5 – 0.8)

# ==============================
# OPEN CAMERA
# ==============================
cap = cv2.VideoCapture(0)
print("✅ Camera started. Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ==============================
    # PREPROCESS FRAME
    # ==============================
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # ==============================
    # PREDICTION
    # ==============================
    preds = model.predict(img, verbose=0)
    class_id = np.argmax(preds)
    confidence = float(np.max(preds))
    label = class_names[class_id]

    # ==============================
    # DISPLAY RESULT
    # ==============================
    if confidence > CONF_THRESHOLD:
        text = f"{label} ({confidence:.2f})"
        color = (0, 255, 0)
    else:
        text = "Uncertain"
        color = (0, 0, 255)

    cv2.rectangle(frame, (30, 30), (frame.shape[1]-30, frame.shape[0]-30), color, 3)
    cv2.putText(frame, text, (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("Live CNN Classification", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

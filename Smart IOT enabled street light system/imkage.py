import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model and class names
model = load_model("best_model.h5")

with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

IMG_SIZE = (224, 224)  # must match training size

def predict_single_image(image_path):
    # Load and preprocess image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, IMG_SIZE)

    # Normalize (check your training code: was it rescale=1./255 ?)
    img_array = img_resized.astype("float32") / 255.0  
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions)

    print("Raw Predictions:", predictions)
    print(f"Predicted Class: {class_names[predicted_class]}")
    print(f"Confidence: {confidence:.2f}")

    return class_names[predicted_class]

# Example usage
predict_single_image(r"Z:\2025-2026\Feb\Developments\TK205790\dataset\weed\weed (94).jpeg")

import tensorflow as tf

# ==============================
# PATHS
# ==============================
H5_MODEL_PATH = "best_model.h5"
TFLITE_MODEL_PATH = "street_detection_model.tflite"

# ==============================
# LOAD KERAS MODEL
# ==============================
model = tf.keras.models.load_model(H5_MODEL_PATH)

# ==============================
# CONVERTER
# ==============================
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# (Optional) Optimization for Raspberry Pi
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# ==============================
# CONVERT
# ==============================
tflite_model = converter.convert()

# ==============================
# SAVE TFLITE MODEL
# ==============================
with open(TFLITE_MODEL_PATH, "wb") as f:
    f.write(tflite_model)

print("✅ Conversion completed!")
print("📁 Saved as:", TFLITE_MODEL_PATH)

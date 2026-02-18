import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# ======================================================
# CONFIG
# ======================================================
DATASET_DIR = r"Z:\2025-2026\Feb\Developments\TK198943_Smart IOT enabled street light system\dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
VALID_EXTS = (".jpg", ".jpeg", ".png")

# ======================================================
# STEP 1: SAFE IMAGE SCAN (PIL VALIDATION)
# ======================================================
image_paths = []
labels = []

print("🔍 Scanning and validating images...")

for root, dirs, files in os.walk(DATASET_DIR):
    for file in files:
        if file.lower().endswith(VALID_EXTS):
            path = os.path.join(root, file)
            try:
                with Image.open(path) as img:
                    img.verify()   # verify image integrity
                image_paths.append(path)
                labels.append(os.path.basename(root))
            except Exception:
                print(f"❌ Skipped corrupted image: {path}")

print(f"✅ Valid images found: {len(image_paths)}")

# ======================================================
# LABEL ENCODING
# ======================================================
class_names = sorted(set(labels))
class_to_index = {name: idx for idx, name in enumerate(class_names)}
y = np.array([class_to_index[l] for l in labels])
NUM_CLASSES = len(class_names)

with open("class_names.txt", "w") as f:
    for name in class_names:
        f.write(name + "\n")

print("✅ Classes:", class_names)

# ======================================================
# TRAIN / VALID SPLIT
# ======================================================
X_train, X_val, y_train, y_val = train_test_split(
    image_paths,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================================================
# STEP 2: TENSORFLOW SAFE IMAGE LOADER
# ======================================================
def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    img.set_shape((IMG_SIZE[0], IMG_SIZE[1], 3))
    return img, tf.one_hot(label, NUM_CLASSES)

# ======================================================
# DATASETS + IGNORE ERRORS (FINAL SAFETY NET)
# ======================================================
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))

train_ds = (
    train_ds
    .map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    .apply(tf.data.experimental.ignore_errors())
    .shuffle(500)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (
    val_ds
    .map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    .apply(tf.data.experimental.ignore_errors())
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# ======================================================
# MODEL
# ======================================================
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(base_model.input, output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ======================================================
# TRAIN
# ======================================================
callbacks = [
    ModelCheckpoint("best_model.h5", monitor="val_accuracy", save_best_only=True),
    EarlyStopping(patience=6, restore_best_weights=True)
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ======================================================
# EVALUATION
# ======================================================
y_true, y_pred = [], []

for imgs, lbls in val_ds:
    preds = model.predict(imgs)
    y_true.extend(np.argmax(lbls.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

cm = confusion_matrix(y_true, y_pred)
report = classification_report(y_true, y_pred, target_names=class_names)

print("\n📊 CLASSIFICATION REPORT\n")
print(report)

# ======================================================
# CONFUSION MATRIX IMAGE
# ======================================================
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

# ======================================================
# PDF REPORT
# ======================================================
pdf = canvas.Canvas("Training_Report.pdf", pagesize=A4)
w, h = A4

pdf.setFont("Helvetica-Bold", 16)
pdf.drawString(50, h - 50, "CNN Training Report")

pdf.setFont("Helvetica", 11)
pdf.drawString(50, h - 90, "Model: MobileNetV2")
pdf.drawString(50, h - 110, f"Image Size: {IMG_SIZE}")
pdf.drawString(50, h - 130, f"Epochs: {EPOCHS}")
pdf.drawString(50, h - 150, f"Batch Size: {BATCH_SIZE}")
pdf.drawString(50, h - 170, f"Classes: {NUM_CLASSES}")
pdf.drawString(50, h - 190, f"Images Used: {len(image_paths)}")

text = pdf.beginText(50, h - 230)
text.setFont("Helvetica", 8)
for line in report.split("\n"):
    text.textLine(line)
pdf.drawText(text)

pdf.drawImage("confusion_matrix.png", 50, 40, width=450, height=350)

pdf.save()

print("\n✅ TRAINING COMPLETED SUCCESSFULLY")
print("✅ best_model.h5 saved")
print("✅ Training_Report.pdf generated")

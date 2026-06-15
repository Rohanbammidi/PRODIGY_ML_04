import os
import cv2
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_PATH  = "dataset/leapGestRecog"   # root folder containing subject dirs (01, 02, 03 ...)
IMG_SIZE   = 64
MAX_IMAGES = 500   # max images per gesture class (increase for better accuracy)
MODEL_DIR  = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# DISCOVER GESTURE CLASSES
# The dataset structure is:
#   DATA_PATH/
#     01/          ← subject
#       01_palm/   ← gesture class
#       02_l/
#       ...
#     02/
#       01_palm/
#       ...
#
# We collect gesture names from the FIRST subject folder
# so that label indices are consistent across all subjects.
# ─────────────────────────────────────────────
subject_dirs = sorted([
    d for d in os.listdir(DATA_PATH)
    if os.path.isdir(os.path.join(DATA_PATH, d))
])

first_subject_path = os.path.join(DATA_PATH, subject_dirs[0])
gesture_names = sorted([
    d for d in os.listdir(first_subject_path)
    if os.path.isdir(os.path.join(first_subject_path, d))
])

print(f"Found {len(subject_dirs)} subjects: {subject_dirs}")
print(f"Found {len(gesture_names)} gesture classes: {gesture_names}")

# ─────────────────────────────────────────────
# LOAD DATA
# Outer loop  → gesture class  (determines the label)
# Middle loop → subject folder (different people performing same gesture)
# Inner loop  → individual image files
# ─────────────────────────────────────────────
data   = []
labels = []

print("\nLoading images...")
for label, gesture in enumerate(gesture_names):
    count = 0  # reset per gesture class

    for subject in subject_dirs:
        gesture_path = os.path.join(DATA_PATH, subject, gesture)

        if not os.path.isdir(gesture_path):
            continue  # some subjects may be missing a gesture folder

        for img_file in sorted(os.listdir(gesture_path)):
            if count >= MAX_IMAGES:
                break

            img_path = os.path.join(gesture_path, img_file)
            image    = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if image is None:
                continue  # skip unreadable files

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
            data.append(image)
            labels.append(label)
            count += 1

        if count >= MAX_IMAGES:
            break

    print(f"  [{label:2d}] {gesture:<20s} → {count} images loaded")

# ─────────────────────────────────────────────
# PREPARE ARRAYS
# ─────────────────────────────────────────────
data   = np.array(data, dtype="float32").reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
labels = to_categorical(np.array(labels), num_classes=len(gesture_names))

print(f"\nDataset shape : {data.shape}")
print(f"Labels shape  : {labels.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42, stratify=labels
)
print(f"Train samples : {len(X_train)}  |  Test samples : {len(X_test)}")

# ─────────────────────────────────────────────
# BUILD MODEL
# ─────────────────────────────────────────────
model = Sequential([
    # Block 1
    Conv2D(32, (3, 3), activation="relu", padding="same",
           input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    # Block 2
    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    # Block 3
    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    # Classifier
    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(len(gesture_names), activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ─────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────
callbacks = [
    # Stop early if val_loss stops improving for 3 epochs
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
    # Always keep the best checkpoint on disk
    ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "gesture_model_best.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
]

history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
)

# ─────────────────────────────────────────────
# EVALUATE
# ─────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nFinal test accuracy : {acc * 100:.2f}%")
print(f"Final test loss     : {loss:.4f}")

# ─────────────────────────────────────────────
# SAVE — overwrite any previously bad model
# ─────────────────────────────────────────────
final_model_path = os.path.join(MODEL_DIR, "gesture_model.keras")
model.save(final_model_path)
print(f"\nModel saved  → {final_model_path}")

# Save training history
history_path = os.path.join(MODEL_DIR, "history.pkl")
with open(history_path, "wb") as f:
    pickle.dump(history.history, f)
print(f"History saved → {history_path}")

# Save class names so inference code knows which label = which gesture
labels_path = os.path.join(MODEL_DIR, "gesture_labels.pkl")
with open(labels_path, "wb") as f:
    pickle.dump(gesture_names, f)
print(f"Labels saved  → {labels_path}")

print("\nDone! All files saved in the 'model/' folder.")
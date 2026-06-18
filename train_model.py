import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ---------------- GPU SETUP ----------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("[INFO] GPU enabled")
# -------------------------------------------

DATASET_DIR = "Data"

labels = sorted(os.listdir(DATASET_DIR))
label_map = {label: idx for idx, label in enumerate(labels)}

X, y = [], []

for label in labels:
    data = np.load(os.path.join(DATASET_DIR, label, "data.npy"))
    X.extend(data)
    y.extend([label_map[label]] * len(data))

X = np.array(X, dtype=np.float32)
y = to_categorical(y)

# -------- FEATURE NORMALIZATION --------
mean = X.mean(axis=0)
std = X.std(axis=0) + 1e-6
X = (X - mean) / std

np.save("mean.npy", mean)
np.save("std.npy", std)
# --------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Sequential([
    Dense(768, activation='relu', input_shape=(126,)),
    BatchNormalization(),
    Dropout(0.45),

    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.40),

    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.30),

    Dense(128, activation='relu'),
    BatchNormalization(),

    Dense(len(labels), activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.0003),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

model.summary()

callbacks = [
    EarlyStopping(patience=15, restore_best_weights=True),
    ReduceLROnPlateau(patience=7, factor=0.5, min_lr=1e-5)
]

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=200,
    batch_size=64,
    callbacks=callbacks
)

model.save("isl_alphabet_model.h5")
print("[SUCCESS] High-accuracy model saved")

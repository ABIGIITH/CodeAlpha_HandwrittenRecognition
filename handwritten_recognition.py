"""
CodeAlpha ML Internship - Task 3: Handwritten Character Recognition
CNN on MNIST (digits, default) or EMNIST (letters).

Usage:
    python handwritten_recognition.py              # MNIST digits
    python handwritten_recognition.py --emnist     # EMNIST letters (needs tensorflow-datasets)

Requires: tensorflow, numpy, matplotlib, scikit-learn
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow.keras import callbacks, layers, models

parser = argparse.ArgumentParser()
parser.add_argument("--emnist", action="store_true", help="use EMNIST letters")
parser.add_argument("--epochs", type=int, default=15)
args = parser.parse_args()

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
tf.random.set_seed(42)

# ------------------------------------------------------------------ Data
if args.emnist:
    import tensorflow_datasets as tfds

    def to_arrays(split):
        ds = tfds.as_numpy(tfds.load("emnist/letters", split=split, batch_size=-1))
        imgs = ds["image"].transpose(0, 2, 1, 3)  # EMNIST images are transposed
        return imgs, ds["label"] - 1              # labels 1..26 -> 0..25

    x_train, y_train = to_arrays("train")
    x_test, y_test = to_arrays("test")
    class_names = [chr(ord("A") + i) for i in range(26)]
else:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train[..., None], x_test[..., None]
    class_names = [str(i) for i in range(10)]

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
num_classes = len(class_names)
print(f"Train: {x_train.shape}, Test: {x_test.shape}, Classes: {num_classes}")

# ----------------------------------------------------------------- Model
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation="softmax"),
])
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ----------------------------------------------------------------- Train
history = model.fit(
    x_train, y_train,
    validation_split=0.1,
    epochs=args.epochs,
    batch_size=128,
    callbacks=[
        callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
    ],
)

# -------------------------------------------------------------- Evaluate
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {acc:.4f}")

pred = np.argmax(model.predict(x_test), axis=1)
print(classification_report(y_test, pred, target_names=class_names))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(history.history["accuracy"], label="train")
ax[0].plot(history.history["val_accuracy"], label="val")
ax[0].set_title("Accuracy"); ax[0].legend()
ax[1].plot(history.history["loss"], label="train")
ax[1].plot(history.history["val_loss"], label="val")
ax[1].set_title("Loss"); ax[1].legend()
plt.tight_layout()
plt.savefig(f"{OUT}/training_curves.png", dpi=120)
plt.close()

fig, ax = plt.subplots(figsize=(9, 9))
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=class_names, ax=ax, cmap="Blues", colorbar=False
)
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrix.png", dpi=120)
plt.close()

wrong = np.where(pred != y_test)[0][:16]
fig, axes = plt.subplots(4, 4, figsize=(7, 7))
for a, i in zip(axes.ravel(), wrong):
    a.imshow(x_test[i].squeeze(), cmap="gray")
    a.set_title(f"true {class_names[y_test[i]]} / pred {class_names[pred[i]]}", fontsize=8)
    a.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT}/misclassified.png", dpi=120)
plt.close()

model.save(f"{OUT}/handwritten_cnn.keras")
print("Saved model and plots to ./outputs")

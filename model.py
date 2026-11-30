"""Train the grouped fracture classifier. Run prepare_data.py first."""
import csv

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers

from prepare_data import MANIFEST, ROOT
from xray_images import SIZE, pixels

CHECKPOINT = ROOT / "fracture_grouped.keras"


def representatives():
    with MANIFEST.open(newline="", encoding="utf-8") as file:
        return [r for r in csv.DictReader(file) if r["representative"] == "1" and r["split"] != "excluded"]


def arrays(rows):
    images = []
    for row in rows:
        with Image.open(ROOT / row["path"]) as image:
            images.append(pixels(image))
    return np.stack(images).astype("float32") / 255, np.array([r["label"] == "not_fractured" for r in rows], dtype="float32")


def train():
    tf.keras.utils.set_random_seed(421)
    rows = representatives()
    x, y = arrays([r for r in rows if r["split"] == "train"])
    validation = arrays([r for r in rows if r["split"] == "val"])
    network = [layers.Input((SIZE, SIZE, 1)), layers.RandomRotation(.035, fill_mode="constant"),
               layers.RandomTranslation(.04, .04, fill_mode="constant")]
    for width in (16, 32, 48):
        network.extend([layers.Conv2D(width, 5 if width == 16 else 3, strides=2, padding="same", use_bias=False),
                        layers.BatchNormalization(momentum=.85), layers.Activation("relu")])
    network.extend([layers.Conv2D(64, 3, padding="same", activation="relu", name="cam_features"),
                    layers.GlobalAveragePooling2D(), layers.Dropout(.2),
                    layers.Dense(1, name="normal_logit"), layers.Activation("sigmoid")])
    model = tf.keras.Sequential(network)
    model.compile(optimizer=tf.keras.optimizers.Adam(.001), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc")])
    weights = {i: len(y)/(2*np.sum(y==i)) for i in (0,1)}
    temp = CHECKPOINT.with_name("fracture_training.keras")
    callbacks = [tf.keras.callbacks.ModelCheckpoint(temp, monitor="val_loss", mode="min", save_best_only=True),
                 tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=10)]
    model.fit(x, y, validation_data=validation, batch_size=24, epochs=45, callbacks=callbacks,
              class_weight=weights, verbose=2)
    temp.replace(CHECKPOINT)


if __name__ == "__main__":
    train()

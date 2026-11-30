"""Evaluate one representative per test group and repeat the paired marker audit."""
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from gradcam import preprocess
from model import CHECKPOINT, ROOT, representatives

# Visually inspected marker and background control boxes on 114x114 previews.
# Coordinates are x, y, width, height, control_x, control_y.
CHECKS = [
    ("fractured", "90-rotated2-rotated1-rotated3.jpg", (69,16,21,15,69,36)),
    ("fractured", "5-rotated2 - Copy.jpg", (9,63,15,16,9,84)),
    ("fractured", "2-rotated1-rotated2 - Copy.jpg", (81,72,16,20,81,45)),
    ("fractured", "90-rotated1-rotated3-rotated3.jpg", (89,48,18,18,85,73)),
    ("fractured", "89-rotated2-rotated1-rotated3.jpg", (93,32,20,12,93,53)),
    ("not_fractured", "18-rotated1-rotated1-rotated2-rotated1.jpg", (0,64,12,15,0,44)),
    ("not_fractured", "10-rotated3-rotated3-rotated1.jpg", (99,52,15,15,96,72)),
    ("not_fractured", "39-rotated1-rotated2.jpg", (100,46,14,28,79,46)),
    ("not_fractured", "32-rotated2-rotated2.jpg", (68,77,14,11,70,92)),
]


def old_input(image):
    return np.asarray(image.convert("RGB").resize((128,128)))[None].astype("float32") / 255


def scores(model, prepare, images):
    return 1 - model(np.concatenate([prepare(im) for im in images]), training=False).numpy()[:,0]


def marker_audit(model, prepare):
    changes = []
    flips = 0
    for label, name, (x,y,w,h,cx,cy) in CHECKS:
        with Image.open(ROOT / "dataset/test" / label / name) as im:
            original = im.convert("RGB").resize((456,456))
        variants = [original]
        for left, top in ((x,y), (cx,cy)):
            mask = np.zeros((456,456), np.uint8)
            mask[4*top:4*(top+h),4*left:4*(left+w)] = 255
            variants.append(Image.fromarray(cv2.inpaint(np.asarray(original), mask, 4, cv2.INPAINT_TELEA)))
        p = scores(model, prepare, variants)
        changes.append(np.abs(p[1:] - p[0]))
        flips += int((p[1] >= .5) != (p[0] >= .5))
    print("Mean absolute score changes (marker, control), marker flips:", np.mean(changes,axis=0), flips)


def evaluate():
    test = [r for r in representatives() if r["split"] == "test"]
    old = tf.keras.models.load_model(ROOT / "fracture_model.h5", compile=False)
    new = tf.keras.models.load_model(CHECKPOINT, compile=False)
    for model, prepare, rows in ((new, preprocess, test), (old, old_input, [r for r in test if r["old_train"]=="0"])):
        matrix = np.zeros((2,2), int)
        for row in rows:
            with Image.open(ROOT / row["path"]) as im:
                normal = scores(model, prepare, [im])[0] < .5
            matrix[int(row["label"]=="not_fractured"),int(normal)] += 1
        print("Actual rows, predicted columns (fractured, normal):", matrix)
        marker_audit(model, prepare)


if __name__ == "__main__":
    evaluate()

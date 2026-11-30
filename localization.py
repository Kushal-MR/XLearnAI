"""Image geometry and inference for the FracAtlas segmentation experiment."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIZE = 224
GRID = 56
WEIGHTS = Path(__file__).with_name("fracture_locator.keras")


def geometry(width, height):
    scale = SIZE / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    return (SIZE-w)//2, (SIZE-h)//2, w, h


def letterbox(image):
    x, y, w, h = geometry(*image.size)
    result = np.zeros((SIZE, SIZE, 1), np.uint8)
    result[y:y+h, x:x+w, 0] = np.asarray(image.convert("L").resize((w,h), Image.Resampling.BILINEAR))
    return result


def mask_at_size(field, size):
    x, y, w, h = geometry(*size)
    square = cv2.resize(field.astype("float32"), (SIZE,SIZE), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(square[y:y+h,x:x+w], size, interpolation=cv2.INTER_LINEAR)


def region_mask(scores, threshold):
    binary = (scores >= threshold).astype("uint8")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 3
    return keep[labels]


def locate(model, image):
    field = model(letterbox(image)[None], training=False).numpy()[0,:,:,0]
    region = region_mask(field, 0.)
    if not region.any():
        return None
    mask = mask_at_size(region, image.size) >= .5
    if not mask.any():
        return None
    base = np.asarray(image.convert("RGB")).copy()
    base[mask] = (.68 * base[mask] + .32 * np.array([255, 156, 32])).astype("uint8")
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(base, contours, -1, (255,173,47), max(1,round(max(image.size)/550)))
    return Image.fromarray(base)

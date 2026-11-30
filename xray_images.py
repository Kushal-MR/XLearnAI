"""Shared grayscale input and conservative background-marker removal."""
import cv2
import numpy as np
from PIL import Image

SIZE = 128


def clean_image(image):
    gray = np.asarray(image.convert("L").resize((320, 320), Image.Resampling.BILINEAR))
    # Find compact bright strokes on the dark margins. Protect structures
    # connected to a broad bright region, including bone near an image edge.
    background = cv2.medianBlur(gray, 49)
    strokes = ((gray.astype("int16") - background > 25) & (background < 85)).astype("uint8")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes)
    mask = np.zeros_like(gray)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if min(x, y, 320-x-w, 320-y-h) > 86:
            continue
        if not (4 <= area <= 1200 and 2 <= w <= 65 and 2 <= h <= 65):
            continue
        nearby = background[max(0,y-5):y+h+5, max(0,x-5):x+w+5]
        if np.percentile(nearby, 95) < 85:
            mask[labels == i] = 255
    if mask.any():
        gray = cv2.inpaint(gray, cv2.dilate(mask, np.ones((5,5), np.uint8)), 3, cv2.INPAINT_TELEA)
    return Image.fromarray(gray)


def pixels(image):
    return np.asarray(clean_image(image).resize((SIZE, SIZE), Image.Resampling.BILINEAR))[..., None]

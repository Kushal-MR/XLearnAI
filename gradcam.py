"""Fracture-specific Grad-CAM for the grouped grayscale classifier."""
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from xray_images import pixels


def preprocess(image):
    return pixels(image)[None].astype("float32") / 255


def make_gradcam(model, batch):
    features = model.get_layer("cam_features")
    output = model.get_layer("normal_logit")
    x = tf.convert_to_tensor(batch)
    with tf.GradientTape() as tape:
        for layer in model.layers:
            x = layer(x, training=False)
            if layer is features:
                feats = x
                tape.watch(feats)
            if layer is output:
                break
        normal_logit = x
        fracture_logit = -normal_logit[:, 0]
    grads = tape.gradient(fracture_logit, feats)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(feats * weights, axis=-1))[0].numpy()
    peak = cam.max()
    if peak > 0:
        cam /= peak
    return cam, float(tf.sigmoid(normal_logit)[0, 0])


def _jet(v):
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def overlay_heatmap(pil_img, cam, strength=0.8, threshold=0.2):
    """Blend the heatmap onto the image. Areas below `threshold` stay untouched;
    above it the colour fades in, up to `strength` opacity (0-1)."""
    base = pil_img.convert("RGB")
    w, h = base.size
    resample = getattr(Image, "Resampling", Image).BICUBIC
    cam_img = Image.fromarray((cam * 255).astype("uint8")).resize((w, h), resample)
    c = np.asarray(cam_img, dtype="float32") / 255.0
    heat = _jet(c) * 255.0
    a = (np.clip((c - threshold) / (1.0 - threshold), 0, 1) * strength)[..., None]
    out = np.asarray(base, dtype="float32") * (1 - a) + heat * a
    return Image.fromarray(out.clip(0, 255).astype("uint8"))


def explain(model, pil_img):
    cam, prob = make_gradcam(model, preprocess(pil_img))
    return prob, cam


def fracture_probability(prob):
    return 1.0 - prob

def assess_views(model, pil_img):
    """Report disagreement across the original, two rotations and their reflections."""
    batch = preprocess(pil_img)
    cam, normal = make_gradcam(model, batch)
    image = batch[0, :, :, 0]
    h, w = image.shape
    views = [image[:, ::-1]]
    for angle in (-20, 20):
        transform = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1)
        rotated = cv2.warpAffine(image, transform, (w, h))
        views.extend([rotated, rotated[:, ::-1]])
    other = model(np.stack(views)[..., None], training=False).numpy()[:, 0]
    scores = np.r_[1-normal, 1-other]
    if np.all(scores >= .5):
        result = "Fracture suspected"
    elif np.all(scores < .5):
        result = "No fracture detected by the classifier"
    else:
        result = "Inconclusive — predictions differ across views"
    return normal, cam, result, (float(scores.min()), float(scores.max()))

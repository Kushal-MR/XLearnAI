"""
verify_gradcam.py - check that the Grad-CAM heatmaps are trustworthy.

Works with the grouped grayscale classifier (fracture_grouped.keras) and the
fracture-specific Grad-CAM in gradcam.py. Uses held-out test images only
(split == "test", one representative per patient group, from grouped_images.csv).

Run from the XLearnAI folder:
    python verify_gradcam.py             # 8 fractured + 8 normal images
    python verify_gradcam.py --n 20      # more images per class

Writes gradcam_check/grid.png (original | heatmap per image) and prints:

1. Predictions     - fracture score per image and whether the AI was right.
2. Deletion test   - blur out the 10% of the model input that the heatmap marks as
                     most important, and separately the same-shaped patch moved to a
                     random place. If the heatmap is faithful, hiding the hot area
                     lowers the fracture score (logit) much more than the random patch.
3. Sanity checks   - re-randomise learned weights and recompute the maps; a real
                     explanation must change when the model changes.
                     a) last conv layer ("cam_features") re-randomised: should drop well
                        below 1 (maps depend on the learned features).
                     b) final layer only: on this model the maps stay fairly similar,
                        because Grad-CAM here mostly follows which features fire, not
                        how the final layer weighs them. Reported for transparency.
"""
import argparse
import csv
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
from tensorflow.keras.models import load_model

import gradcam

HERE = os.path.dirname(os.path.abspath(__file__))


def held_out_images(n, seed):
    rows = list(csv.DictReader(open(os.path.join(HERE, "grouped_images.csv"), newline="")))
    rng = random.Random(seed)
    picked = []
    for label in ("fractured", "not_fractured"):
        pool = [r["path"] for r in rows
                if r["split"] == "test" and r["representative"] == "1" and r["label"] == label
                and os.path.exists(os.path.join(HERE, r["path"]))]
        picked += [(p, label) for p in rng.sample(pool, min(n, len(pool)))]
    return picked


def fracture_logit(model, batch):
    """Raw fracture score before the sigmoid (does not saturate at 0/100%)."""
    x = tf.convert_to_tensor(batch)
    for layer in model.layers:
        x = layer(x, training=False)
        if layer.name == "normal_logit":
            return float(-x[0, 0])
    raise ValueError("model has no 'normal_logit' layer")


def cam_at_input(cam, size):
    img = Image.fromarray((cam * 255).astype("uint8")).resize(size, Image.Resampling.BICUBIC)
    return np.asarray(img, dtype="float32") / 255.0


def deletion(model, batch, cam, rng, frac=0.10):
    x = batch[0, :, :, 0]
    h, w = x.shape
    c = cam_at_input(cam, (w, h))
    k = int(frac * c.size)
    hot = np.zeros(c.size, bool)
    hot[np.argsort(c.ravel())[-k:]] = True
    hot = hot.reshape(h, w)
    rnd = np.roll(hot, (int(rng.integers(h // 4, 3 * h // 4)), int(rng.integers(w // 4, 3 * w // 4))), (0, 1))

    blurred = cv2.GaussianBlur(x, (0, 0), 6)

    def hidden(mask):
        # Fill with a blurred copy, not flat grey: a grey square adds sharp edges,
        # which themselves look "fracture-like" to the model and spoil the test.
        y = x.copy()
        y[mask] = blurred[mask]
        return y[None, :, :, None]

    return fracture_logit(model, batch), fracture_logit(model, hidden(hot)), fracture_logit(model, hidden(rnd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="images per class")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    model = load_model(os.path.join(HERE, "fracture_grouped.keras"), compile=False)
    items = held_out_images(args.n, args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = os.path.join(HERE, "gradcam_check")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n1) Predictions and 2) deletion test on {len(items)} held-out images")
    print(f"{'image':40} {'true':13} {'P(frac)':>7} {'right':>5}  {'score':>6} {'hot-hid':>7} {'rnd-hid':>7}")
    tiles, cams, batches, hot_drops, rnd_drops, correct = [], [], [], [], [], 0
    T = 220
    for path, label in items:
        img = Image.open(os.path.join(HERE, path)).convert("RGB")
        batch = gradcam.preprocess(img)
        cam, p_normal = gradcam.make_gradcam(model, batch)
        p_frac = gradcam.fracture_probability(p_normal)
        right = (p_frac >= 0.5) == (label == "fractured")
        correct += right
        cams.append(cam); batches.append(batch)

        if p_frac >= 0.5:
            base, hot, rnd = deletion(model, batch, cam, rng)
            hot_drops.append(base - hot); rnd_drops.append(base - rnd)
            extra = f"{base:6.1f} {hot:7.1f} {rnd:7.1f}"
        else:
            extra = f"{'-':>6} {'-':>7} {'-':>7}"
        print(f"{os.path.basename(path)[:40]:40} {label:13} {p_frac:7.2f} {'yes' if right else 'NO':>5}  {extra}")

        tile = Image.new("RGB", (2 * T, T + 22), "white")
        tile.paste(img.resize((T, T)), (0, 22))
        tile.paste(gradcam.overlay_heatmap(img, cam, 0.8).resize((T, T)), (T, 22))
        ImageDraw.Draw(tile).text((4, 5), f"{label}  P(frac)={p_frac:.2f}  {'OK' if right else 'WRONG'}", fill="black")
        tiles.append(tile)

    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (cols * (2 * T + 10), rows * (T + 32)), "#777")
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * (2 * T + 10), (i // cols) * (T + 32)))
    grid.save(os.path.join(out_dir, "grid.png"))

    print(f"\nAccuracy on these {len(items)} images: {correct}/{len(items)}")
    if hot_drops:
        h, r = np.mean(hot_drops), np.mean(rnd_drops)
        print(f"Average drop in fracture score: hiding HOT area = {h:.2f}, hiding RANDOM same-size area = {r:.2f}")
        print("   -> PASS: the heatmap points at what the AI actually uses" if h > 1.5 * max(r, 0.1)
              else "   -> WEAK: the heatmap is not clearly better than a random area")

    if hot_drops:
        wins = sum(a > b for a, b in zip(hot_drops, rnd_drops))
        print(f"   hot area mattered more than the random patch in {wins}/{len(hot_drops)} images")

    def similarity_after(layer_name):
        layer = model.get_layer(layer_name)
        kernel = layer.kernel
        original = kernel.numpy()
        kernel.assign(np.random.default_rng(0).normal(0, original.std(), original.shape).astype(original.dtype))
        sims = []
        for batch, cam in zip(batches, cams):
            cam2, _ = gradcam.make_gradcam(model, batch)
            if cam.std() > 0 and cam2.std() > 0:
                sims.append(np.corrcoef(cam.ravel(), cam2.ravel())[0, 1])
        kernel.assign(original)
        return float(np.mean(sims))

    conv_sim = similarity_after("cam_features")
    head_sim = similarity_after("normal_logit")
    print("\n3) Sanity checks (similarity of maps after re-randomising weights; 1 = unchanged)")
    print(f"   a) last conv layer re-randomised: {conv_sim:.2f}  "
          + ("-> PASS: maps depend on the learned features" if conv_sim < 0.5 else "-> WEAK"))
    print(f"   b) final layer only re-randomised: {head_sim:.2f}  "
          "(high on this model: maps mostly follow which features fire)")
    print(f"\nSaved {os.path.join(out_dir, 'grid.png')}")


if __name__ == "__main__":
    main()

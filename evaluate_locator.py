"""Compare the deployed locator and classifier Grad-CAM on the same FracAtlas scans."""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from fracatlas_data import load_splits
from gradcam import explain
from localization import GRID, SIZE, WEIGHTS, geometry
from train_locator import metrics


def compare(archive):
    _, _, (images, masks, names) = load_splits(archive, with_names=True)
    locator = tf.keras.models.load_model(WEIGHTS, compile=False)
    margins = locator.predict(images, batch_size=12, verbose=0)
    classifier = tf.keras.models.load_model(WEIGHTS.with_name("fracture_grouped.keras"),compile=False)
    fields = []
    with zipfile.ZipFile(archive) as z:
        files = {Path(n).name:n for n in z.namelist() if "/images/" in n}
        for name in names:
            with Image.open(io.BytesIO(z.read(files[name]))) as im:
                _, cam = explain(classifier, im)
                x,y,w,h = geometry(*im.size)
            square = np.zeros((SIZE,SIZE),np.float32)
            square[y:y+h,x:x+w] = cv2.resize(cam,(w,h))
            fields.append(cv2.resize(square,(GRID,GRID),interpolation=cv2.INTER_AREA))
    fields = np.stack(fields)
    # Exclude recognized FracAtlas identifiers in the classifier's training groups.
    with WEIGHTS.with_name("grouped_images.csv").open(newline="") as stream:
        known = {Path(r["path"]).name for r in csv.DictReader(stream) if r["split"]=="train"}
    novel = np.array([n not in known for n in names])
    print("Test scans excluding known classifier training filenames:", int(novel.sum()))
    for label,field,threshold in [("locator",margins,0.),("Grad-CAM",fields,.2)]:
        maps = field[novel].reshape(-1,GRID*GRID)
        truth = masks[novel].reshape(-1,GRID*GRID)
        strongest = truth[np.arange(len(maps)),maps.argmax(axis=1)]
        print(label,metrics(field[novel],masks[novel],threshold),
              "peak inside a fracture",int(strongest.sum()),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    compare(parser.parse_args().archive)

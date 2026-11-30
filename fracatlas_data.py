"""Read the original FracAtlas JPGs and COCO polygons directly from the ZIP."""
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from localization import GRID, SIZE, geometry, letterbox


def load_splits(archive, with_names=False):
    splits = {key: [] for key in ("train","val","test")}
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        coco = json.loads(z.read(next(n for n in names if n.endswith("/COCO_fracture_masks.json"))))
        rows = csv.DictReader(io.StringIO(z.read(next(n for n in names if n.endswith("/dataset.csv"))).decode("utf-8-sig")))
        files = {Path(n).name:n for n in names if "/images/" in n and n.lower().endswith(".jpg")}
        records = {info["file_name"]:info for info in coco["images"]}
        polygons = defaultdict(list)
        for a in coco["annotations"]:
            polygons[a["image_id"]].extend(a["segmentation"])
        seen = set()
        for row in rows:
            name = row["image_id"]
            block = int(Path(name).stem[3:]) // 12
            bucket = int.from_bytes(hashlib.sha256(f"87/{block}".encode()).digest()[:4],"big") % 100
            split = "train" if bucket < 70 else "val" if bucket < 85 else "test"
            info = records.get(name)
            outlines = polygons.get(info["id"], []) if info else []
            if bool(outlines) != bool(int(row["fractured"])):
                continue
            # Sample train negatives only. Validation and test retain natural prevalence.
            if split=="train" and not outlines and hashlib.sha256(name.encode()).digest()[0] >= 52:
                continue
            try:
                with Image.open(io.BytesIO(z.read(files[name]))) as im:
                    pixels = letterbox(im)
                    x,y,w,h = geometry(*im.size)
            except OSError:
                print('Skipping unreadable image', name, flush=True)
                continue
            digest = hashlib.sha256(pixels.tobytes()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            mask = np.zeros((SIZE,SIZE),np.uint8)
            for outline in outlines:
                points = np.array(outline).reshape(-1,2)
                points = points * [w/info["width"], h/info["height"]] + [x,y]
                cv2.fillPoly(mask,[points.round().astype("int32")],1)
            target = mask.reshape(GRID,SIZE//GRID,GRID,SIZE//GRID).max(axis=(1,3))
            splits[split].append((pixels,target[...,None],name))
    result = []
    for key,items in splits.items():
        images,masks,names = zip(*items)
        print(key, len(items), "fractured",sum(m.any() for m in masks),flush=True)
        pair = (np.stack(images), np.stack(masks))
        result.append((*pair,names) if with_names else pair)
    return result

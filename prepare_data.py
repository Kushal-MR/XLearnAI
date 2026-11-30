"""Build a deterministic source-grouped manifest without changing original images."""
import csv
import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "grouped_images.csv"


def build_manifest():
    files = sorted(p for p in (ROOT / "dataset").glob("*/*/*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    parents = list(range(len(files)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        parents[root(i)] = root(j)

    sources, exact = {}, {}
    hashes = defaultdict(list)
    invalid = set()
    for i, path in enumerate(files):
        name = re.sub(r"(?:-rotated\d+| - copy(?: \(\d+\))?)+$", "", path.stem.lower())
        source = (path.parent.name, name)
        join(i, sources.setdefault(source, i))
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in exact:
            j = exact[digest]
            join(i, j)
            if j in invalid:
                invalid.add(i)
            continue
        exact[digest] = i
        try:
            with Image.open(path) as img:
                thumb = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.BILINEAR))
        except (OSError, ValueError):
            invalid.add(i)
            continue
        low = cv2.dct(thumb.astype("float32"))[:8, :8].flatten()[1:]
        fingerprint = int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")
        # Four equal hash bands guarantee a candidate for Hamming distance <= 3.
        for band in range(4):
            key = (band, (fingerprint >> (16 * band)) & 65535)
            for other, j in hashes[key]:
                if (fingerprint ^ other).bit_count() <= 3:
                    join(i, j)
            hashes[key].append((fingerprint, i))
    groups = defaultdict(list)
    for i in range(len(files)):
        groups[root(i)].append(i)
    by_label = defaultdict(list)
    assignments = {}
    for g, members in groups.items():
        labels = {files[i].parent.name for i in members}
        if len(labels) != 1 or all(i in invalid for i in members):
            assignments[g] = "excluded"
        else:
            by_label[labels.pop()].append(g)
    rng = random.Random(421)
    for group_ids in by_label.values():
        rng.shuffle(group_ids)
        n = round(len(group_ids) * .15)
        for k, g in enumerate(group_ids):
            assignments[g] = "test" if k < n else "val" if k < 2*n else "train"
    with MANIFEST.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["path","label","group","split","representative","old_train"])
        for g, members in groups.items():
            good = [i for i in members if i not in invalid]
            best = min(good, key=lambda i: (files[i].stem.lower().count("rotated"), len(files[i].stem), i), default=None)
            seen = any(files[i].parents[1].name == "train" for i in members)
            for i in members:
                writer.writerow([files[i].relative_to(ROOT).as_posix(),files[i].parent.name,g,assignments[g],int(i==best),int(seen)])
    print({label:len(gs) for label,gs in by_label.items()}, "unreadable files", len(invalid))


if __name__ == "__main__":
    build_manifest()

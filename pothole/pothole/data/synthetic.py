"""Tiny synthetic road dataset (for --smoke and tests): asphalt + lane lines + dark 'potholes'."""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def road_image(w: int, h: int, rng: random.Random, n_holes: int) -> tuple[Image.Image, list[tuple]]:
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    base = rng.randint(85, 125)
    arr = np.clip(nrng.normal(base, 12, (h, w, 3)), 0, 255).astype(np.uint8)
    arr[: int(h * 0.35)] = np.array([150, 185, 225], np.uint8)  # sky
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    for k in range(4):  # dashed centre line
        y0 = int(h * (0.4 + 0.15 * k))
        d.rectangle((w // 2 - 3, y0, w // 2 + 3, y0 + int(h * 0.07)), fill=(235, 235, 235))
    boxes = []
    for _ in range(n_holes):
        bw = rng.randint(max(12, w // 14), max(14, w // 5))
        bh = max(8, int(bw * rng.uniform(0.35, 0.7)))
        x = rng.randint(0, w - bw - 1)
        y = rng.randint(int(h * 0.45), h - bh - 1)
        d.ellipse((x, y, x + bw, y + bh), fill=(rng.randint(25, 45), rng.randint(22, 38), rng.randint(18, 30)),
                  outline=(60, 55, 50), width=2)
        boxes.append((x, y, bw, bh))  # pixel, top-left
    return img.filter(ImageFilter.GaussianBlur(0.6)), boxes


def make_yolo_source(root: Path, n: int = 12, seed: int = 0, size=(320, 240), corrupt: bool = True) -> Path:
    """<root>/synth/{train,valid}/{images,labels}; ~25 % negatives; one orphan label; one truncated image."""
    rng = random.Random(seed)
    for i in range(n):
        split = "train" if i % 4 else "valid"
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        holes = 0 if i % 4 == 3 else rng.randint(1, 3)
        w, h = (1600, 1200) if i == 0 else size
        img, boxes = road_image(w, h, rng, holes)
        img.save(root / split / "images" / f"{1000 + i}.jpg", quality=90)
        with open(root / split / "labels" / f"{1000 + i}.txt", "w") as f:
            for x, y, bw, bh in boxes:
                f.write(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n")
    (root / "train" / "labels" / "9999.txt").write_text("0 0.5 0.5 0.1 0.1\n")  # orphan
    if corrupt:
        good = (root / "train" / "images" / "1001.jpg").read_bytes()
        (root / "train" / "images" / "1099.jpg").write_bytes(good[: len(good) // 3])  # truncated
        (root / "train" / "labels" / "1099.txt").write_text("0 0.5 0.7 0.1 0.1\n")
    (root / "data.yaml").write_text("names: ['pothole']\nnc: 1\n")
    return root


def make_nienaber_source(root: Path, n_pos: int = 6, n_neg: int = 4, seed: int = 1, size=(368, 276)) -> Path:
    """Mimics the Kaggle SA layout: Train data/{Positive,Negative} data/*.JPG + train_df.csv (x,y,w,h top-left)."""
    rng = random.Random(seed)
    base = root / "Dataset 1 (Simplex)" / "Dataset 1 (Simplex)" / "Train data"
    (base / "Positive data").mkdir(parents=True, exist_ok=True)
    (base / "Negative data").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n_pos):
        img, boxes = road_image(*size, rng, rng.randint(1, 3))
        name = f"G00{10000 + i * 7}"
        img.save(base / "Positive data" / f"{name}.JPG", quality=90)
        for b in boxes:
            rows.append([name, len(boxes), *b])
    for i in range(n_neg):
        img, _ = road_image(*size, rng, 0)
        img.save(base / "Negative data" / f"G00{20000 + i * 7}.JPG", quality=90)
    # a positive image without annotation (must be rejected) and an annotation without image
    road_image(*size, rng, 1)[0].save(base / "Positive data" / "G0019999.JPG")
    rows.append(["G0077777", 1, 10, 150, 30, 20])
    with open(root / "train_df.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "num_potholes", "x", "y", "w", "h"])
        w.writerows(rows)
    return root

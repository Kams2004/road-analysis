"""Tiny synthetic data for the smoke run and the tests - same file formats as the real sources:

  Open Images layout  <root>/oi/csv/{class-descriptions-boxable.csv, <subset>-annotations-bbox.csv}
                      <root>/oi/<subset>/<image_id>.jpg       (served by a local HTTP server in the smoke run)
  GTSRB archives      <root>/gtsrb/{GTSRB_Final_Training_Images.zip, GTSRB_Final_Test_Images.zip,
                      GTSRB_Final_Test_GT.zip}  (GT-xxxxx.csv with Roi.X1..ClassId, ';' separated, .ppm images)
Street scenes contain signs (speed limit, stop, warning triangle, keep left/right), traffic lights and negative
objects (person, motorcycle, plate, tree, street light) that must NOT be detected as signs.
"""
from __future__ import annotations

import csv
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MIDS = {"Traffic sign": "/m/01mqdt", "Traffic light": "/m/015qff", "Stop sign": "/m/02pv19", "Person": "/m/01g317",
        "Motorcycle": "/m/04_sv", "Car": "/m/0k4j", "Truck": "/m/07r04", "Bus": "/m/01bjv",
        "Vehicle registration plate": "/m/01jfm_", "Billboard": "/m/01knjb", "Tree": "/m/07j7r",
        "Street light": "/m/033rq4", "Accordion": "/m/0mkg"}
BBOX_HEADER = ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax", "IsOccluded",
               "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside"]


# ============================================================================ drawing
def draw_sign(d: ImageDraw.ImageDraw, kind: str, x: int, y: int, s: int) -> None:
    """Draw a sign of size s x s with top-left (x, y)."""
    if kind == "speed":
        d.ellipse((x, y, x + s, y + s), fill=(255, 255, 255), outline=(210, 20, 20), width=max(2, s // 7))
        d.text((x + s * 0.28, y + s * 0.3), "30", fill=(0, 0, 0))
    elif kind == "stop":
        k = s * 0.29
        pts = [(x + k, y), (x + s - k, y), (x + s, y + k), (x + s, y + s - k), (x + s - k, y + s), (x + k, y + s),
               (x, y + s - k), (x, y + k)]
        d.polygon(pts, fill=(200, 15, 25))
        d.text((x + s * 0.18, y + s * 0.38), "STOP", fill=(255, 255, 255))
    elif kind == "give_way":
        d.polygon([(x, y), (x + s, y), (x + s / 2, y + s)], fill=(255, 255, 255), outline=(210, 20, 20))
        d.line([(x, y), (x + s, y), (x + s / 2, y + s), (x, y)], fill=(210, 20, 20), width=max(2, s // 8))
    elif kind == "warning":
        d.polygon([(x + s / 2, y), (x + s, y + s), (x, y + s)], fill=(255, 255, 255))
        d.line([(x + s / 2, y), (x + s, y + s), (x, y + s), (x + s / 2, y)], fill=(210, 20, 20), width=max(2, s // 8))
        d.rectangle((x + s * 0.46, y + s * 0.4, x + s * 0.54, y + s * 0.75), fill=(0, 0, 0))
    elif kind in ("keep_right", "keep_left"):
        d.ellipse((x, y, x + s, y + s), fill=(20, 70, 200))
        cx, cy = x + s / 2, y + s / 2
        sgn = 1 if kind == "keep_right" else -1
        d.line([(cx - sgn * s * 0.25, cy - s * 0.25), (cx + sgn * s * 0.2, cy + s * 0.2)], fill=(255, 255, 255),
               width=max(2, s // 8))
        d.polygon([(cx + sgn * s * 0.3, cy + s * 0.3), (cx + sgn * s * 0.05, cy + s * 0.25),
                   (cx + sgn * s * 0.25, cy + s * 0.05)], fill=(255, 255, 255))
    elif kind == "light":
        d.rectangle((x, y, x + s * 0.45, y + s), fill=(25, 25, 25))
        on = random.Random(x * 7 + y).randrange(3)
        for i, col in enumerate([(230, 30, 30), (240, 190, 20), (30, 200, 60)]):
            cy = y + s * (0.17 + 0.33 * i)
            c = col if i == on else (60, 60, 60)
            d.ellipse((x + s * 0.07, cy - s * 0.12, x + s * 0.38, cy + s * 0.12), fill=c)


def draw_object(d: ImageDraw.ImageDraw, kind: str, x: int, y: int, w: int, h: int) -> None:
    if kind == "Person":
        d.ellipse((x + w * 0.3, y, x + w * 0.7, y + h * 0.2), fill=(200, 160, 120))
        d.rectangle((x + w * 0.2, y + h * 0.2, x + w * 0.8, y + h * 0.65), fill=(30, 60, 160))  # uniform
        d.rectangle((x + w * 0.25, y + h * 0.65, x + w * 0.75, y + h), fill=(40, 40, 40))
    elif kind == "Motorcycle":
        d.ellipse((x, y + h * 0.5, x + w * 0.4, y + h), outline=(20, 20, 20), width=3)
        d.ellipse((x + w * 0.6, y + h * 0.5, x + w, y + h), outline=(20, 20, 20), width=3)
        d.rectangle((x + w * 0.2, y + h * 0.3, x + w * 0.8, y + h * 0.6), fill=(180, 20, 20))
        d.ellipse((x + w * 0.85, y + h * 0.3, x + w, y + h * 0.42), fill=(255, 40, 40))  # tail light
    elif kind == "Vehicle registration plate":
        d.rectangle((x, y, x + w, y + h), fill=(240, 240, 240), outline=(0, 0, 0))
        d.text((x + 2, y + h * 0.15), "LT458", fill=(0, 0, 0))
    elif kind == "Tree":
        d.rectangle((x + w * 0.42, y + h * 0.6, x + w * 0.58, y + h), fill=(100, 70, 40))
        d.ellipse((x, y, x + w, y + h * 0.7), fill=(40, 120, 40))
    elif kind == "Street light":
        d.rectangle((x + w * 0.45, y + h * 0.1, x + w * 0.55, y + h), fill=(90, 90, 95))
        d.rectangle((x + w * 0.2, y, x + w * 0.8, y + h * 0.1), fill=(250, 240, 180))
    elif kind == "Billboard":
        d.rectangle((x, y, x + w, y + h * 0.7), fill=(240, 200, 30), outline=(0, 0, 0))
        d.rectangle((x + w * 0.45, y + h * 0.7, x + w * 0.55, y + h), fill=(80, 80, 80))
        d.text((x + 3, y + 3), "SALE", fill=(200, 0, 0))


def street_scene(w: int, h: int, rng: random.Random, signs: list[str], objects: list[str]
                 ) -> tuple[Image.Image, list[tuple], list[tuple]]:
    """Returns (image, sign boxes [(kind, x0,y0,x1,y1 px)], object boxes [(label, x0,y0,x1,y1)])."""
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    arr = np.clip(nrng.normal(110, 10, (h, w, 3)), 0, 255).astype(np.uint8)
    arr[: int(h * 0.45)] = np.array([150, 185, 225], np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    for _ in range(3):  # buildings
        bx = rng.randint(0, w - 40)
        d.rectangle((bx, int(h * 0.2), bx + rng.randint(30, 80), int(h * 0.45)), fill=(rng.randint(120, 200),) * 3)
    used: list[tuple] = []

    def place(bw, bh, y_lo, y_hi):
        for _ in range(60):
            x = rng.randint(0, max(0, w - bw - 1))
            y = rng.randint(int(y_lo), max(int(y_lo), int(y_hi) - bh))
            box = (x, y, x + bw, y + bh)
            if all(box[2] < u[0] - 2 or box[0] > u[2] + 2 or box[3] < u[1] - 2 or box[1] > u[3] + 2 for u in used):
                used.append(box)
                return box
        return None

    sb, ob = [], []
    for kind in signs:
        s = rng.randint(max(16, w // 14), max(20, w // 7))
        bw, bh = (int(s * 0.45), s) if kind == "light" else (s, s)
        b = place(bw, bh, h * 0.1, h * 0.6)
        if b:
            d.rectangle((b[0] + bw // 2 - 1, b[3], b[0] + bw // 2 + 1, min(h - 1, b[3] + s)), fill=(90, 90, 90))
            draw_sign(d, kind, b[0], b[1], s)
            sb.append((kind, *b))
    for lab in objects:
        size = {"Person": (w // 10, h // 3), "Motorcycle": (w // 6, h // 6), "Vehicle registration plate": (w // 9, h // 16),
                "Tree": (w // 6, h // 2.5), "Street light": (w // 12, h // 2.2), "Billboard": (w // 4, h // 4)}
        bw, bh = (int(v) for v in size.get(lab, (w // 8, h // 8)))
        b = place(bw, bh, h * 0.2, h * 0.98)
        if b:
            draw_object(d, lab, b[0], b[1], bw, bh)
            ob.append((lab, *b))
    return img.filter(ImageFilter.GaussianBlur(0.4)), sb, ob


# ============================================================================ Open Images format
SIGN_TO_OI = {"speed": "Traffic sign", "warning": "Traffic sign", "give_way": "Traffic sign",
              "keep_right": "Traffic sign", "keep_left": "Traffic sign", "stop": "Stop sign", "light": "Traffic light"}
NEG_LABELS = ["Person", "Motorcycle", "Vehicle registration plate", "Tree", "Street light", "Billboard"]


def make_openimages_source(root: Path, n: dict | None = None, seed: int = 0, size=(320, 240)) -> Path:
    """<root>/csv/*.csv + <root>/<subset>/<id>.jpg. Includes one group-of image (must be dropped), negative
    images (only people / plates / trees ...), an unrelated class and one image id missing on the 'server'."""
    n = n or {"train": 24, "validation": 8, "test": 10}
    rng = random.Random(seed)
    (root / "csv").mkdir(parents=True, exist_ok=True)
    with open(root / "csv" / "class-descriptions-boxable.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["LabelName", "DisplayName"])
        for k, v in MIDS.items():
            w.writerow([v, k])
    W, H = size
    kinds = ["speed", "stop", "warning", "give_way", "keep_right", "keep_left", "light"]
    for subset, cnt in n.items():
        (root / subset).mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(cnt):
            iid = f"{subset[:2]}{seed}{i:05d}abcdef"[:16]
            neg = i % 5 == 4
            signs = [] if neg else [kinds[(i + j) % len(kinds)] for j in range(rng.randint(1, 3))]
            objs = [NEG_LABELS[(i + j) % len(NEG_LABELS)] for j in range(rng.randint(1, 3))]
            img, sb, ob = street_scene(W, H, rng, signs, objs)
            img.save(root / subset / f"{iid}.jpg", quality=90)
            for kind, x0, y0, x1, y1 in sb:
                rows.append([iid, "xclick", MIDS[SIGN_TO_OI[kind]], 1, x0 / W, x1 / W, y0 / H, y1 / H, 0, 0, 0, 0, 0])
            for lab, x0, y0, x1, y1 in ob:
                rows.append([iid, "xclick", MIDS[lab], 1, x0 / W, x1 / W, y0 / H, y1 / H, 0, 0, 0, 0, 0])
            rows.append([iid, "xclick", MIDS["Car"], 1, 0.0, 0.2, 0.8, 1.0, 0, 1, 0, 0, 0])
        # group-of sign image (dropped with group_of_policy=drop_image)
        gid = f"{subset[:2]}group000000000"[:16]
        street_scene(W, H, rng, ["speed"], [])[0].save(root / subset / f"{gid}.jpg")
        rows.append([gid, "xclick", MIDS["Traffic sign"], 1, 0.1, 0.6, 0.1, 0.5, 0, 0, 1, 0, 0])
        # an unrelated class only (never selected) and a selected image whose file is missing on the server
        rows.append([f"{subset[:2]}accordion00000"[:16], "xclick", MIDS["Accordion"], 1, 0.1, 0.5, 0.1, 0.5, 0, 0, 0, 0, 0])
        if subset == "train":
            rows.append(["trmissing0000000", "xclick", MIDS["Traffic light"], 1, 0.1, 0.2, 0.1, 0.4, 0, 0, 0, 0, 0])
        rng.shuffle(rows)
        name = {"train": "oidv6-train-annotations-bbox.csv"}.get(subset, f"{subset}-annotations-bbox.csv")
        with open(root / "csv" / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(BBOX_HEADER)
            w.writerows(rows)
    return root


# ============================================================================ GTSRB format
GTSRB_SYNTH = {1: "speed", 14: "stop", 13: "give_way", 38: "keep_right", 39: "keep_left", 18: "warning"}


def _sign_crop(kind: str, rng: random.Random) -> tuple[Image.Image, tuple[int, int, int, int]]:
    s = rng.randint(26, 48)
    m = max(5, int(s * 0.1))
    bg = tuple(rng.randint(60, 200) for _ in range(3))
    img = Image.new("RGB", (s + 2 * m, s + 2 * m), bg)
    draw_sign(ImageDraw.Draw(img), kind, m, m, s)
    return img, (m, m, m + s - 1, m + s - 1)


def _ppm(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, "PPM")
    return b.getvalue()


def make_gtsrb_archives(root: Path, tracks: int = 3, frames: int = 4, n_test: int = 3, seed: int = 0) -> Path:
    rng = random.Random(seed)
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / "GTSRB_Final_Training_Images.zip", "w") as z:
        for cid, kind in GTSRB_SYNTH.items():
            base = f"GTSRB/Final_Training/Images/{cid:05d}"
            lines = ["Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId"]
            for t in range(tracks):
                for fr in range(frames):
                    img, (x1, y1, x2, y2) = _sign_crop(kind, rng)
                    fn = f"{t:05d}_{fr:05d}.ppm"
                    z.writestr(f"{base}/{fn}", _ppm(img))
                    lines.append(f"{fn};{img.width};{img.height};{x1};{y1};{x2};{y2};{cid}")
            z.writestr(f"{base}/GT-{cid:05d}.csv", "\n".join(lines) + "\n")
    gt = ["Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId"]
    with zipfile.ZipFile(root / "GTSRB_Final_Test_Images.zip", "w") as z:
        k = 0
        lines = ["Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2"]
        for cid, kind in GTSRB_SYNTH.items():
            for _ in range(n_test):
                img, (x1, y1, x2, y2) = _sign_crop(kind, rng)
                fn = f"{k:05d}.ppm"
                z.writestr(f"GTSRB/Final_Test/Images/{fn}", _ppm(img))
                lines.append(f"{fn};{img.width};{img.height};{x1};{y1};{x2};{y2}")
                gt.append(f"{fn};{img.width};{img.height};{x1};{y1};{x2};{y2};{cid}")
                k += 1
        z.writestr("GTSRB/Final_Test/Images/GT-final_test.test.csv", "\n".join(lines) + "\n")
    with zipfile.ZipFile(root / "GTSRB_Final_Test_GT.zip", "w") as z:
        z.writestr("GT-final_test.csv", "\n".join(gt) + "\n")
    return root


def make_local_crops(root: Path, seed: int = 0) -> Path:
    """Mimics model-training/detections_crops: crops for some folders, FULL FRAMES (720x576) for others."""
    rng = random.Random(seed)
    for folder, kind, n, full in (("stop", "stop", 24, False), ("trafficlight", "light", 12, False),
                                  ("traffic_light", "light", 12, False), ("crosswalk", "warning", 6, True),
                                  ("pothole", None, 5, False), ("left_hairpin_curve", "warning", 3, False)):
        d = root / folder
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            if full:
                img = street_scene(720, 576, rng, [kind], [])[0]
            elif kind is None:
                img = Image.new("RGB", (60, 40), (40, 40, 40))
            else:
                img = _sign_crop(kind, rng)[0]
            img.save(d / f"frame{1000 + i * 60:06d}_{folder}_1_40.jpg")
    return root


def make_own(root: Path, seed: int = 0) -> Path:
    """A tiny export of the platform's own data (data/own.py): frames with / without boxes and reviewed crops,
    over six videos, + labels.json."""
    rng = random.Random(seed)
    inst = root / "prod"
    (inst / "frames").mkdir(parents=True, exist_ok=True)
    (inst / "crops").mkdir(parents=True, exist_ok=True)
    frames, crops, labels = [], [], {}
    for v in range(6):
        group = f"VIDEO{v:02d}_ch2_2026110109-{v:08x}__z000"
        for i in range(4):
            signs = ["stop"] if i < 2 else []
            img, boxes, _objs = street_scene(320, 240, rng, signs, ["person"])
            fid = f"prod_{group}__t{i:08d}"
            img.save(inst / "frames" / f"{fid}.jpg")
            labs = [{"class_name": "traffic_sign", "cx": (x0 + x1) / 2 / 320, "cy": (y0 + y1) / 2 / 240,
                     "w": (x1 - x0) / 320, "h": (y1 - y0) / 240} for _kind, x0, y0, x1, y1 in boxes]
            frames.append({"id": fid, "file": f"{fid}.jpg", "group": group, "w": 320, "h": 240, "labels": labs,
                           "instance": "prod"})
        for i in range(4):
            cid = f"prod_c{v}{i}"
            good = i < 2
            (_sign_crop("stop", rng)[0] if good else Image.new("RGB", (30, 24), (rng.randint(0, 255), 90, 60))
             ).save(inst / "crops" / f"{cid}.jpg")
            crops.append({"id": cid, "file": f"{cid}.jpg", "group": group, "video": f"VIDEO{v:02d}.mp4",
                          "decision": "accepted" if good else "rejected", "decided_by": "human",
                          "reason": None if good else "billboard", "kind": None if good else "false_positive",
                          "cls": "unknown_sign" if good else "not_a_sign", "box": [10 + i, 20, 40 + i, 50],
                          "frame_number": 100 * v + i, "instance": "prod"})
            if good:
                labels[cid] = "stop" if i == 0 else "speed_limit_90"
    (inst / "frames.jsonl").write_text("\n".join(json.dumps(f) for f in frames) + "\n")
    (inst / "crops.jsonl").write_text("\n".join(json.dumps(c) for c in crops) + "\n")
    (root / "labels.json").write_text(json.dumps(labels))
    return root

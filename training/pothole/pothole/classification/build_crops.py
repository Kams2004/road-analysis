"""Stage build_crops - classifier dataset: GT pothole crops vs random road patches + detector hard negatives.

<crops_dir>/{train,val,test}/{pothole,not_pothole}/*.jpg   (ultralytics classify layout)
Splits follow the detector dataset exactly (an image's crops stay in that image's split -> no leakage).
"""
from __future__ import annotations

import csv
import logging
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from ..common import SPLITS, cap_threads, fmt_dur, path, write_json_atomic
from ..common.utils import device_for
from ..common.boxes import iou_matrix, read_yolo_labels
from ..common.notify import Notifier, kv_table
from ..detection.train_detector import best_weights as detector_weights
from .cropping import padded_crop

LOG = logging.getLogger("pothole.crops")


def _manifest(ds: Path) -> list[dict]:
    with open(ds / "manifest.csv", newline="") as f:
        return list(csv.DictReader(f))


def _label_path(ds: Path, m: dict) -> Path:
    return ds / "labels" / m["split"] / (m["uid"] + ".txt")


def random_patches(W: int, H: int, dims: list[tuple[float, float]], n: int, avoid: np.ndarray,
                   rng: random.Random, max_iou: float = 0.1, tries: int = 50) -> list[tuple]:
    """Random boxes shaped like real pothole boxes (w, h sampled from GT), centre in the lower 60 % of the
    image (road region), not overlapping `avoid`. They are then cropped exactly like detections."""
    out = []
    for _ in range(n):
        for _ in range(tries):
            if dims:
                bw, bh = rng.choice(dims)
            else:
                bw = rng.uniform(0.03, 0.2) * W
                bh = bw * rng.uniform(0.3, 0.8)
            bw, bh = float(min(max(bw, 8), 0.8 * W)), float(min(max(bh, 6), 0.5 * H))
            cx = rng.uniform(bw / 2, W - bw / 2)
            cy = rng.uniform(max(bh / 2, 0.4 * H), H - bh / 2)
            box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
            if len(avoid) and iou_matrix(np.array([box]), avoid).max() >= max_iou:
                continue
            out.append(box)
            break
    return out


def mine_hard_negatives(model, items: list[dict], ds: Path, c: dict, imgsz: int) -> dict[str, list[tuple]]:
    """Run the detector at low conf; keep predictions with IoU < thr to every GT box."""
    res: dict[str, list[tuple]] = {}
    thr, kmax = float(c["hard_negative_iou"]), int(c["hard_negative_max_per_image"])
    for i, m in enumerate(items, 1):
        img_path = ds / m["image"]
        r = model.predict(str(img_path), conf=float(c["hard_negative_conf"]), imgsz=imgsz, device=device_for(),
                          verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        W, H = int(m["w"]), int(m["h"])
        gt = read_yolo_labels(_label_path(ds, m), W, H) if m["use"] != "spare" else np.zeros((0, 4))
        keep = []
        for j in np.argsort(-conf):
            if len(gt) and iou_matrix(xyxy[j:j + 1], gt).max() >= thr:
                continue
            keep.append((*xyxy[j].tolist(), float(conf[j])))
            if len(keep) >= kmax:
                break
        if keep:
            res[m["uid"]] = keep
        if i % 500 == 0:
            LOG.info("hard-negative mining %d/%d", i, len(items))
    return res


def run(cfg: dict, notifier: Notifier | None) -> dict:
    t0 = time.time()
    c = cfg["crops"]
    ds = path(cfg, "dataset_dir")
    out = path(cfg, "crops_dir")
    if (out / ".done").exists():
        LOG.info("crops already built: %s", out)
        return {"status": "cached", "crops": str(out)}
    shutil.rmtree(out, ignore_errors=True)
    rng = random.Random(int(cfg["convert"].get("seed", 42)))
    pad, max_side = float(c["pad_ratio"]), int(c.get("max_side", 448))
    man = _manifest(ds)
    by_split = defaultdict(list)
    for m in man:
        by_split[m["split"]].append(m)

    # ---- hard negatives from the trained detector
    hard: dict[str, list[tuple]] = {}
    det = detector_weights(cfg)
    if c.get("hard_negative_splits") and det.exists():
        from ultralytics import YOLO

        cap_threads(cfg)
        model = YOLO(str(det))
        items = [m for s in c["hard_negative_splits"] for m in by_split.get(s, [])]
        LOG.info("mining hard negatives on %d images", len(items))
        hard = mine_hard_negatives(model, items, ds, c, int(cfg["detector"]["imgsz"]))
    elif c.get("hard_negative_splits"):
        LOG.warning("detector weights %s not found - no hard negatives", det)

    rows, stats = [], defaultdict(Counter)
    for s in SPLITS:
        for cls in ("pothole", "not_pothole"):
            (out / s / cls).mkdir(parents=True, exist_ok=True)
        pos_items = [m for m in by_split[s] if m["use"] == "positive"]
        neg_items = [m for m in by_split[s] if m["use"] in ("background", "spare")]
        # positives
        dims = []
        n_pos = 0
        for m in pos_items:
            W, H = int(m["w"]), int(m["h"])
            gt = read_yolo_labels(_label_path(ds, m), W, H)
            if not len(gt):
                continue
            with Image.open(ds / m["image"]) as im:
                im = im.convert("RGB")
                for k, b in enumerate(gt):
                    bw, bh = b[2] - b[0], b[3] - b[1]
                    if max(bw, bh) < float(c["min_crop_px"]):
                        continue
                    dims.append((bw, bh))
                    name = f"{m['uid']}_gt{k}.jpg"
                    padded_crop(im, b, pad, max_side).save(out / s / "pothole" / name, quality=95)
                    rows.append({"split": s, "cls": "pothole", "kind": "gt", "file": name, "uid": m["uid"]})
                    n_pos += 1
        stats[s]["pothole"] = n_pos
        # negatives: hard first (capped share), then random patches
        target = n_pos if n_pos else 0
        hard_list = [(m, b) for m in by_split[s] for b in hard.get(m["uid"], [])]
        rng.shuffle(hard_list)
        n_hard = min(len(hard_list), int(round(target * float(c["hard_negative_share"]))))
        written = 0
        cache_img: dict[str, Image.Image] = {}

        def _open(m):
            if m["uid"] not in cache_img:
                if len(cache_img) > 8:
                    cache_img.clear()
                with Image.open(ds / m["image"]) as im:
                    cache_img[m["uid"]] = im.convert("RGB")
            return cache_img[m["uid"]]

        for m, b in hard_list[:n_hard]:
            name = f"{m['uid']}_hn{written}.jpg"
            padded_crop(_open(m), b[:4], pad, max_side).save(out / s / "not_pothole" / name, quality=95)
            rows.append({"split": s, "cls": "not_pothole", "kind": "hard", "file": name, "uid": m["uid"],
                         "conf": round(b[4], 4)})
            written += 1
        stats[s]["hard_negative"] = written
        # random road patches from background images; fall back to positive images away from GT
        src_imgs = list(neg_items)
        rng.shuffle(src_imgs)
        fallback = list(pos_items)
        rng.shuffle(fallback)
        per = int(c["random_patches_per_image"])
        pool = src_imgs + fallback
        idx = 0
        guard = 0
        while written < target and pool and guard < 20 * max(1, target):
            m = pool[idx % len(pool)]
            idx += 1
            guard += 1
            W, H = int(m["w"]), int(m["h"])
            gt = read_yolo_labels(_label_path(ds, m), W, H) if m["use"] == "positive" else np.zeros((0, 4))
            for b in random_patches(W, H, dims, min(per, target - written), gt, rng):
                name = f"{m['uid']}_rn{written}.jpg"
                padded_crop(_open(m), b, pad, max_side).save(out / s / "not_pothole" / name, quality=95)
                rows.append({"split": s, "cls": "not_pothole", "kind": "random", "file": name, "uid": m["uid"]})
                written += 1
        stats[s]["random_negative"] = written - stats[s]["hard_negative"]
        stats[s]["not_pothole"] = written
        LOG.info("crops %s: %s", s, dict(stats[s]))

    if not any(stats[s]["pothole"] for s in SPLITS):
        raise RuntimeError("no positive crops produced")
    for s in SPLITS:  # ultralytics classify needs both classes in each split folder
        for cls in ("pothole", "not_pothole"):
            if not any((out / s / cls).iterdir()):
                LOG.warning("split %s has no %s crops", s, cls)
    with open(out / "crops.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["split", "cls", "kind", "file", "uid", "conf"])
        wr.writeheader()
        wr.writerows(rows)
    info = {s: dict(stats[s]) for s in SPLITS}
    write_json_atomic(out / "crops_report.json", info)
    (out / ".done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    if notifier:
        rows_t = {s: ", ".join(f"{k}={v}" for k, v in info[s].items()) for s in SPLITS}
        rows_t["time"] = fmt_dur(time.time() - t0)
        t, h = kv_table(rows_t, "Classifier crops built")
        notifier.send("classifier crops built", t, h)
    return {"crops": str(out), "stats": info, "seconds": round(time.time() - t0)}

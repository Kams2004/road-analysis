"""Detector false positives on train/val images (IoU < thr with every GT box) -> classifier not_a_sign crops.
Each one is attributed to the negative object that contains it (person, plate, tree, ...) when possible."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..classification.cropping import attribute_category, iou_matrix, read_yolo_labels

LOG = logging.getLogger("signs.hardneg")


def mine(model, items: list[dict], ds: Path, objects: dict, c: dict, imgsz: int, min_ioa: float = 0.5) -> dict:
    """items: manifest rows. Returns {uid: [(x1, y1, x2, y2, conf, category), ...]}."""
    res: dict[str, list[tuple]] = {}
    thr, kmax = float(c["hard_negative_iou"]), int(c["hard_negative_max_per_image"])
    for i, m in enumerate(items, 1):
        r = model.predict(str(ds / m["image"]), conf=float(c["hard_negative_conf"]), imgsz=imgsz, device="cpu",
                          verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        W, H = int(m["w"]), int(m["h"])
        gt = read_yolo_labels(ds / "labels" / m["split"] / (m["uid"] + ".txt"), W, H)
        objs = [(o["label"], (o["xyxy"][0] * W, o["xyxy"][1] * H, o["xyxy"][2] * W, o["xyxy"][3] * H))
                for o in objects.get(m["uid"], {}).get("objects", [])]
        keep = []
        for j in np.argsort(-conf):
            if len(gt) and iou_matrix(xyxy[j:j + 1], gt).max() >= thr:
                continue
            keep.append((*xyxy[j].tolist(), float(conf[j]), attribute_category(xyxy[j], objs, min_ioa)))
            if len(keep) >= kmax:
                break
        if keep:
            res[m["uid"]] = keep
        if i % 500 == 0:
            LOG.info("hard-negative mining %d/%d", i, len(items))
    return res
